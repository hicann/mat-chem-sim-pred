# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark EtsHoltWintersDampedScanFused on Ascend NPU."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
try:
    import torch
except ImportError:
    torch = None
try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_evidence import precision_passed, require_precision_pass
from reference.reference import ets_holt_winters_damped_scan_reference


def timed(fn, warmup: int = 5, repeat: int = 15):
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(repeat):
            start = time.perf_counter()
            out = fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
    return out, {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


class DirectEtsHoltWintersDampedScan:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libets_holt_winters_damped_scan_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libets_holt_winters_damped_scan_kernel.so"
        ctypes.CDLL(str(kernel), ctypes.RTLD_GLOBAL)
        host_p = build_dir / "libets_holt_winters_damped_scan_host.so"
        if not host_p.is_file():
            host_p = build_dir / "lib" / "libets_holt_winters_damped_scan_host.so"
        host = ctypes.CDLL(str(host_p))
        self.fn = host.aclnnEtsHoltWintersDampedScan
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]

    def __call__(
        self, series_y: torch.Tensor, init_level: torch.Tensor, init_trend: torch.Tensor,
        init_season: torch.Tensor, alpha_param: torch.Tensor, beta_param: torch.Tensor,
        gamma_param: torch.Tensor, phi_param: torch.Tensor, horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len, num_series = series_y.shape
        season_len = init_season.shape[0]
        fitted = torch.empty_like(series_y)
        forecast = torch.empty((horizon, num_series), dtype=torch.float32, device=series_y.device)
        sse = torch.empty((num_series,), dtype=torch.float32, device=series_y.device)
        stream = torch.npu.current_stream().npu_stream
        rc = self.fn(
            ctypes.c_void_p(series_y.data_ptr()),
            ctypes.c_void_p(init_level.data_ptr()),
            ctypes.c_void_p(init_trend.data_ptr()),
            ctypes.c_void_p(init_season.data_ptr()),
            ctypes.c_void_p(alpha_param.data_ptr()),
            ctypes.c_void_p(beta_param.data_ptr()),
            ctypes.c_void_p(gamma_param.data_ptr()),
            ctypes.c_void_p(phi_param.data_ptr()),
            ctypes.c_void_p(fitted.data_ptr()),
            ctypes.c_void_p(forecast.data_ptr()),
            ctypes.c_void_p(sse.data_ptr()),
            ctypes.c_int64(seq_len),
            ctypes.c_int64(num_series),
            ctypes.c_int64(season_len),
            ctypes.c_int64(horizon),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnEtsHoltWintersDampedScan failed: {rc}")
        return fitted, forecast, sse


def run_pytorch_reference(
    series_y: torch.Tensor, init_level: torch.Tensor, init_trend: torch.Tensor,
    init_season: torch.Tensor, alpha_param: torch.Tensor, beta_param: torch.Tensor,
    gamma_param: torch.Tensor, phi_param: torch.Tensor, horizon: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_len, num_c = series_y.shape
    season_m = init_season.shape[0]
    level = init_level.clone()
    trend = init_trend.clone()
    ring = [init_season[m].clone() for m in range(season_m)]
    fitted_steps = []
    sse = torch.zeros((num_c,), dtype=torch.float32, device=series_y.device)
    for t in range(t_len):
        slot = t % season_m
        base = level + phi_param * trend
        y_hat = base + ring[slot]
        err = series_y[t] - y_hat
        fitted_steps.append(y_hat)
        level = base + alpha_param * err
        trend = phi_param * trend + beta_param * err
        ring[slot] = ring[slot] + gamma_param * err
        sse = sse + err * err
    sse = sse / float(t_len)
    fitted = torch.stack(fitted_steps, dim=0)
    phi_pow = phi_param.clone()
    phi_cum = torch.zeros_like(phi_param)
    fc_steps = []
    for h in range(horizon):
        phi_cum = phi_cum + phi_pow
        phi_pow = phi_pow * phi_param
        fc_steps.append(level + phi_cum * trend + ring[(t_len + h) % season_m])
    return fitted, torch.stack(fc_steps, dim=0), sse


def run_pytorch_strong(
    series_y: torch.Tensor, init_level: torch.Tensor, init_trend: torch.Tensor,
    init_season: torch.Tensor, alpha_param: torch.Tensor, beta_param: torch.Tensor,
    gamma_param: torch.Tensor, phi_param: torch.Tensor, horizon: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strong vectorized baseline pre-computing damped horizon weights outside loop."""
    t_len = series_y.shape[0]
    season_m = init_season.shape[0]
    level = init_level
    trend = init_trend
    ring = init_season.clone()
    fitted = torch.empty_like(series_y)
    sse = torch.zeros_like(init_level)
    for t in range(t_len):
        slot = t % season_m
        base = level + phi_param * trend
        y_hat = base + ring[slot]
        err = series_y[t] - y_hat
        fitted[t] = y_hat
        level = base + alpha_param * err
        trend = phi_param * trend + beta_param * err
        ring[slot] = ring[slot] + gamma_param * err
        sse.addcmul_(err, err)

    h_idx = torch.arange(1, horizon + 1, device=series_y.device, dtype=torch.float32)[:, None]
    phi_h = torch.cumsum(torch.pow(phi_param.unsqueeze(0), h_idx), dim=0)
    s_slots = torch.arange(t_len, t_len + horizon, device=series_y.device) % season_m
    forecast = level.unsqueeze(0) + phi_h * trend.unsqueeze(0) + ring.index_select(0, s_slots)
    return fitted, forecast, sse / float(t_len)


def create_inputs(config: dict, device: torch.device):
    t_len, num_c, m = config["T"], config["C"], config["M"]
    rng = np.random.default_rng(20261116 + t_len + num_c * 13 + m * 7)
    l0 = rng.uniform(5.0, 20.0, size=(num_c,)).astype(np.float32)
    b0 = rng.uniform(-0.15, 0.15, size=(num_c,)).astype(np.float32)
    s0 = rng.normal(0.0, 0.8, size=(m, num_c)).astype(np.float32)
    alpha = rng.uniform(0.1, 0.45, size=(num_c,)).astype(np.float32)
    beta = rng.uniform(0.02, 0.15, size=(num_c,)).astype(np.float32)
    gamma = rng.uniform(0.05, 0.30, size=(num_c,)).astype(np.float32)
    phi = rng.uniform(0.85, 0.96, size=(num_c,)).astype(np.float32)

    t_grid = np.arange(1, t_len + 1, dtype=np.float32)[:, None]
    damped_cum = phi[None, :] * (1.0 - np.power(phi[None, :], t_grid)) / (1.0 - phi[None, :])
    y = (
        l0[None, :]
        + damped_cum * b0[None, :]
        + np.sin(2.0 * np.pi * (t_grid - 1.0) / float(m)) * 0.9
        + rng.normal(0.0, 0.25, size=(t_len, num_c))
    ).astype(np.float32)
    return tuple(
        torch.from_numpy(arr).to(device)
        for arr in (y, l0, b0, s0, alpha, beta, gamma, phi)
    )


def run_case(config: dict, device: torch.device, operator: DirectEtsHoltWintersDampedScan):
    inputs = create_inputs(config, device)
    horizon = config["H"]
    expected_np = ets_holt_winters_damped_scan_reference(
        *[t.cpu().numpy() for t in inputs], horizon=horizon
    )
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*inputs, horizon=horizon)
    torch.npu.synchronize()
    differences = [float((ref - res).abs().max()) for ref, res in zip(expected, actual)]

    _, eager = timed(partial(run_pytorch_reference, *inputs, horizon))
    _, strong = timed(partial(run_pytorch_strong, *inputs, horizon))
    _, fused = timed(partial(operator, *inputs, horizon))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(differences),
            "diff_fitted": differences[0],
            "diff_forecast": differences[1],
            "diff_sse": differences[2],
            "passed": precision_passed(differences, 1e-4),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "fused_ets_holt_winters_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/ets_holt_winters_damped_scan_benchmark_910c.json"),
    )
    args = parser.parse_args()
    configs = [
        {"name": "HourlyLoadWeek_T168_C512_M24_H24", "T": 168, "C": 512, "M": 24, "H": 24},
        {"name": "TelemetryMonthly_T256_C1024_M12_H48", "T": 256, "C": 1024, "M": 12, "H": 48},
        {"name": "GridSmartMeter_T336_C2048_M24_H96", "T": 336, "C": 2048, "M": 24, "H": 96},
        {"name": "FactorySensorFleet_T512_C4096_M24_H96", "T": 512, "C": 4096, "M": 24, "H": 96},
    ]
    operator = DirectEtsHoltWintersDampedScan(args.build_dir)
    results = [run_case(cfg, torch.device("npu:0"), operator) for cfg in configs]
    data = {
        "candidate": "EtsHoltWintersDampedScanFused",
        "device": torch.npu.get_device_name(0),
        "pytorch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    require_precision_pass(results, 1e-4)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(__name__).info("Saved benchmark results to %s", args.output)


if __name__ == "__main__":
    main()

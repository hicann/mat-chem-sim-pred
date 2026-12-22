# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark ThetaSesDriftScanFused on Ascend NPU."""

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
from reference.reference import theta_ses_drift_scan_reference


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


class DirectThetaSesDriftScan:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libtheta_ses_drift_scan_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libtheta_ses_drift_scan_kernel.so"
        ctypes.CDLL(str(kernel), ctypes.RTLD_GLOBAL)
        host_p = build_dir / "libtheta_ses_drift_scan_host.so"
        if not host_p.is_file():
            host_p = build_dir / "lib" / "libtheta_ses_drift_scan_host.so"
        host = ctypes.CDLL(str(host_p))
        self.fn = host.aclnnThetaSesDriftScan
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int64] * 3 + [ctypes.c_float] * 2 + [ctypes.c_void_p]

    def __call__(
        self,
        y_seq: torch.Tensor,
        l_init: torch.Tensor,
        alpha: torch.Tensor,
        drift_slope: torch.Tensor,
        horizon: int = 24,
        phi_damp: float = 0.92,
        theta_weight: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_steps, c = y_seq.shape
        fitted = torch.empty((t_steps, c), dtype=torch.float32, device=y_seq.device)
        forecast = torch.empty((horizon, c), dtype=torch.float32, device=y_seq.device)
        mse = torch.empty((c,), dtype=torch.float32, device=y_seq.device)
        stream = torch.npu.current_stream().npu_stream
        rc = self.fn(
            ctypes.c_void_p(y_seq.data_ptr()),
            ctypes.c_void_p(l_init.data_ptr()),
            ctypes.c_void_p(alpha.data_ptr()),
            ctypes.c_void_p(drift_slope.data_ptr()),
            ctypes.c_void_p(fitted.data_ptr()),
            ctypes.c_void_p(forecast.data_ptr()),
            ctypes.c_void_p(mse.data_ptr()),
            ctypes.c_int64(t_steps),
            ctypes.c_int64(c),
            ctypes.c_int64(horizon),
            ctypes.c_float(phi_damp),
            ctypes.c_float(theta_weight),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnThetaSesDriftScan failed: {rc}")
        return fitted, forecast, mse


def run_pytorch_reference(
    y_seq: torch.Tensor,
    l_init: torch.Tensor,
    alpha: torch.Tensor,
    drift_slope: torch.Tensor,
    horizon: int,
    phi_damp: float,
    theta_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_steps, c = y_seq.shape
    level = l_init
    oma = 1.0 - alpha
    fitted_list = []
    sse = torch.zeros((c,), dtype=torch.float32, device=y_seq.device)
    for t in range(t_steps):
        fitted_list.append(level)
        err = y_seq[t] - level
        sse = sse + err * err
        level = alpha * y_seq[t] + oma * level
    fitted = torch.stack(fitted_list, dim=0)
    mse = sse / float(t_steps)
    h_idx = torch.arange(1, horizon + 1, device=y_seq.device, dtype=torch.float32)
    cum_phi = (phi_damp * (1.0 - phi_damp ** h_idx)) / (1.0 - phi_damp) if phi_damp < 1.0 else h_idx
    forecast = level.unsqueeze(0) + theta_weight * cum_phi[:, None] * drift_slope.unsqueeze(0)
    return fitted, forecast, mse


def run_pytorch_strong(
    y_seq: torch.Tensor,
    l_init: torch.Tensor,
    alpha: torch.Tensor,
    drift_slope: torch.Tensor,
    horizon: int,
    phi_damp: float,
    theta_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strong preallocated sequential scan + vectorized damped horizon forecast."""
    t_steps, c = y_seq.shape
    fitted = torch.empty((t_steps, c), dtype=torch.float32, device=y_seq.device)
    level = l_init.clone()
    oma = 1.0 - alpha
    ay_seq = alpha.unsqueeze(0) * y_seq
    for t in range(t_steps):
        fitted[t] = level
        level = ay_seq[t] + oma * level
    mse = (y_seq - fitted).pow(2).mean(dim=0)
    h_idx = torch.arange(1, horizon + 1, device=y_seq.device, dtype=torch.float32)
    cum_phi = (phi_damp * (1.0 - phi_damp ** h_idx)) / (1.0 - phi_damp) if phi_damp < 1.0 else h_idx
    forecast = level.unsqueeze(0) + (theta_weight * drift_slope).unsqueeze(0) * cum_phi[:, None]
    return fitted, forecast, mse


def create_inputs(config: dict, device: torch.device):
    t_steps, c = config["T"], config["C"]
    rng = np.random.default_rng(20261116 + t_steps + c * 11)
    t_idx = np.arange(t_steps, dtype=np.float32)[:, None]
    l_init = rng.uniform(0.5, 2.0, size=(c,)).astype(np.float32)
    alpha = rng.uniform(0.15, 0.45, size=(c,)).astype(np.float32)
    drift_slope = rng.normal(0.0, 0.02, size=(c,)).astype(np.float32)
    seasonal = 0.4 * np.sin(2.0 * np.pi * t_idx / 24.0 + rng.uniform(0.0, 6.28, size=(1, c)))
    y_seq = (l_init[None, :] + 0.01 * t_idx + seasonal + rng.normal(0.0, 0.12, size=(t_steps, c))).astype(
        np.float32
    )
    return tuple(torch.from_numpy(arr).to(device) for arr in (y_seq, l_init, alpha, drift_slope))


def run_case(config: dict, device: torch.device, operator: DirectThetaSesDriftScan):
    inputs = create_inputs(config, device)
    h, phi, w = config["H"], config["phi"], config["theta_w"]
    expected_np = theta_ses_drift_scan_reference(
        *[t.cpu().numpy() for t in inputs], horizon=h, phi_damp=phi, theta_weight=w
    )
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*inputs, horizon=h, phi_damp=phi, theta_weight=w)
    torch.npu.synchronize()
    differences = [float((ref - res).abs().max()) for ref, res in zip(expected, actual)]

    _, eager = timed(partial(run_pytorch_reference, *inputs, h, phi, w))
    _, strong = timed(partial(run_pytorch_strong, *inputs, h, phi, w))
    _, fused = timed(partial(operator, *inputs, horizon=h, phi_damp=phi, theta_weight=w))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(differences),
            "diff_fitted": differences[0],
            "diff_forecast": differences[1],
            "diff_mse": differences[2],
            "passed": precision_passed(differences, 1e-4),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "fused_theta_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/theta_ses_drift_scan_benchmark_910c.json"),
    )
    args = parser.parse_args()
    configs = [
        {"name": "M4Hourly_T168_C512_H24", "T": 168, "C": 512, "H": 24, "phi": 0.92, "theta_w": 0.5},
        {"name": "SmartGrid_T336_C1024_H48", "T": 336, "C": 1024, "H": 48, "phi": 0.94, "theta_w": 0.5},
        {"name": "RetailSKU_T336_C2048_H64", "T": 336, "C": 2048, "H": 64, "phi": 0.95, "theta_w": 0.5},
        {"name": "CloudFleet_T512_C4096_H96", "T": 512, "C": 4096, "H": 96, "phi": 0.96, "theta_w": 0.5},
    ]
    operator = DirectThetaSesDriftScan(args.build_dir)
    results = [run_case(cfg, torch.device("npu:0"), operator) for cfg in configs]
    data = {
        "candidate": "ThetaSesDriftScanFused",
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

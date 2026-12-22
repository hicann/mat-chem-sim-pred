# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark QuantileHuberMonotonicRearrangeGradFused ([Q, M]) on Ascend NPU."""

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
import torch.nn.functional as F
try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_evidence import precision_passed, require_precision_pass
from reference.reference import quantile_huber_monotonic_rearrange_grad_reference


def timed(fn, warmup: int = 6, repeat: int = 20):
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


class DirectQuantileHuberMonotonicRearrangeGrad:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libquantile_huber_monotonic_rearrange_grad_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libquantile_huber_monotonic_rearrange_grad_kernel.so"
        ctypes.CDLL(str(kernel), ctypes.RTLD_GLOBAL)
        host_p = build_dir / "libquantile_huber_monotonic_rearrange_grad_host.so"
        if not host_p.is_file():
            host_p = build_dir / "lib" / "libquantile_huber_monotonic_rearrange_grad_host.so"
        host = ctypes.CDLL(str(host_p))
        self.fn = host.aclnnQuantileHuberMonotonicRearrangeGrad
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_void_p,
        ]

    def __call__(
        self,
        raw_quantiles: torch.Tensor,
        targets: torch.Tensor,
        quantile_levels: torch.Tensor,
        huber_kappa: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, m = raw_quantiles.shape
        rearranged = torch.empty_like(raw_quantiles)
        grad_raw = torch.empty_like(raw_quantiles)
        row_loss = torch.empty((m,), dtype=torch.float32, device=raw_quantiles.device)
        stream = torch.npu.current_stream().npu_stream
        rc = self.fn(
            ctypes.c_void_p(raw_quantiles.data_ptr()),
            ctypes.c_void_p(targets.data_ptr()),
            ctypes.c_void_p(quantile_levels.data_ptr()),
            ctypes.c_void_p(rearranged.data_ptr()),
            ctypes.c_void_p(grad_raw.data_ptr()),
            ctypes.c_void_p(row_loss.data_ptr()),
            ctypes.c_int64(m),
            ctypes.c_int64(q),
            ctypes.c_float(huber_kappa),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnQuantileHuberMonotonicRearrangeGrad failed: {rc}")
        return rearranged, grad_raw, row_loss


def run_pytorch_reference(
    raw_quantiles: torch.Tensor,
    targets: torch.Tensor,
    quantile_levels: torch.Tensor,
    huber_kappa: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = raw_quantiles.shape[0]
    rearranged, perm = torch.sort(raw_quantiles, dim=0, stable=True)
    u = targets.unsqueeze(0) - rearranged
    abs_u = u.abs()
    huber_over_k = torch.where(
        abs_u <= huber_kappa, 0.5 * (u * u) / huber_kappa, abs_u - 0.5 * huber_kappa
    )
    asym_w = torch.where(u >= 0.0, quantile_levels.unsqueeze(-1), 1.0 - quantile_levels.unsqueeze(-1))
    row_loss = (asym_w * huber_over_k).mean(dim=0)
    grad_sorted = (-asym_w * torch.clamp(u / huber_kappa, -1.0, 1.0)) * (1.0 / float(q))
    grad_raw = torch.empty_like(grad_sorted)
    grad_raw.scatter_(0, perm, grad_sorted)
    return rearranged, grad_raw, row_loss


def run_pytorch_strong(
    raw_quantiles: torch.Tensor,
    targets: torch.Tensor,
    quantile_levels: torch.Tensor,
    huber_kappa: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strong vectorized baseline using contiguous transpose + F.smooth_l1_loss + ReLU slope."""
    q = raw_quantiles.shape[0]
    rearranged, perm = torch.sort(raw_quantiles, dim=0)
    u = targets.unsqueeze(0) - rearranged
    base_huber = F.smooth_l1_loss(
        rearranged, targets.unsqueeze(0).expand_as(rearranged), reduction="none", beta=huber_kappa
    )
    u_pos = torch.clamp(u, min=0.0, max=huber_kappa)
    u_neg = torch.clamp(-u, min=0.0, max=huber_kappa)
    taus = quantile_levels.unsqueeze(-1)
    one_m_taus = 1.0 - taus
    asym_w = torch.where(u >= 0.0, taus, one_m_taus)
    row_loss = (asym_w * base_huber).mean(dim=0)
    inv_qk = 1.0 / (float(q) * huber_kappa)
    grad_sorted = (one_m_taus * u_neg - taus * u_pos) * inv_qk
    grad_raw = torch.zeros_like(grad_sorted).scatter(0, perm, grad_sorted)
    return rearranged, grad_raw, row_loss


def create_inputs(config: dict, device: torch.device):
    m, q = config["M"], config["Q"]
    rng = np.random.default_rng(20261116 + m + q * 31)
    raw = rng.normal(0.0, 1.2, size=(q, m)).astype(np.float32)
    targets = rng.normal(0.0, 1.0, size=(m,)).astype(np.float32)
    levels = np.linspace(1.0 / (q + 1), q / (q + 1), q, dtype=np.float32)
    return (
        torch.from_numpy(raw).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(levels).to(device),
    )


def run_case(
    config: dict, device: torch.device, operator: DirectQuantileHuberMonotonicRearrangeGrad
):
    inputs = create_inputs(config, device)
    kappa = config["kappa"]
    expected_np = quantile_huber_monotonic_rearrange_grad_reference(
        inputs[0].cpu().numpy(),
        inputs[1].cpu().numpy(),
        inputs[2].cpu().numpy(),
        huber_kappa=kappa,
    )
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*inputs, huber_kappa=kappa)
    torch.npu.synchronize()
    differences = [float((ref - res).abs().max()) for ref, res in zip(expected, actual)]

    _, eager = timed(partial(run_pytorch_reference, *inputs, kappa))
    _, strong = timed(partial(run_pytorch_strong, *inputs, kappa))
    _, fused = timed(partial(operator, *inputs, kappa))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(differences),
            "diff_rearranged": differences[0],
            "diff_grad_raw": differences[1],
            "diff_row_loss": differences[2],
            "passed": precision_passed(differences, 1e-4),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "fused_quantile_huber_rearrange_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/quantile_huber_monotonic_rearrange_grad_benchmark_910c.json"),
    )
    args = parser.parse_args()
    configs = [
        {"name": "Chronos2_Q9_M8192", "M": 8192, "Q": 9, "kappa": 0.1},
        {"name": "TimesFM_Q13_M16384", "M": 16384, "Q": 13, "kappa": 0.1},
        {"name": "ProbLoad_Q16_M32768", "M": 32768, "Q": 16, "kappa": 0.1},
        {"name": "DenseGrid_Q21_M65536", "M": 65536, "Q": 21, "kappa": 0.1},
    ]
    operator = DirectQuantileHuberMonotonicRearrangeGrad(args.build_dir)
    results = [run_case(cfg, torch.device("npu:0"), operator) for cfg in configs]
    data = {
        "candidate": "QuantileHuberMonotonicRearrangeGradFused",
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

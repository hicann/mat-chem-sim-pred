# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark GaussianMixtureCrpsGradFused on Ascend NPU."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import math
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
from reference.reference import gaussian_mixture_crps_grad_reference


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


class DirectGaussianMixtureCrpsGrad:
    def __init__(self, build_dir: Path):
        kernel = build_dir / "libgaussian_mixture_crps_grad_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libgaussian_mixture_crps_grad_kernel.so"
        ctypes.CDLL(str(kernel), ctypes.RTLD_GLOBAL)
        host_p = build_dir / "libgaussian_mixture_crps_grad_host.so"
        if not host_p.is_file():
            host_p = build_dir / "lib" / "libgaussian_mixture_crps_grad_host.so"
        host = ctypes.CDLL(str(host_p))
        self.fn = host.aclnnGaussianMixtureCrpsGrad
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int64] * 2 + [ctypes.c_float, ctypes.c_void_p]

    def __call__(
        self,
        y_target: torch.Tensor,
        weights: torch.Tensor,
        means: torch.Tensor,
        stds: torch.Tensor,
        min_std: float = 1.0e-4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, num_k = weights.shape
        crps = torch.empty((batch,), dtype=torch.float32, device=weights.device)
        gw = torch.empty((batch, num_k), dtype=torch.float32, device=weights.device)
        gmu = torch.empty((batch, num_k), dtype=torch.float32, device=weights.device)
        gsig = torch.empty((batch, num_k), dtype=torch.float32, device=weights.device)
        stream = torch.npu.current_stream().npu_stream
        rc = self.fn(
            ctypes.c_void_p(y_target.data_ptr()),
            ctypes.c_void_p(weights.data_ptr()),
            ctypes.c_void_p(means.data_ptr()),
            ctypes.c_void_p(stds.data_ptr()),
            ctypes.c_void_p(crps.data_ptr()),
            ctypes.c_void_p(gw.data_ptr()),
            ctypes.c_void_p(gmu.data_ptr()),
            ctypes.c_void_p(gsig.data_ptr()),
            ctypes.c_int64(batch),
            ctypes.c_int64(num_k),
            ctypes.c_float(min_std),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnGaussianMixtureCrpsGrad failed: {rc}")
        return crps, gw, gmu, gsig


def _torch_pdf_cdf(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * z * z)
    cdf = 0.5 * (1.0 + torch.erf(z * (1.0 / math.sqrt(2.0))))
    return pdf, cdf


def run_pytorch_reference(
    y_target: torch.Tensor,
    weights: torch.Tensor,
    means: torch.Tensor,
    stds: torch.Tensor,
    min_std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sig = stds.clamp(min=min_std)
    delta_y = y_target.unsqueeze(-1) - means
    pdf_y, cdf_y = _torch_pdf_cdf(delta_y / sig)
    a_y = delta_y * (2.0 * cdf_y - 1.0) + 2.0 * sig * pdf_y

    delta_ij = means.unsqueeze(-1) - means.unsqueeze(1)
    s_ij = torch.sqrt(sig.unsqueeze(-1).pow(2) + sig.unsqueeze(1).pow(2))
    pdf_ij, cdf_ij = _torch_pdf_cdf(delta_ij / s_ij)
    a_ij = delta_ij * (2.0 * cdf_ij - 1.0) + 2.0 * s_ij * pdf_ij
    ww_ij = weights.unsqueeze(-1) * weights.unsqueeze(1)

    crps = (weights * a_y).sum(dim=-1) - 0.5 * (ww_ij * a_ij).sum(dim=(1, 2))
    grad_w = a_y - torch.bmm(a_ij, weights.unsqueeze(-1)).squeeze(-1)
    grad_mu = -weights * (2.0 * cdf_y - 1.0) - (ww_ij * (2.0 * cdf_ij - 1.0)).sum(dim=-1)
    grad_sig = 2.0 * weights * pdf_y - 2.0 * (ww_ij * (sig.unsqueeze(-1) / s_ij) * pdf_ij).sum(dim=-1)
    return crps, grad_w, grad_mu, grad_sig


def run_pytorch_strong(
    y_target: torch.Tensor,
    weights: torch.Tensor,
    means: torch.Tensor,
    stds: torch.Tensor,
    min_std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strong vectorized baseline minimizing temporary allocations and reusing Z^2."""
    sig = stds.clamp(min=min_std)
    dy = y_target[:, None] - means
    zy = dy / sig
    pdf_y = 0.3989422804014327 * torch.exp(-0.5 * zy * zy)
    two_cdf_m1_y = torch.erf(zy * 0.7071067811865475)
    a_y = dy * two_cdf_m1_y + 2.0 * sig * pdf_y

    dij = means[:, :, None] - means[:, None, :]
    sig2 = sig * sig
    s_ij = torch.sqrt(sig2[:, :, None] + sig2[:, None, :])
    zij = dij / s_ij
    pdf_ij = 0.3989422804014327 * torch.exp(-0.5 * zij * zij)
    two_cdf_m1_ij = torch.erf(zij * 0.7071067811865475)
    a_ij = dij * two_cdf_m1_ij + 2.0 * s_ij * pdf_ij
    ww = weights[:, :, None] * weights[:, None, :]

    crps = (weights * a_y).sum(dim=-1) - 0.5 * (ww * a_ij).sum(dim=(1, 2))
    grad_w = a_y - torch.bmm(a_ij, weights[:, :, None]).squeeze(-1)
    grad_mu = -weights * two_cdf_m1_y - (ww * two_cdf_m1_ij).sum(dim=-1)
    pair_sig_term = (ww * (pdf_ij / s_ij)).sum(dim=-1)
    grad_sig = 2.0 * weights * pdf_y - 2.0 * sig * pair_sig_term
    return crps, grad_w, grad_mu, grad_sig


def create_inputs(config: dict, device: torch.device):
    b, k = config["B"], config["K"]
    rng = np.random.default_rng(20261116 + b + k * 41)
    raw_w = rng.uniform(0.2, 1.0, size=(b, k)).astype(np.float32)
    weights = (raw_w / raw_w.sum(axis=-1, keepdims=True)).astype(np.float32)
    means = rng.normal(0.0, 1.2, size=(b, k)).astype(np.float32)
    stds = rng.uniform(0.15, 1.5, size=(b, k)).astype(np.float32)
    y_target = rng.normal(0.0, 1.5, size=(b,)).astype(np.float32)
    return tuple(torch.from_numpy(arr).to(device) for arr in (y_target, weights, means, stds))


def run_case(config: dict, device: torch.device, operator: DirectGaussianMixtureCrpsGrad):
    inputs = create_inputs(config, device)
    min_std = config["min_std"]
    expected_np = gaussian_mixture_crps_grad_reference(*[t.cpu().numpy() for t in inputs], min_std=min_std)
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*inputs, min_std=min_std)
    torch.npu.synchronize()
    differences = [float((ref - res).abs().max()) for ref, res in zip(expected, actual)]

    _, eager = timed(partial(run_pytorch_reference, *inputs, min_std))
    _, strong = timed(partial(run_pytorch_strong, *inputs, min_std))
    _, fused = timed(partial(operator, *inputs, min_std=min_std))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(differences),
            "diff_crps": differences[0],
            "diff_grad_w": differences[1],
            "diff_grad_mu": differences[2],
            "diff_grad_std": differences[3],
            "passed": precision_passed(differences, 1e-4),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "fused_gmm_crps_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/gaussian_mixture_crps_grad_benchmark_910c.json"),
    )
    args = parser.parse_args()
    configs = [
        {"name": "EnergyProb_B2048_K5", "B": 2048, "K": 5, "min_std": 1e-4},
        {"name": "WeatherEns_B4096_K8", "B": 4096, "K": 8, "min_std": 1e-4},
        {"name": "DemandMix_B8192_K12", "B": 8192, "K": 12, "min_std": 1e-4},
        {"name": "LargeFleet_B16384_K16", "B": 16384, "K": 16, "min_std": 1e-4},
    ]
    operator = DirectGaussianMixtureCrpsGrad(args.build_dir)
    results = [run_case(cfg, torch.device("npu:0"), operator) for cfg in configs]
    data = {
        "candidate": "GaussianMixtureCrpsGradFused",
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

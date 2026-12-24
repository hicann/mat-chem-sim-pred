# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark GatedDeltanetChunkScanFused on Ascend NPU."""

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
    import torch_npu  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - imported via importorskip in device tests
    torch = None  # type: ignore[assignment]
    torch_npu = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_evidence import precision_passed, require_precision_pass
from reference.reference import gated_deltanet_chunk_scan_reference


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


class DirectGatedDeltanetChunkScan:
    """Direct ctypes wrapper around aclnnGatedDeltanetChunkScan."""

    def __init__(self, build_dir: Path):
        kernel = build_dir / "libgated_deltanet_chunk_scan_kernel.so"
        if not kernel.is_file():
            kernel = build_dir / "lib" / "libgated_deltanet_chunk_scan_kernel.so"
        ctypes.CDLL(str(kernel))
        host_path = build_dir / "libgated_deltanet_chunk_scan_host.so"
        if not host_path.is_file():
            host_path = build_dir / "lib" / host_path.name
        host = ctypes.CDLL(str(host_path))
        self.fn = host.aclnnGatedDeltanetChunkScan
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]

    def __call__(
        self,
        q: "torch.Tensor",
        k: "torch.Tensor",
        v: "torch.Tensor",
        alpha: "torch.Tensor",
        beta: "torch.Tensor",
        init_state: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        b, h, l, d = q.shape  # noqa: E741
        out = torch.empty_like(q)
        final_state = torch.empty_like(init_state)
        stream = torch.npu.current_stream().npu_stream
        ret = self.fn(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(alpha.data_ptr()),
            ctypes.c_void_p(beta.data_ptr()),
            ctypes.c_void_p(init_state.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(final_state.data_ptr()),
            ctypes.c_int64(b),
            ctypes.c_int64(h),
            ctypes.c_int64(l),
            ctypes.c_int64(d),
            ctypes.c_void_p(stream),
        )
        if ret != 0:
            raise RuntimeError(f"aclnnGatedDeltanetChunkScan failed with code {ret}")
        return out, final_state


def run_pytorch_reference(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    alpha: "torch.Tensor",
    beta: "torch.Tensor",
    init_state: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    seq_len = q.shape[2]
    state = init_state.clone()
    out = torch.empty_like(q)
    for t in range(seq_len):
        k_t = k[:, :, t, :].unsqueeze(-1)
        pred_v = torch.matmul(state, k_t).squeeze(-1)
        u_t = beta[:, :, t].unsqueeze(-1) * (v[:, :, t, :] - pred_v)
        state = alpha[:, :, t, None, None] * state + torch.matmul(
            u_t.unsqueeze(-1), k_t.transpose(-1, -2)
        )
        out[:, :, t, :] = torch.matmul(state, q[:, :, t, :].unsqueeze(-1)).squeeze(-1)
    return out, state


def run_pytorch_strong(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    alpha: "torch.Tensor",
    beta: "torch.Tensor",
    init_state: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    b, h, l, d = q.shape  # noqa: E741
    bh = b * h
    state = init_state.reshape(bh, d, d).clone()
    q_bh, k_bh, v_bh = (x.reshape(bh, l, d) for x in (q, k, v))
    a_bh = alpha.reshape(bh, l, 1, 1)
    b_bh = beta.reshape(bh, l, 1)
    out = torch.empty((bh, l, d), dtype=q.dtype, device=q.device)
    for t in range(l):
        k_t = k_bh[:, t, :].unsqueeze(-1)
        pred_v = torch.bmm(state, k_t).squeeze(-1)
        u_t = b_bh[:, t] * (v_bh[:, t, :] - pred_v)
        state = a_bh[:, t] * state + torch.bmm(u_t.unsqueeze(-1), k_t.transpose(1, 2))
        out[:, t, :] = torch.bmm(state, q_bh[:, t, :].unsqueeze(-1)).squeeze(-1)
    return out.reshape(b, h, l, d), state.reshape(b, h, d, d)


def create_inputs(config: dict, device):
    b, h, l, d = config["B"], config["H"], config["L"], config["D"]  # noqa: E741
    rng = np.random.default_rng(20261116 + b * 31 + h * 17 + l + d)
    scale = 1.0 / np.sqrt(float(d))
    q_np = (rng.standard_normal((b, h, l, d)) * scale).astype(np.float32)
    k_np = (rng.standard_normal((b, h, l, d)) * scale).astype(np.float32)
    v_np = rng.uniform(-1.0, 1.0, size=(b, h, l, d)).astype(np.float32)
    alpha_np = rng.uniform(0.85, 0.999, size=(b, h, l)).astype(np.float32)
    beta_np = rng.uniform(0.1, 1.2, size=(b, h, l)).astype(np.float32)
    s0_np = (rng.standard_normal((b, h, d, d)) * 0.1).astype(np.float32)
    return tuple(
        torch.from_numpy(arr).to(device)
        for arr in (q_np, k_np, v_np, alpha_np, beta_np, s0_np)
    )


def run_case(config: dict, device, operator: DirectGatedDeltanetChunkScan) -> dict:
    inputs = create_inputs(config, device)
    expected_np = gated_deltanet_chunk_scan_reference(*(x.cpu().numpy() for x in inputs))
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*inputs)
    torch.npu.synchronize()
    diffs = [float((ref - res).abs().max()) for ref, res in zip(expected, actual)]
    _, eager = timed(partial(run_pytorch_reference, *inputs))
    _, strong = timed(partial(run_pytorch_strong, *inputs))
    _, fused = timed(partial(operator, *inputs))
    return {
        "config": config,
        "precision": {
            "max_abs_diff": max(diffs),
            "diff_out": diffs[0],
            "diff_final_state": diffs[1],
            "passed": precision_passed(diffs, 1e-4),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "fused_gated_deltanet_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def _benchmark_configs() -> list[dict]:
    return [
        {"name": "RegimeForecast_B8_H8_L128_D32", "B": 8, "H": 8, "L": 128, "D": 32},
        {"name": "SensorBackbone_B8_H8_L256_D64", "B": 8, "H": 8, "L": 256, "D": 64},
        {"name": "LongHorizon_B16_H8_L512_D64", "B": 16, "H": 8, "L": 512, "D": 64},
        {"name": "UltraContext_B8_H8_L1024_D64", "B": 8, "H": 8, "L": 1024, "D": 64},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/gated_deltanet_chunk_scan_benchmark.json"),
    )
    args = parser.parse_args()
    if torch is None or torch_npu is None:
        raise RuntimeError("torch and torch_npu are required to run NPU benchmark")

    operator = DirectGatedDeltanetChunkScan(args.build_dir)
    device = torch.device("npu:0")
    results = [run_case(cfg, device, operator) for cfg in _benchmark_configs()]
    payload = {
        "candidate": "GatedDeltanetChunkScanFused",
        "device": torch.npu.get_device_name(0),
        "pytorch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    require_precision_pass(results, 1e-4)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(__name__).info("Saved benchmark results to %s", args.output)


if __name__ == "__main__":
    main()

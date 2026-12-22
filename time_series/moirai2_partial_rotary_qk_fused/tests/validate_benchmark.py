# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark Moirai2PartialRotaryQkFused on Ascend NPU."""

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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_evidence import precision_passed, require_precision_pass  # noqa: E402
from reference.reference import moirai2_partial_rotary_qk_fused_reference  # noqa: E402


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


def _find_lib(build_dir: Path, filename: str) -> Path:
    direct = build_dir / filename
    return direct if direct.is_file() else build_dir / "lib" / filename


class DirectMoirai2PartialRotaryQkFused:
    def __init__(self, build_dir: Path):
        kernel = _find_lib(build_dir, "libmoirai2_partial_rotary_qk_fused_kernel.so")
        host = _find_lib(build_dir, "libmoirai2_partial_rotary_qk_fused_host.so")
        ctypes.CDLL(str(kernel), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(host), mode=ctypes.RTLD_GLOBAL)
        self.fn = lib.aclnnMoirai2PartialRotaryQkFused
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = (
            [ctypes.c_void_p] * 7
            + [ctypes.c_int64] * 6
            + [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
        )

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        sequence_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tensors = [t.contiguous() for t in (query, key, cosine, sine, sequence_id)]
        q_c, k_c, cos_c, sin_c, seq_c = tensors
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        batch, heads, seq_len, head_dim = q_c.shape
        table_len, rotary_dim = cos_c.shape
        stream = torch.npu.current_stream().npu_stream
        rc = self.fn(
            ctypes.c_void_p(q_c.data_ptr()),
            ctypes.c_void_p(k_c.data_ptr()),
            ctypes.c_void_p(cos_c.data_ptr()),
            ctypes.c_void_p(sin_c.data_ptr()),
            ctypes.c_void_p(seq_c.data_ptr()),
            ctypes.c_void_p(q_out.data_ptr()),
            ctypes.c_void_p(k_out.data_ptr()),
            batch,
            heads,
            seq_len,
            head_dim,
            rotary_dim,
            table_len,
            None,
            0,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnMoirai2PartialRotaryQkFused failed with rc={rc}")
        return q_out, k_out


def _rotate_half_pairs(rotary: torch.Tensor) -> torch.Tensor:
    pairs = rotary.reshape(*rotary.shape[:-1], -1, 2)
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape_as(rotary)


def run_pytorch_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    sequence_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cosine.shape[1]
    cos_sel = cosine[sequence_id].unsqueeze(1)
    sin_sel = sine[sequence_id].unsqueeze(1)
    q_rot = cos_sel * query[..., :rotary_dim] + sin_sel * _rotate_half_pairs(
        query[..., :rotary_dim]
    )
    k_rot = cos_sel * key[..., :rotary_dim] + sin_sel * _rotate_half_pairs(
        key[..., :rotary_dim]
    )
    return (
        torch.cat((q_rot, query[..., rotary_dim:]), dim=-1),
        torch.cat((k_rot, key[..., rotary_dim:]), dim=-1),
    )


def run_pytorch_strong(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    sequence_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cosine.shape[1]
    qk = torch.stack((query, key), dim=0)
    rot = qk[..., :rotary_dim]
    even, odd = rot[..., 0::2], rot[..., 1::2]
    cos_sel = cosine[sequence_id][None, :, None, :, :]
    sin_sel = sine[sequence_id][None, :, None, :, :]
    y_even = cos_sel[..., 0::2] * even - sin_sel[..., 0::2] * odd
    y_odd = cos_sel[..., 1::2] * odd + sin_sel[..., 1::2] * even
    proj = torch.stack((y_even, y_odd), dim=-1).flatten(-2)
    merged = torch.cat((proj, qk[..., rotary_dim:]), dim=-1)
    return merged[0], merged[1]


class _TorchAirWrapper(nn.Module):
    def forward(self, query, key, cosine, sine, sequence_id):
        return run_pytorch_eager(query, key, cosine, sine, sequence_id)


def run_torchair_optional(inputs, enable_torchair: bool):
    if not enable_torchair:
        return {"status": "skipped"}
    try:
        compiled = torch.compile(
            _TorchAirWrapper().eval().to(inputs[0].device),
            backend="npu",
            fullgraph=True,
            dynamic=False,
        )
        _, timing = timed(lambda: compiled(*inputs))
        timing["status"] = "passed"
        return timing
    except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def create_inputs(cfg: dict, device: torch.device):
    b, h, l, d, r, t = cfg["B"], cfg["H"], cfg["L"], cfg["D"], cfg["R"], cfg["T"]  # noqa: E741
    rng = np.random.default_rng(20260725 + b + l + d)
    q_np = rng.standard_normal((b, h, l, d), dtype=np.float32)
    k_np = rng.standard_normal((b, h, l, d), dtype=np.float32)
    theta = 1.0 / np.power(10000.0, np.arange(0, r, 2, dtype=np.float32) / r)
    angles = np.repeat(np.outer(np.arange(t, dtype=np.float32), theta), 2, axis=-1)
    cos_np = np.cos(angles).astype(np.float32)
    sin_np = np.sin(angles).astype(np.float32)
    seq_np = rng.integers(0, t, size=(b, l), dtype=np.int64)
    np_inputs = (q_np, k_np, cos_np, sin_np, seq_np)
    dev_inputs = tuple(torch.from_numpy(x).to(device) for x in np_inputs)
    return np_inputs, dev_inputs


def run_case(cfg: dict, device: torch.device, operator, enable_torchair: bool) -> dict:
    np_inputs, dev_inputs = create_inputs(cfg, device)
    expected_np = moirai2_partial_rotary_qk_fused_reference(*np_inputs)
    expected = [torch.from_numpy(x).to(device) for x in expected_np]
    actual = operator(*dev_inputs)
    torch.npu.synchronize()
    diffs = [float((ref - obs).abs().max().item()) for ref, obs in zip(expected, actual)]
    _, eager = timed(partial(run_pytorch_eager, *dev_inputs))
    _, strong = timed(partial(run_pytorch_strong, *dev_inputs))
    torchair = run_torchair_optional(dev_inputs, enable_torchair)
    _, fused = timed(partial(operator, *dev_inputs))
    return {
        "config": cfg,
        "precision": {
            "max_abs_diff": max(diffs),
            "diff_query_output": diffs[0],
            "diff_key_output": diffs[1],
            "passed": precision_passed(diffs, 1e-5),
        },
        "pytorch_ms": eager,
        "strong_ms": strong,
        "torchair_ms": torchair,
        "fused_ms": fused,
        "speedup": eager["median_ms"] / fused["median_ms"],
        "speedup_vs_strong": strong["median_ms"] / fused["median_ms"],
    }


def _default_configs() -> list[dict]:
    return [
        {"name": "Moirai2Small_B4_H6_L10_D64_R32", "B": 4, "H": 6, "L": 10, "D": 64, "R": 32, "T": 512},
        {"name": "Moirai2Batch_B32_H6_L10_D64_R32", "B": 32, "H": 6, "L": 10, "D": 64, "R": 32, "T": 512},
        {"name": "Moirai2Ctx512_B32_H6_L36_D64_R32", "B": 32, "H": 6, "L": 36, "D": 64, "R": 32, "T": 512},
        {"name": "Moirai2Ctx960_B32_H6_L64_D64_R32", "B": 32, "H": 6, "L": 64, "D": 64, "R": 32, "T": 512},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/moirai2_partial_rotary_qk_fused_benchmark.json"),
    )
    parser.add_argument("--enable-torchair", action="store_true")
    args = parser.parse_args()

    import torch_npu

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    operator = DirectMoirai2PartialRotaryQkFused(args.build_dir)
    results = [
        run_case(cfg, device, operator, args.enable_torchair)
        for cfg in _default_configs()
    ]
    payload = {
        "candidate": "Moirai2PartialRotaryQkFused",
        "device": torch.npu.get_device_name(0),
        "pytorch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    require_precision_pass(results, 1e-5)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(__name__).info("Saved benchmark results to %s", args.output)


if __name__ == "__main__":
    main()

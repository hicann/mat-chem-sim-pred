# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark KairosDynamicPatchSplitFused on Ascend NPU."""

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
from reference.reference import kairos_dynamic_patch_split_fused_reference  # noqa: E402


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


class DirectKairosDynamicPatchSplitFused:
    def __init__(self, build_dir: Path):
        kernel = _find_lib(build_dir, "libkairos_dynamic_patch_split_fused_kernel.so")
        host = _find_lib(build_dir, "libkairos_dynamic_patch_split_fused_host.so")
        ctypes.CDLL(str(kernel), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(host), mode=ctypes.RTLD_GLOBAL)
        self.fn = lib.aclnnKairosDynamicPatchSplitFused
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = (
            [ctypes.c_void_p] * 11 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
        )

    def __call__(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        size: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        to_divide: torch.Tensor,
        output_patches: int,
    ):
        x_c, m_c, s_c, w_c, i_c = (t.contiguous() for t in (x, mask, size, weights, indices))
        d_c = to_divide.to(torch.uint8).contiguous()
        batch, in_patches, patch_size = x_c.shape
        experts = w_c.shape[2]
        dev = x_c.device
        outputs = (
            torch.empty((batch, output_patches, patch_size), dtype=torch.float32, device=dev),
            torch.empty((batch, output_patches, patch_size), dtype=torch.float32, device=dev),
            torch.empty((batch, output_patches), dtype=torch.int64, device=dev),
            torch.empty((batch, output_patches, experts), dtype=torch.float32, device=dev),
            torch.empty((batch, output_patches, experts), dtype=torch.int64, device=dev),
        )
        ptrs = [ctypes.c_void_p(t.data_ptr()) for t in (x_c, m_c, s_c, w_c, i_c, d_c, *outputs)]
        rc = self.fn(
            *ptrs,
            batch,
            in_patches,
            output_patches,
            patch_size,
            experts,
            ctypes.c_void_p(torch.npu.current_stream().npu_stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnKairosDynamicPatchSplitFused failed with rc={rc}")
        return outputs


def run_pytorch_eager(x, mask, size, weights, indices, to_divide):
    batch, patches, patch_size = x.shape
    div_bool = to_divide.bool()
    output_patches = patches + int(div_bool.sum(dim=1).max().item())
    batch_idx = torch.arange(batch, device=x.device)[:, None].expand(-1, patches)
    positions = torch.arange(patches, device=x.device)[None, :] + torch.cumsum(
        div_bool.float(), dim=1
    ).long()
    xo = torch.zeros((batch, output_patches, patch_size), device=x.device, dtype=x.dtype)
    mo = torch.zeros_like(xo)
    so = torch.zeros((batch, output_patches), device=x.device, dtype=size.dtype)
    wo = torch.zeros((batch, output_patches, weights.shape[-1]), device=x.device, dtype=weights.dtype)
    io = torch.zeros((batch, output_patches, indices.shape[-1]), device=x.device, dtype=indices.dtype)
    undiv = ~div_bool
    xo[batch_idx[undiv], positions[undiv]] = x[undiv]
    mo[batch_idx[undiv], positions[undiv]] = mask[undiv]
    so[batch_idx[undiv], positions[undiv]] = size[undiv]
    wo[batch_idx[undiv], positions[undiv]] = weights[undiv]
    io[batch_idx[undiv], positions[undiv]] = indices[undiv]
    _fill_eager_divided((x, mask, size, weights, indices), div_bool, batch_idx, positions, (xo, mo, so, wo, io))
    return xo, mo, so, wo, io


def _fill_eager_divided(inputs, div, b_idx, pos, outputs):
    x, mask, size, weights, indices = inputs
    xo, mo, so, wo, io = outputs
    patch_size = x.shape[2]
    div_s = size[div].div(2, rounding_mode="floor")
    sec_s = size[div] - div_s
    grid = torch.arange(patch_size, device=x.device)[None, :]
    xo[b_idx[div], pos[div] - 1] = torch.where(grid < div_s[:, None], x[div], 0.0)
    mo[b_idx[div], pos[div] - 1] = torch.where(grid < div_s[:, None], mask[div], 0.0)
    so[b_idx[div], pos[div] - 1] = div_s
    wo[b_idx[div], pos[div] - 1] = weights[div]
    io[b_idx[div], pos[div] - 1] = indices[div]
    g_idx = torch.clamp(grid + div_s[:, None], max=patch_size - 1)
    xo[b_idx[div], pos[div]] = torch.where(grid < sec_s[:, None], torch.gather(x[div], 1, g_idx), 0.0)
    mo[b_idx[div], pos[div]] = torch.where(grid < sec_s[:, None], torch.gather(mask[div], 1, g_idx), 0.0)
    so[b_idx[div], pos[div]] = sec_s
    wo[b_idx[div], pos[div]] = weights[div]
    io[b_idx[div], pos[div]] = indices[div]


def run_pytorch_strong(x, mask, size, weights, indices, to_divide, output_patches: int):
    batch, _, patch_size = x.shape
    div = to_divide.bool()
    reps = 1 + div.long()
    dst0 = torch.cumsum(reps, dim=1) - reps
    dst1 = torch.clamp(dst0 + 1, max=output_patches - 1)
    flat_base = (torch.arange(batch, device=x.device) * output_patches)[:, None]
    idx0 = (flat_base + dst0).reshape(-1)
    idx1 = (flat_base + dst1).reshape(-1)

    first_s = torch.where(div, size // 2, size)
    second_s = torch.where(div, size - first_s, torch.zeros_like(size))
    grid = torch.arange(patch_size, device=x.device)[None, None, :]
    x0 = torch.where(div[..., None], torch.where(grid < first_s[..., None], x, 0.0), x)
    m0 = torch.where(div[..., None], torch.where(grid < first_s[..., None], mask, 0.0), mask)
    g_idx = torch.clamp(grid + first_s[..., None], max=patch_size - 1).expand_as(x)
    x1 = torch.where(grid < second_s[..., None], torch.gather(x, 2, g_idx), 0.0)
    m1 = torch.where(grid < second_s[..., None], torch.gather(mask, 2, g_idx), 0.0)
    return _scatter_strong_outputs(
        (batch, output_patches, patch_size),
        (weights, indices),
        (div, idx0, idx1),
        (x0, m0, x1, m1, first_s, second_s),
    )


def _scatter_strong_outputs(dims, meta, indices_pack, halves):
    batch, out_p, patch_size = dims
    weights, indices = meta
    div, idx0, idx1 = indices_pack
    x0, m0, x1, m1, first_s, second_s = halves
    total = batch * out_p
    experts = weights.shape[2]
    dev = x0.device
    xo = torch.zeros((total, patch_size), dtype=torch.float32, device=dev)
    mo = torch.zeros((total, patch_size), dtype=torch.float32, device=dev)
    so = torch.zeros((total,), dtype=torch.int64, device=dev)
    wo = torch.zeros((total, experts), dtype=torch.float32, device=dev)
    io = torch.zeros((total, experts), dtype=torch.int64, device=dev)
    xo.index_copy_(0, idx0, x0.reshape(-1, patch_size))
    mo.index_copy_(0, idx0, m0.reshape(-1, patch_size))
    so.index_copy_(0, idx0, first_s.reshape(-1))
    wo.index_copy_(0, idx0, weights.reshape(-1, experts))
    io.index_copy_(0, idx0, indices.reshape(-1, experts))
    div_flat = div.reshape(-1)
    if bool(div_flat.any()):
        sel = idx1[div_flat]
        xo.index_copy_(0, sel, x1.reshape(-1, patch_size)[div_flat])
        mo.index_copy_(0, sel, m1.reshape(-1, patch_size)[div_flat])
        so.index_copy_(0, sel, second_s.reshape(-1)[div_flat])
        wo.index_copy_(0, sel, weights.reshape(-1, experts)[div_flat])
        io.index_copy_(0, sel, indices.reshape(-1, experts)[div_flat])
    return (
        xo.view(batch, out_p, patch_size),
        mo.view(batch, out_p, patch_size),
        so.view(batch, out_p),
        wo.view(batch, out_p, experts),
        io.view(batch, out_p, experts),
    )


class _TorchAirWrapper(nn.Module):
    def __init__(self, output_patches: int):
        super().__init__()
        self.output_patches = output_patches

    def forward(self, x, mask, size, weights, indices, to_divide):
        return run_pytorch_strong(
            x, mask, size, weights, indices, to_divide, self.output_patches
        )


def run_torchair_optional(inputs, output_patches: int, enable_torchair: bool):
    if not enable_torchair:
        return {"status": "skipped"}
    try:
        compiled = torch.compile(
            _TorchAirWrapper(output_patches).eval().to(inputs[0].device),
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
    b, p_in, s, e = cfg["B"], cfg["P_in"], cfg["S"], cfg["E"]
    rng = np.random.default_rng(20260727 + b + p_in + s)
    x_np = rng.standard_normal((b, p_in, s), dtype=np.float32)
    m_np = (rng.uniform(size=(b, p_in, s)) > 0.1).astype(np.float32)
    s_np = np.full((b, p_in), s, dtype=np.int64)
    w_np = rng.uniform(0.1, 1.0, size=(b, p_in, e)).astype(np.float32)
    i_np = rng.integers(0, 5, size=(b, p_in, e), dtype=np.int64)
    d_np = np.broadcast_to((np.arange(p_in) % 2 == 0)[None, :], (b, p_in)).astype(np.uint8).copy()
    p_out = p_in + int(np.max(np.sum(d_np, axis=1)))
    np_inputs = (x_np, m_np, s_np, w_np, i_np, d_np)
    dev_inputs = tuple(torch.from_numpy(arr).to(device) for arr in np_inputs)
    return np_inputs, dev_inputs, p_out


def run_case(cfg: dict, device: torch.device, operator, enable_torchair: bool) -> dict:
    np_inputs, dev_inputs, p_out = create_inputs(cfg, device)
    expected_np = kairos_dynamic_patch_split_fused_reference(*np_inputs, output_patches=p_out)
    expected = [torch.from_numpy(arr).to(device) for arr in expected_np]
    actual = operator(*dev_inputs, output_patches=p_out)
    torch.npu.synchronize()
    diffs = [
        float((ref.float() - obs.float()).abs().max().item())
        for ref, obs in zip(expected, actual)
    ]
    _, eager = timed(partial(run_pytorch_eager, *dev_inputs))
    _, strong = timed(partial(run_pytorch_strong, *dev_inputs, p_out))
    torchair = run_torchair_optional(dev_inputs, p_out, enable_torchair)
    _, fused = timed(partial(operator, *dev_inputs, output_patches=p_out))
    return {
        "config": {**cfg, "P_out": p_out},
        "precision": {
            "max_abs_diff": max(diffs),
            "diffs_by_output": diffs,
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
        {"name": "Kairos50M_B4_P4_S128_E3", "B": 4, "P_in": 4, "S": 128, "E": 3},
        {"name": "Kairos50M_B16_P8_S128_E3", "B": 16, "P_in": 8, "S": 128, "E": 3},
        {"name": "Kairos50M_B32_P16_S128_E3", "B": 32, "P_in": 16, "S": 128, "E": 3},
        {"name": "Kairos50M_Level2_B32_P32_S128_E3", "B": 32, "P_in": 32, "S": 128, "E": 3},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/kairos_dynamic_patch_split_fused_benchmark.json"),
    )
    parser.add_argument("--enable-torchair", action="store_true")
    args = parser.parse_args()

    import torch_npu

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    operator = DirectKairosDynamicPatchSplitFused(args.build_dir)
    results = [
        run_case(cfg, device, operator, args.enable_torchair)
        for cfg in _default_configs()
    ]
    payload = {
        "candidate": "KairosDynamicPatchSplitFused",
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

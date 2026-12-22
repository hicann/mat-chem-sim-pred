# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate and benchmark KairosPatchMetadataExpandFused on Ascend NPU."""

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
from reference.reference import kairos_patch_metadata_expand_fused_reference  # noqa: E402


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


class DirectKairosPatchMetadataExpandFused:
    def __init__(self, build_dir: Path):
        kernel = _find_lib(build_dir, "libkairos_patch_metadata_expand_fused_kernel.so")
        host = _find_lib(build_dir, "libkairos_patch_metadata_expand_fused_host.so")
        ctypes.CDLL(str(kernel), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(host), mode=ctypes.RTLD_GLOBAL)
        self.fn = lib.aclnnKairosPatchMetadataExpandFused
        self.fn.restype = ctypes.c_int32
        self.fn.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
        )

    def __call__(
        self,
        parent_mapping: torch.Tensor,
        position_mapping: torch.Tensor,
        routing_levels: torch.Tensor,
        to_divide: torch.Tensor,
        output_patches: int,
    ):
        # Explicitly materialize dense contiguous tensors so zero-stride `expand` views
        # from official Kairos `modeling_kairos` never pass aliased row pointers.
        par_c = parent_mapping.to(torch.int64).contiguous()
        pos_c = position_mapping.to(torch.int64).contiguous()
        rout_c = routing_levels.to(torch.int64).contiguous()
        div_c = to_divide.to(torch.uint8).contiguous()
        batch, in_patches = par_c.shape
        dev = par_c.device
        out_par = torch.empty((batch, output_patches), dtype=torch.int64, device=dev)
        out_pos = torch.empty((batch, output_patches, 2), dtype=torch.int64, device=dev)
        out_rout = torch.empty((batch, output_patches), dtype=torch.int64, device=dev)
        rc = self.fn(
            ctypes.c_void_p(par_c.data_ptr()),
            ctypes.c_void_p(pos_c.data_ptr()),
            ctypes.c_void_p(rout_c.data_ptr()),
            ctypes.c_void_p(div_c.data_ptr()),
            ctypes.c_void_p(out_par.data_ptr()),
            ctypes.c_void_p(out_pos.data_ptr()),
            ctypes.c_void_p(out_rout.data_ptr()),
            batch,
            in_patches,
            output_patches,
            ctypes.c_void_p(torch.npu.current_stream().npu_stream),
        )
        if rc != 0:
            raise RuntimeError(f"aclnnKairosPatchMetadataExpandFused failed with rc={rc}")
        return out_par, out_pos, out_rout


def run_pytorch_eager(parent, position, routing, divide, output_patches: int):
    batch, input_patches = parent.shape
    split = divide.bool()
    reps = 1 + split.long()
    dst = torch.cumsum(reps, dim=1) - reps
    b_idx = torch.arange(batch, device=parent.device).view(-1, 1).expand(-1, input_patches)
    out_par = torch.full((batch, output_patches), -1, dtype=torch.int64, device=parent.device)
    out_pos = torch.zeros((batch, output_patches, 2), dtype=torch.int64, device=parent.device)
    out_rout = torch.full_like(out_par, -1)
    out_par[b_idx, dst] = parent
    out_pos[b_idx, dst] = position
    out_rout[b_idx, dst] = routing
    sec = dst + 1
    mid = (position[:, :, 0] + position[:, :, 1]).div(2, rounding_mode="floor")
    out_pos[b_idx[split], dst[split], 1] = mid[split]
    out_par[b_idx[split], sec[split]] = parent[split]
    out_pos[b_idx[split], sec[split], 0] = mid[split]
    out_pos[b_idx[split], sec[split], 1] = position[:, :, 1][split]
    out_rout[b_idx[split], sec[split]] = routing[split]
    return out_par, out_pos, out_rout


def run_pytorch_strong(parent, position, routing, divide, output_patches: int):
    batch, _ = parent.shape
    split = divide.bool()
    reps = 1 + split.long()
    dst0 = torch.cumsum(reps, dim=1) - reps
    dst1 = torch.clamp(dst0 + 1, max=output_patches - 1)
    flat_base = (torch.arange(batch, device=parent.device) * output_patches)[:, None]
    idx0 = (flat_base + dst0).reshape(-1)
    idx1 = (flat_base + dst1).reshape(-1)

    starts, ends = position[:, :, 0], position[:, :, 1]
    mids = (starts >> 1) + (ends >> 1) + (starts & ends & 1)
    pos0 = torch.stack((starts, torch.where(split, mids, ends)), dim=-1)
    pos1 = torch.stack((mids, ends), dim=-1)

    total = batch * output_patches
    out_par = torch.full((total,), -1, dtype=torch.int64, device=parent.device)
    out_pos = torch.zeros((total, 2), dtype=torch.int64, device=parent.device)
    out_rout = torch.full((total,), -1, dtype=torch.int64, device=parent.device)
    out_par.index_copy_(0, idx0, parent.reshape(-1))
    out_pos.index_copy_(0, idx0, pos0.reshape(-1, 2))
    out_rout.index_copy_(0, idx0, routing.reshape(-1))
    split_flat = split.reshape(-1)
    if bool(split_flat.any()):
        sel = idx1[split_flat]
        out_par.index_copy_(0, sel, parent.reshape(-1)[split_flat])
        out_pos.index_copy_(0, sel, pos1.reshape(-1, 2)[split_flat])
        out_rout.index_copy_(0, sel, routing.reshape(-1)[split_flat])
    return (
        out_par.view(batch, output_patches),
        out_pos.view(batch, output_patches, 2),
        out_rout.view(batch, output_patches),
    )


class _TorchAirWrapper(nn.Module):
    def __init__(self, output_patches: int):
        super().__init__()
        self.output_patches = output_patches

    def forward(self, parent, position, routing, divide):
        return run_pytorch_strong(
            parent, position, routing, divide, self.output_patches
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
    b, p_in = cfg["B"], cfg["P_in"]
    rng = np.random.default_rng(20260727 + b + p_in)
    par_np = np.broadcast_to(np.arange(p_in, dtype=np.int64)[None, :], (b, p_in)).copy()
    pos_np = np.zeros((b, p_in, 2), dtype=np.int64)
    pos_np[:, :, 1] = 128
    rout_np = rng.integers(0, 3, size=(b, p_in), dtype=np.int64)
    div_np = (rout_np > 0).astype(np.uint8)
    p_out = p_in + int(np.max(np.sum(div_np, axis=1)))
    np_inputs = (par_np, pos_np, rout_np, div_np)
    # Include zero-stride expand view on device `parent` to verify contiguous materialization.
    par_dev = torch.arange(p_in, dtype=torch.int64, device=device).unsqueeze(0).expand(b, -1)
    dev_inputs = (
        par_dev,
        torch.from_numpy(pos_np).to(device),
        torch.from_numpy(rout_np).to(device),
        torch.from_numpy(div_np).to(device),
    )
    return np_inputs, dev_inputs, p_out


def run_case(cfg: dict, device: torch.device, operator, enable_torchair: bool) -> dict:
    np_inputs, dev_inputs, p_out = create_inputs(cfg, device)
    expected_np = kairos_patch_metadata_expand_fused_reference(*np_inputs, output_patches=p_out)
    expected = [torch.from_numpy(arr).to(device) for arr in expected_np]
    actual = operator(*dev_inputs, output_patches=p_out)
    torch.npu.synchronize()
    diffs = [
        float((ref.float() - obs.float()).abs().max().item())
        for ref, obs in zip(expected, actual)
    ]
    dense_inputs = tuple(t.contiguous() for t in dev_inputs)
    _, eager = timed(partial(run_pytorch_eager, *dense_inputs, p_out))
    _, strong = timed(partial(run_pytorch_strong, *dense_inputs, p_out))
    torchair = run_torchair_optional(dense_inputs, p_out, enable_torchair)
    _, fused = timed(partial(operator, *dev_inputs, output_patches=p_out))
    return {
        "config": {**cfg, "P_out": p_out},
        "precision": {
            "max_abs_diff": max(diffs),
            "diffs_by_output": diffs,
            "bitwise_equal": all(bool(torch.equal(r, o)) for r, o in zip(expected, actual)),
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
        {"name": "Kairos50M_B4_P4_Level0", "B": 4, "P_in": 4},
        {"name": "Kairos50M_B16_P8_Level0", "B": 16, "P_in": 8},
        {"name": "Kairos50M_B32_P16_Level0", "B": 32, "P_in": 16},
        {"name": "Kairos50M_B32_P32_Level1", "B": 32, "P_in": 32},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/kairos_patch_metadata_expand_fused_benchmark.json"),
    )
    parser.add_argument("--enable-torchair", action="store_true")
    args = parser.parse_args()

    import torch_npu

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    operator = DirectKairosPatchMetadataExpandFused(args.build_dir)
    results = [
        run_case(cfg, device, operator, args.enable_torchair)
        for cfg in _default_configs()
    ]
    payload = {
        "candidate": "KairosPatchMetadataExpandFused",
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

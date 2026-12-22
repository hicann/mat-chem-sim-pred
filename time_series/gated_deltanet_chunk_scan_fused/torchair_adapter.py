# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TorchAir / torch.library custom_op adapter and GE converter for Gated DeltaNet scan."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - handled cleanly on non-PyTorch hosts
    torch = None  # type: ignore[assignment]


_DEFAULT_BUILD_DIR = Path(__file__).resolve().parent / "build"
_NPU_LAUNCHER_CACHE: dict[str, Any] = {}


def _resolve_build_dir(build_dir: Path | None = None) -> Path:
    if build_dir is not None:
        return Path(build_dir)
    env_dir = os.environ.get("GATED_DELTANET_BUILD_DIR")
    return Path(env_dir) if env_dir else _DEFAULT_BUILD_DIR


def _load_aclnn_fn(build_dir: Path):
    key = str(build_dir.resolve())
    if key in _NPU_LAUNCHER_CACHE:
        return _NPU_LAUNCHER_CACHE[key]
    kernel_so = build_dir / "libgated_deltanet_chunk_scan_kernel.so"
    if not kernel_so.is_file():
        kernel_so = build_dir / "lib" / "libgated_deltanet_chunk_scan_kernel.so"
    host_so = build_dir / "libgated_deltanet_chunk_scan_host.so"
    if not kernel_so.is_file() or not host_so.is_file():
        return None
    ctypes.CDLL(str(kernel_so))
    host_lib = ctypes.CDLL(str(host_so))
    fn = host_lib.aclnnGatedDeltanetChunkScan
    fn.restype = ctypes.c_int32
    fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    _NPU_LAUNCHER_CACHE[key] = fn
    return fn


def has_compiled_npu_kernel(build_dir: Path | None = None) -> bool:
    """Return True when the compiled Ascend C host/kernel shared libraries exist."""
    target = _resolve_build_dir(build_dir)
    host_ok = (target / "libgated_deltanet_chunk_scan_host.so").is_file()
    kern_ok = (target / "libgated_deltanet_chunk_scan_kernel.so").is_file() or (
        target / "lib" / "libgated_deltanet_chunk_scan_kernel.so"
    ).is_file()
    return host_ok and kern_ok


def _in_range(val: int, low: int, high: int) -> bool:
    return low <= val <= high


def _check_bhl_d_bounds(b: int, h: int, l: int, d: int) -> None:  # noqa: E741
    if not (_in_range(b, 1, 256) and _in_range(h, 1, 32) and _in_range(l, 1, 4096)):
        raise ValueError(f"Unsupported (B, H, L)=({b}, {h}, {l})")
    if not _in_range(d, 8, 64) or (d % 8) != 0:
        raise ValueError(f"head_dim D={d} must be in [8, 64] and divisible by 8")


def _validate_tensor_meta(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    alpha: "torch.Tensor",
    beta: "torch.Tensor",
    init_state: "torch.Tensor",
) -> tuple[int, int, int, int]:
    if q.ndim != 4 or (k.shape, v.shape) != (q.shape, q.shape):
        raise ValueError("q, k, v must have matching 4D shape (B, H, L, D)")
    b, h, l, d = (int(x) for x in q.shape)  # noqa: E741
    _check_bhl_d_bounds(b, h, l, d)
    if (alpha.shape, beta.shape) != ((b, h, l), (b, h, l)):
        raise ValueError("alpha and beta must have shape (B, H, L)")
    if init_state.shape != (b, h, d, d):
        raise ValueError("init_state must have shape (B, H, D, D)")
    if {t.dtype for t in (q, k, v, alpha, beta, init_state)} != {torch.float32}:
        raise TypeError("All inputs to gated_deltanet_scan must be float32")
    return b, h, l, d


def _pytorch_fallback_scan(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    alpha: "torch.Tensor",
    beta: "torch.Tensor",
    init_state: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    seq_len = q.shape[2]
    state = init_state.clone()
    outputs = []
    for t in range(seq_len):
        k_t = k[:, :, t, :].unsqueeze(-1)
        pred_v = torch.matmul(state, k_t).squeeze(-1)
        u_t = beta[:, :, t].unsqueeze(-1) * (v[:, :, t, :] - pred_v)
        state = alpha[:, :, t, None, None] * state + torch.matmul(
            u_t.unsqueeze(-1), k_t.transpose(-1, -2)
        )
        q_t = q[:, :, t, :].unsqueeze(-1)
        outputs.append(torch.matmul(state, q_t).squeeze(-1))
    return torch.stack(outputs, dim=2), state


def _launch_npu_aclnn(
    fn: Any,
    tensors: tuple["torch.Tensor", ...],
    dims: tuple[int, int, int, int],
) -> tuple["torch.Tensor", "torch.Tensor"]:
    q, k, v, alpha, beta, init_state = [t.contiguous() for t in tensors]
    out = torch.empty_like(q)
    final_state = torch.empty_like(init_state)
    stream = torch.npu.current_stream().npu_stream
    ret = fn(
        ctypes.c_void_p(q.data_ptr()),
        ctypes.c_void_p(k.data_ptr()),
        ctypes.c_void_p(v.data_ptr()),
        ctypes.c_void_p(alpha.data_ptr()),
        ctypes.c_void_p(beta.data_ptr()),
        ctypes.c_void_p(init_state.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(final_state.data_ptr()),
        ctypes.c_int64(dims[0]),
        ctypes.c_int64(dims[1]),
        ctypes.c_int64(dims[2]),
        ctypes.c_int64(dims[3]),
        ctypes.c_void_p(stream),
    )
    if ret != 0:
        raise RuntimeError(f"aclnnGatedDeltanetChunkScan failed with code {ret}")
    return out, final_state


if torch is not None:

    @torch.library.custom_op("matchem::gated_deltanet_scan", mutates_args=())
    def gated_deltanet_scan(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        init_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dims = _validate_tensor_meta(q, k, v, alpha, beta, init_state)
        if q.device.type == "npu":
            fn = _load_aclnn_fn(_resolve_build_dir())
            if fn is not None:
                return _launch_npu_aclnn(fn, (q, k, v, alpha, beta, init_state), dims)
        return _pytorch_fallback_scan(q, k, v, alpha, beta, init_state)

    @gated_deltanet_scan.register_fake
    def _gated_deltanet_scan_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        init_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_tensor_meta(q, k, v, alpha, beta, init_state)
        return q.new_empty(q.shape), init_state.new_empty(init_state.shape)


def register_torchair_ge_converter() -> bool:
    """Register TorchAir FX-to-GE converter for GatedDeltanetChunkScanFused when available."""
    if torch is None:
        return False
    try:
        import torchair  # type: ignore[import-not-found]
        from torchair import register_fx_node_ge_converter  # type: ignore[import-not-found]
    except ImportError:
        return False

    @register_fx_node_ge_converter(torch.ops.matchem.gated_deltanet_scan.default)
    def _conv_gated_deltanet_scan(
        q: Any, k: Any, v: Any, alpha: Any, beta: Any, init_state: Any,
        meta_outputs: Any = None,
    ):
        del meta_outputs
        return torchair.ge.custom_op(
            "GatedDeltanetChunkScanFused",
            inputs={
                "q": q, "k": k, "v": v,
                "alpha": alpha, "beta": beta, "initState": init_state,
            },
            outputs=["out", "finalState"],
        )

    return True

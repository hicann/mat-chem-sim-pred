# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyTorch custom-op binding for the fused MACE conv_tp (forward and backward).

``x`` and ``grad_x`` are ``[num_edges, dim_in1]``, ``yt`` and ``grad_yt`` ``[num_edges, yt_len]``,
``w`` and ``grad_w`` ``[num_edges, n_paths, 128]``, ``out`` and ``grad_out`` ``[num_edges, dim_out]``;
``plan`` (128 words) and ``idx`` (n_idx words) are the int32 device tables of reference.py. The
values in ``plan`` and ``idx`` are non-negative and are read as unsigned words by the kernels.
The sizes the Host API needs are taken from the tensor shapes; only ``dim_out`` is passed, because
it is not visible in the forward inputs.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))

from matchem_aclnn import load_tensor_operator  # noqa: E402

_RUNTIME = None


class _Runtime:
    def __init__(self, build_dir):
        self.forward = load_tensor_operator(
            build_dir,
            "libmace_conv_tp_fused_host.so",
            "aclnnMaceConvTpFusedForward",
            workspace_dimensions=6,
            tensors=6,
            dimensions=6,
        )
        self.backward = load_tensor_operator(
            build_dir,
            "libmace_conv_tp_fused_host.so",
            "aclnnMaceConvTpFusedBackward",
            workspace_dimensions=6,
            tensors=9,
            dimensions=6,
        )


def configure(build_dir):
    """Load the host library from the operator's build directory."""
    global _RUNTIME
    _RUNTIME = _Runtime(build_dir)


def _check(*tensors):
    if _RUNTIME is None:
        raise RuntimeError("configure(build_dir) must be called before the custom op")
    for tensor in tensors:
        if tensor.device.type != "npu" or not tensor.is_contiguous():
            raise ValueError("all tensors must be contiguous NPU tensors")
    for tensor in tensors[:2]:
        if tensor.dtype != torch.float32 or tensor.ndim != 2:
            raise TypeError("x and yt must be 2-D float32 tensors")
    if (
        tensors[2].dtype != torch.float32
        or tensors[2].ndim != 3
        or tensors[2].shape[2] != 128
    ):
        raise ValueError(
            "w must be a float32 tensor of shape [num_edges, n_paths, 128]"
        )
    for tensor in tensors[3:]:
        if tensor.dtype != torch.int32 or tensor.ndim != 1:
            raise TypeError("plan and idx must be 1-D int32 tensors")
    if tensors[3].numel() < 128:
        raise ValueError("plan must hold at least 128 words")
    if tensors[4].numel() % 8 != 0 or tensors[4].numel() < 8:
        raise ValueError("idx length must be a positive multiple of 8")


class Sizes(NamedTuple):
    """Element counts the Host API takes: num_edges, dim_in1, dim_out, n_paths, yt_len, n_idx."""

    num_edges: int
    dim_in1: int
    dim_out: int
    n_paths: int
    yt_len: int
    n_idx: int


def _geometry(x, yt, w, idx, dim_out):
    """The sizes of the Host API, derived from the tensor shapes."""
    num_edges = x.shape[0]
    if num_edges <= 0 or dim_out <= 0:
        raise ValueError("the edge count and dim_out must be positive")
    if yt.shape[0] != num_edges or w.shape[0] != num_edges:
        raise ValueError("x, yt and w must share the same edge count")
    return Sizes(num_edges, x.shape[1], dim_out, w.shape[1], yt.shape[1], idx.numel())


def _launch(runtime, tensors, outputs, sizes, label):
    """Query the workspace, call the Host API on the current stream and record the lifetimes."""
    workspace_size = int(runtime.query(*sizes))
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=tensors[0].device)
    stream = torch.npu.current_stream()
    result = runtime.operation(
        *(tensor.data_ptr() for tensor in tensors),
        *(tensor.data_ptr() for tensor in outputs),
        *sizes,
        workspace.data_ptr(),
        workspace_size,
        stream.npu_stream,
    )
    if result != 0:
        raise RuntimeError(f"ACLNN MaceConvTpFused {label} returned {result}")
    for tensor in (*tensors, *outputs, workspace):
        tensor.record_stream(stream)


@torch.library.custom_op(
    "cann_prediction::mace_conv_tp_fused_forward",
    mutates_args=(),
    device_types="npu",
)
def mace_conv_tp_fused_forward(
    x: torch.Tensor,
    yt: torch.Tensor,
    w: torch.Tensor,
    plan: torch.Tensor,
    idx: torch.Tensor,
    dim_out: int,
) -> torch.Tensor:
    tensors = (x, yt, w, plan, idx)
    _check(*tensors)
    sizes = _geometry(x, yt, w, idx, dim_out)
    out = torch.empty((x.shape[0], dim_out), dtype=torch.float32, device=x.device)
    _launch(_RUNTIME.forward, tensors, (out,), sizes, "forward")
    return out


@mace_conv_tp_fused_forward.register_fake
def _forward_fake(x, yt, w, plan, idx, dim_out):
    del yt, w, plan, idx
    return torch.empty((x.shape[0], dim_out), dtype=torch.float32, device=x.device)


@torch.library.custom_op(
    "cann_prediction::mace_conv_tp_fused_backward",
    mutates_args=(),
    device_types="npu",
)
def mace_conv_tp_fused_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    yt: torch.Tensor,
    w: torch.Tensor,
    plan: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if grad_out.dtype != torch.float32 or grad_out.ndim != 2:
        raise ValueError("grad_out must be a 2-D float32 tensor")
    _check(x, yt, w, plan, idx)
    sizes = _geometry(x, yt, w, idx, grad_out.shape[1])
    if grad_out.shape[0] != sizes[0]:
        raise ValueError("grad_out must have one row per edge")
    shape = (x.shape[0], x.shape[1])
    grad_x = torch.empty(shape, dtype=torch.float32, device=x.device)
    grad_w = torch.empty(w.shape, dtype=torch.float32, device=x.device)
    grad_yt = torch.empty(yt.shape, dtype=torch.float32, device=x.device)
    tensors = (grad_out, x, yt, w, plan, idx)
    _launch(_RUNTIME.backward, tensors, (grad_x, grad_w, grad_yt), sizes, "backward")
    return grad_x, grad_w, grad_yt


@mace_conv_tp_fused_backward.register_fake
def _backward_fake(grad_out, x, yt, w, plan, idx):
    del grad_out, plan, idx
    return (
        torch.empty(x.shape, dtype=torch.float32, device=x.device),
        torch.empty(w.shape, dtype=torch.float32, device=x.device),
        torch.empty(yt.shape, dtype=torch.float32, device=x.device),
    )

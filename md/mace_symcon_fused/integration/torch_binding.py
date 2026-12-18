# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyTorch custom-op binding for the fused symmetric contraction (forward and backward).

``xt`` and ``grad_xt`` are ``[16, rows, 128]`` float32 (component-major node features, rows sorted
by element), ``eoff`` is the int32 row range of every element, ``a`` is the float32 coefficient
tensor ``[n_elem, d_out, 968, 8, 128]`` of reference.py, and ``out`` / ``grad_out`` are
``[rows, d_out, 128]``. The sizes the Host API needs are taken from the tensor shapes.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))

from matchem_aclnn import load_tensor_operator  # noqa: E402

_RUNTIME = None


class Sizes(NamedTuple):
    """Element counts the Host API takes: num_rows, n_elem, d_out."""

    num_rows: int
    n_elem: int
    d_out: int


class _Runtime:
    def __init__(self, build_dir):
        self.forward = load_tensor_operator(
            build_dir,
            "libmace_symcon_fused_host.so",
            "aclnnMaceSymconFusedForward",
            workspace_dimensions=3,
            tensors=4,
            dimensions=3,
        )
        self.backward = load_tensor_operator(
            build_dir,
            "libmace_symcon_fused_host.so",
            "aclnnMaceSymconFusedBackward",
            workspace_dimensions=3,
            tensors=5,
            dimensions=3,
        )


def configure(build_dir):
    """Load the host library from the operator's build directory."""
    global _RUNTIME
    _RUNTIME = _Runtime(build_dir)


def _check(xt, eoff, a):
    if _RUNTIME is None:
        raise RuntimeError("configure(build_dir) must be called before the custom op")
    for tensor in (xt, eoff, a):
        if tensor.device.type != "npu" or not tensor.is_contiguous():
            raise ValueError("all tensors must be contiguous NPU tensors")
    if xt.dtype != torch.float32 or xt.ndim != 3:
        raise ValueError("xt must be a float32 tensor of shape [16, rows, 128]")
    if xt.shape[0] != 16 or xt.shape[2] != 128:
        raise ValueError("xt must be a float32 tensor of shape [16, rows, 128]")
    if a.dtype != torch.float32 or a.ndim != 5 or a.shape[2:] != (968, 8, 128):
        raise ValueError(
            "a must be a float32 tensor of shape [n_elem, d_out, 968, 8, 128]"
        )
    if eoff.dtype != torch.int32 or eoff.ndim != 1 or eoff.numel() != a.shape[0] + 1:
        raise ValueError(
            "eoff must be an int32 tensor with one entry per element plus one"
        )
    if a.shape[0] <= 0 or a.shape[0] > 63 or a.shape[1] not in (1, 3):
        raise ValueError(
            "the coefficient tensor must hold 1 to 63 elements with d_out 1 or 3"
        )


def _sizes(xt, a):
    return Sizes(xt.shape[1], a.shape[0], a.shape[1])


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
        raise RuntimeError(f"ACLNN MaceSymconFused {label} returned {result}")
    for tensor in (*tensors, *outputs, workspace):
        tensor.record_stream(stream)


@torch.library.custom_op(
    "cann_prediction::mace_symcon_fused_forward",
    mutates_args=(),
    device_types="npu",
)
def mace_symcon_fused_forward(
    xt: torch.Tensor,
    eoff: torch.Tensor,
    a: torch.Tensor,
) -> torch.Tensor:
    _check(xt, eoff, a)
    sizes = _sizes(xt, a)
    out = torch.empty(
        (sizes.num_rows, sizes.d_out, 128), dtype=torch.float32, device=xt.device
    )
    _launch(_RUNTIME.forward, (xt, eoff, a), (out,), sizes, "forward")
    return out


@mace_symcon_fused_forward.register_fake
def _forward_fake(xt, eoff, a):
    del eoff
    return torch.empty(
        (xt.shape[1], a.shape[1], 128), dtype=torch.float32, device=xt.device
    )


@torch.library.custom_op(
    "cann_prediction::mace_symcon_fused_backward",
    mutates_args=(),
    device_types="npu",
)
def mace_symcon_fused_backward(
    xt: torch.Tensor,
    grad_out: torch.Tensor,
    eoff: torch.Tensor,
    a: torch.Tensor,
) -> torch.Tensor:
    _check(xt, eoff, a)
    sizes = _sizes(xt, a)
    # the kernel reads grad_out as one dense block, like the tensors of _check
    if grad_out.device.type != "npu" or not grad_out.is_contiguous():
        raise ValueError("grad_out must be a contiguous NPU tensor")
    if grad_out.dtype != torch.float32 or grad_out.shape != (
        sizes.num_rows,
        sizes.d_out,
        128,
    ):
        raise ValueError(
            "grad_out must be a float32 tensor of shape [rows, d_out, 128]"
        )
    grad_xt = torch.empty(xt.shape, dtype=torch.float32, device=xt.device)
    _launch(_RUNTIME.backward, (xt, grad_out, eoff, a), (grad_xt,), sizes, "backward")
    return grad_xt


@mace_symcon_fused_backward.register_fake
def _backward_fake(xt, grad_out, eoff, a):
    del grad_out, eoff, a
    return torch.empty(xt.shape, dtype=torch.float32, device=xt.device)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyTorch custom-op binding for the direct ACLNN SuperGAT kernel."""

from __future__ import annotations

__all__ = ["configure", "csr_supergat_dot_attention_aggregate_fused"]

import ctypes
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))

from matchem_aclnn import TensorOperatorBinding
from matchem_csr import FLOAT_DTYPE_IDS, gather_rows, padded_csr

_BINDING = TensorOperatorBinding(
    "libcsr_supergat_dot_attention_aggregate_fused_host.so", "aclnnCsrSuperGatDotAttentionAggregateFused",
    workspace_dimensions=5, tensors=4, dimensions=6,
    scalar_types=(ctypes.c_float,), missing_host_message="SuperGAT host library was not found",
)
configure = _BINDING.configure


def _check(row_ptr, source_index, projected):
    if _BINDING.runtime is None:
        raise RuntimeError("configure(build_dir) must be called before the custom op")
    if projected.dtype not in FLOAT_DTYPE_IDS:
        raise TypeError(f"unsupported dtype: {projected.dtype}")
    if row_ptr.dtype != torch.int32 or source_index.dtype != torch.int32:
        raise TypeError("CSR indices must be int32")
    tensors = (row_ptr, source_index, projected)
    if any(
        tensor.device.type != "npu" or not tensor.is_contiguous() for tensor in tensors
    ):
        raise ValueError("all tensors must be contiguous NPU tensors")


def _reference(row_ptr, source_index, projected, max_segment_size, negative_slope):
    source, _, valid = padded_csr(row_ptr, source_index, max_segment_size)
    _, _, channels = projected.shape
    messages = gather_rows(projected, source)
    score = (projected.unsqueeze(1) * messages).sum(-1) / channels**0.5
    score = torch.nn.functional.leaky_relu(score, negative_slope)
    alpha = torch.softmax(
        score.masked_fill(~valid.unsqueeze(-1), torch.finfo(score.dtype).min), dim=1
    )
    alpha = torch.where(valid.unsqueeze(-1), alpha, torch.zeros_like(alpha))
    return (messages * alpha.unsqueeze(-1)).sum(1)


@torch.library.custom_op(
    "cann_prediction::csr_supergat_dot_attention_aggregate_fused",
    mutates_args=(),
    device_types="npu",
)
def csr_supergat_dot_attention_aggregate_fused(
    row_ptr: torch.Tensor,
    source_index: torch.Tensor,
    projected: torch.Tensor,
    max_segment_size: int,
    negative_slope: float = 0.2,
) -> torch.Tensor:
    tensors = (row_ptr, source_index, projected)
    _check(*tensors)
    nodes, heads, channels = projected.shape
    edges = source_index.numel()
    query = (nodes, edges, heads, channels, max_segment_size)
    workspace_size = int(_BINDING.runtime.query(*query))
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=projected.device)
    output = torch.empty_like(projected)
    stream = torch.npu.current_stream()
    result = _BINDING.runtime.operation(
        row_ptr.data_ptr(),
        source_index.data_ptr(),
        projected.data_ptr(),
        output.data_ptr(),
        *query,
        FLOAT_DTYPE_IDS[projected.dtype],
        ctypes.c_float(negative_slope),
        workspace.data_ptr(),
        workspace_size,
        stream.npu_stream,
    )
    if result != 0:
        raise RuntimeError(f"ACLNN SuperGAT operation returned {result}")
    for tensor in (*tensors, workspace, output):
        tensor.record_stream(stream)
    return output


@csr_supergat_dot_attention_aggregate_fused.register_fake
def _fake(row_ptr, source_index, projected, max_segment_size, negative_slope=0.2):
    del row_ptr, source_index, max_segment_size, negative_slope
    return torch.empty_like(projected)


def _setup_context(ctx, inputs, output):
    del output
    row_ptr, source_index, projected, max_segment_size, negative_slope = inputs
    ctx.save_for_backward(row_ptr, source_index, projected)
    ctx.max_segment_size = max_segment_size
    ctx.negative_slope = negative_slope


def _backward(ctx, grad_output):
    row_ptr, source_index, projected = ctx.saved_tensors
    with torch.enable_grad():
        differentiable = projected.detach().requires_grad_(True)
        reference = _reference(
            row_ptr,
            source_index,
            differentiable,
            ctx.max_segment_size,
            ctx.negative_slope,
        )
        (grad_projected,) = torch.autograd.grad(reference, differentiable, grad_output)
    return None, None, grad_projected, None, None


torch.library.register_autograd(
    "cann_prediction::csr_supergat_dot_attention_aggregate_fused",
    _backward,
    setup_context=_setup_context,
)

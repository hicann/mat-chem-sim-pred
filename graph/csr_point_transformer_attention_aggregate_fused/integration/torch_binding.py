# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyTorch custom-op binding for the direct ACLNN PointTransformer kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))

from matchem_aclnn import TensorOperatorBinding
from matchem_csr import FLOAT_DTYPE_IDS, gather_rows, padded_csr

_BINDING = TensorOperatorBinding(
    "libcsr_point_transformer_attention_aggregate_fused_host.so", "aclnnCsrPointTransformerAttentionAggregateFused",
    workspace_dimensions=4, tensors=7, dimensions=5,
)
configure = _BINDING.configure


def _check(tensors):
    if _BINDING.runtime is None:
        raise RuntimeError("configure(build_dir) must be called before the custom op")
    row_ptr, source_index, *features = tensors
    if row_ptr.dtype != torch.int32 or source_index.dtype != torch.int32:
        raise TypeError("CSR indices must be int32")
    if features[0].dtype not in FLOAT_DTYPE_IDS or any(
        value.dtype != features[0].dtype for value in features
    ):
        raise TypeError("feature tensors must share a supported floating dtype")
    if any(
        value.device.type != "npu" or not value.is_contiguous() for value in tensors
    ):
        raise ValueError("all tensors must be contiguous NPU tensors")


def _reference(*inputs):
    (
        row_ptr,
        source_index,
        alpha_source,
        alpha_target,
        value,
        delta,
        max_segment_size,
    ) = inputs
    source, positions, valid = padded_csr(row_ptr, source_index, max_segment_size)
    delta = gather_rows(delta, positions)
    alpha = torch.softmax(
        (
            alpha_target.unsqueeze(1) - gather_rows(alpha_source, source) + delta
        ).masked_fill(~valid.unsqueeze(-1), torch.finfo(value.dtype).min),
        dim=1,
    )
    alpha = torch.where(valid.unsqueeze(-1), alpha, torch.zeros_like(alpha))
    return (alpha * (gather_rows(value, source) + delta)).sum(1)


@torch.library.custom_op(
    "cann_prediction::csr_point_transformer_attention_aggregate_fused",
    mutates_args=(),
    device_types="npu",
    schema=(
        "(Tensor row_ptr, Tensor source_index, Tensor alpha_source, "
        "Tensor alpha_target, Tensor value, Tensor delta, "
        "int max_segment_size) -> Tensor"
    ),
)
def csr_point_transformer_attention_aggregate_fused(*inputs) -> torch.Tensor:
    (
        row_ptr,
        source_index,
        alpha_source,
        alpha_target,
        value,
        delta,
        max_segment_size,
    ) = inputs
    tensors = (row_ptr, source_index, alpha_source, alpha_target, value, delta)
    _check(tensors)
    nodes, channels = value.shape
    query = (nodes, source_index.numel(), channels, max_segment_size)
    workspace_size = int(_BINDING.runtime.query(*query))
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=value.device)
    output = torch.empty_like(value)
    stream = torch.npu.current_stream()
    result = _BINDING.runtime.operation(
        *(item.data_ptr() for item in tensors),
        output.data_ptr(),
        *query,
        FLOAT_DTYPE_IDS[value.dtype],
        workspace.data_ptr(),
        workspace_size,
        stream.npu_stream,
    )
    if result != 0:
        raise RuntimeError(f"ACLNN PointTransformer operation returned {result}")
    for tensor in (*tensors, workspace, output):
        tensor.record_stream(stream)
    return output


@csr_point_transformer_attention_aggregate_fused.register_fake
def _fake(*inputs):
    (
        row_ptr,
        source_index,
        alpha_source,
        alpha_target,
        value,
        delta,
        max_segment_size,
    ) = inputs
    del row_ptr, source_index, alpha_source, alpha_target, delta, max_segment_size
    return torch.empty_like(value)


def _setup_context(ctx, inputs, output):
    del output
    (
        row_ptr,
        source_index,
        alpha_source,
        alpha_target,
        value,
        delta,
        max_segment_size,
    ) = inputs
    ctx.save_for_backward(
        row_ptr, source_index, alpha_source, alpha_target, value, delta
    )
    ctx.max_segment_size = max_segment_size


def _backward(ctx, grad_output):
    row_ptr, source_index, alpha_source, alpha_target, value, delta = ctx.saved_tensors
    with torch.enable_grad():
        tensors = tuple(
            tensor.detach().requires_grad_(True)
            for tensor in (alpha_source, alpha_target, value, delta)
        )
        reference = _reference(row_ptr, source_index, *tensors, ctx.max_segment_size)
        grads = torch.autograd.grad(reference, tensors, grad_output)
    return None, None, *grads, None


torch.library.register_autograd(
    "cann_prediction::csr_point_transformer_attention_aggregate_fused",
    _backward,
    setup_context=_setup_context,
)

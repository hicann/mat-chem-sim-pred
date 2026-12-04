# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Guarded integration policy; the concrete ACLNN binding is injected."""


def supports(
    row_ptr,
    source_index,
    projected,
    max_segment_size,
    **options,
):
    csr_validated = options.get("csr_validated", False)
    tensors = (row_ptr, source_index, projected)
    return (
        csr_validated
        and all(
            tensor.device.type == "npu" and tensor.is_contiguous() for tensor in tensors
        )
        and str(row_ptr.dtype) == "torch.int32"
        and str(source_index.dtype) == "torch.int32"
        and str(projected.dtype) in {"torch.float32", "torch.float16", "torch.bfloat16"}
        and projected.ndim == 3
        and row_ptr.numel() == projected.shape[0] + 1
        and source_index.ndim == 1
        and 0 < projected.shape[1] <= 8
        and 0 < projected.shape[2] <= 64
        and 0 < max_segment_size <= 512
    )


def dispatch(
    custom_call,
    fallback,
    *args,
    max_segment_size,
    training=False,
    csr_validated=False,
):
    if supports(
        *args,
        max_segment_size=max_segment_size,
        training=training,
        csr_validated=csr_validated,
    ):
        return custom_call()
    return fallback()

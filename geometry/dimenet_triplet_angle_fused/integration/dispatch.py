# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shape and dtype guard for the DimeNet angle fast path."""


def supports(position, idx_i, idx_j, idx_k):
    tensors = (position, idx_i, idx_j, idx_k)
    return (
        all(
            t.device.type == "npu" and t.is_contiguous() and t.storage_offset() == 0
            for t in tensors
        )
        and position.dtype == "torch.float32"
        and all(t.dtype == "torch.int32" for t in tensors[1:])
        and position.ndim == 2
        and position.shape[1] == 3
        and idx_i.ndim == 1
        and idx_j.shape == idx_i.shape
        and idx_k.shape == idx_i.shape
        and idx_i.numel() > 0
    )


def dispatch(custom_call, fallback, *inputs):
    if supports(*inputs):
        return custom_call()
    return fallback()

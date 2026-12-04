# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tensor helpers for ACLNN CSR attention autograd references."""

import torch

FLOAT_DTYPE_IDS = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def padded_csr(row_ptr, index, max_segment_size):
    """Return gathered indices, their edge positions, and a mask for padded CSR rows."""
    offsets = torch.arange(max_segment_size, device=index.device)
    counts = row_ptr[1:].long() - row_ptr[:-1].long()
    positions = row_ptr[:-1].long().unsqueeze(1) + offsets
    valid = offsets.unsqueeze(0) < counts.unsqueeze(1)
    safe_positions = positions.clamp(max=index.numel() - 1)
    return index[safe_positions].long(), safe_positions, valid


def gather_rows(values, index):
    """Gather the first dimension and retain the shape of the supplied indices."""
    return values.index_select(0, index.reshape(-1)).reshape(
        *index.shape, *values.shape[1:]
    )

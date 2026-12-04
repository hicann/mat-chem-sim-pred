# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exact CPU geometry from the DimeNet triplet angle definition."""

import torch


def dimenet_triplet_angle_reference(position, idx_i, idx_j, idx_k):
    """Return the angle between the two directed triplet edges."""
    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("position must have shape [nodes, 3]")
    indices = (idx_i, idx_j, idx_k)
    if any(idx.ndim != 1 or idx.shape != idx_i.shape for idx in indices):
        raise ValueError("triplet index shapes must match")
    if any(idx.dtype not in (torch.int32, torch.int64) for idx in indices):
        raise TypeError("triplet indices must be int32 or int64")
    if any(torch.any((idx < 0) | (idx >= position.shape[0])) for idx in indices):
        raise ValueError("triplet index out of range")
    u = position[idx_i] - position[idx_j]
    v = position[idx_j] - position[idx_k]
    cross_norm = torch.linalg.vector_norm(torch.cross(u, v, dim=-1), dim=-1)
    return torch.atan2(cross_norm, (u * v).sum(dim=-1))

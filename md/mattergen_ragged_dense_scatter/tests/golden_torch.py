# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch golden for the public ragged_dense_scatter contract."""

from __future__ import annotations

import torch

SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _validate(src, id_edge, id_slot, num_edges: int, kmax: int) -> None:
    if src.ndim != 2:
        raise ValueError("src must be [T, C]")
    if id_edge.ndim != 1 or id_slot.ndim != 1:
        raise ValueError("id_edge and id_slot must be 1-D")
    if id_edge.dtype != torch.int64 or id_slot.dtype != torch.int64:
        raise TypeError("id_edge and id_slot must be int64")
    if id_edge.numel() != src.shape[0] or id_slot.numel() != src.shape[0]:
        raise ValueError("index lengths must equal T")
    if src.dtype not in SUPPORTED_DTYPES:
        raise TypeError("src must be float32, float16 or bfloat16")
    if not isinstance(num_edges, int) or not isinstance(kmax, int):
        raise TypeError("num_edges and kmax must be Python integers")
    if num_edges < 0 or kmax < 0:
        raise ValueError("num_edges and kmax must be non-negative")
    if src.shape[0] > 0 and (num_edges == 0 or kmax == 0):
        raise ValueError("nonempty src requires a nonempty destination domain")


def ragged_dense_scatter_golden(src, id_edge, id_slot, num_edges: int, kmax: int):
    """Return zeros(E, K, C) with src rows assigned to unique (edge, slot)."""
    _validate(src, id_edge, id_slot, num_edges, kmax)
    out = src.new_zeros((num_edges, kmax, src.shape[1]))
    if src.shape[0] > 0 and out.numel() > 0:
        out[id_edge, id_slot] = src
    return out


def bit_equal(actual, expected) -> bool:
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.equal(actual.cpu(), expected.cpu())
    )

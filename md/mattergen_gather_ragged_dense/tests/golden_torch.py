# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent PyTorch CPU golden for gather_ragged_dense."""

from __future__ import annotations

import torch


def _validate(src, id_src, id_edge, id_slot, num_edges: int, kmax: int) -> None:
    if src.ndim != 2 or src.dtype != torch.float32:
        raise ValueError("src must be float32 [E, C]")
    if any(t.ndim != 1 or t.dtype != torch.int64 for t in (id_src, id_edge, id_slot)):
        raise ValueError("all indices must be int64 vectors")
    if num_edges < 0 or kmax < 0 or src.shape[0] != num_edges:
        raise ValueError("num_edges/kmax and src rows are inconsistent")
    if id_edge.numel() != id_src.numel() or id_slot.numel() != id_src.numel():
        raise ValueError("index lengths must match")
    columns = src.shape[1]
    if columns <= 0 or columns % 8 != 0 or columns * 4 > 16384:
        raise ValueError(
            "C must be a positive multiple of eight and fit 16 KiB per row"
        )
    if id_src.numel() and (num_edges == 0 or kmax == 0):
        raise ValueError("non-empty indices require a non-empty destination")


def gather_ragged_dense_golden(
    src, id_src, id_edge, id_slot, num_edges: int, kmax: int
):
    """Serial-equivalent CPU semantics with explicit index/unique-target checks."""
    _validate(src, id_src, id_edge, id_slot, int(num_edges), int(kmax))
    src_cpu = src.detach().cpu().contiguous()
    source = id_src.detach().cpu().contiguous()
    edge = id_edge.detach().cpu().contiguous()
    slot = id_slot.detach().cpu().contiguous()
    columns = src_cpu.shape[1]
    out = torch.zeros((int(num_edges), int(kmax), columns), dtype=torch.float32)
    if source.numel() == 0:
        return out
    if bool(((source < 0) | (source >= num_edges)).any()):
        raise ValueError("id_src is out of range")
    if bool(((edge < 0) | (edge >= num_edges) | (slot < 0) | (slot >= kmax)).any()):
        raise ValueError("destination index is out of range")
    flat = edge * int(kmax) + slot
    if torch.unique(flat).numel() != flat.numel():
        raise ValueError("duplicate (edge, slot) is outside the uniqueness contract")
    out[edge, slot] = src_cpu.index_select(0, source)
    return out


def bit_equal(actual, expected) -> bool:
    """Compare FP32 payload bits, including signed zero and NaN payloads."""
    actual = actual.detach().cpu()
    expected = expected.detach().cpu()
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype == torch.float32
        and torch.equal(
            actual.contiguous().view(torch.int32),
            expected.contiguous().view(torch.int32),
        )
    )

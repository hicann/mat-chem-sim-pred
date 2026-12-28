# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
from golden_torch import bit_equal, ragged_dense_scatter_golden


def _loop_reference(src, id_edge, id_slot, num_edges, kmax):
    """Independent scalar-loop reference; deliberately does not use advanced indexing."""
    out = src.new_zeros((num_edges, kmax, src.shape[1]))
    for row in range(src.shape[0]):
        edge = int(id_edge[row])
        slot = int(id_slot[row])
        for col in range(src.shape[1]):
            out[edge, slot, col] = src[row, col]
    return out


def test_golden_matches_independent_scalar_loop():
    src = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float32)
    edge = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    slot = torch.tensor([0, 2, 2, 1], dtype=torch.int64)
    actual = ragged_dense_scatter_golden(src, edge, slot, 2, 3)
    expected = _loop_reference(src, edge, slot, 2, 3)
    assert bit_equal(actual, expected)
    assert torch.count_nonzero(actual) == 8


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_golden_is_bit_copy_for_all_dtypes(dtype):
    src = (torch.arange(24).reshape(6, 4) - 11).to(dtype)
    flat = torch.tensor([0, 5, 2, 7, 1, 6], dtype=torch.int64)
    edge, slot = flat // 4, flat % 4
    actual = ragged_dense_scatter_golden(src, edge, slot, 2, 4)
    expected = _loop_reference(src, edge, slot, 2, 4)
    assert bit_equal(actual, expected)


@pytest.mark.parametrize("num_edges,kmax,num_cols", [(0, 4, 3), (4, 0, 3), (4, 2, 0)])
def test_empty_output(num_edges, kmax, num_cols):
    src = torch.empty(0, num_cols)
    ids = torch.empty(0, dtype=torch.int64)
    out = ragged_dense_scatter_golden(src, ids, ids, num_edges, kmax)
    assert out.shape == (num_edges, kmax, num_cols)
    assert out.numel() == 0


def test_empty_t_and_full_density_boundaries():
    ids = torch.empty(0, dtype=torch.int64)
    empty = ragged_dense_scatter_golden(torch.empty(0, 3), ids, ids, 3, 2)
    assert torch.count_nonzero(empty) == 0
    src = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    flat = torch.arange(6, dtype=torch.int64)
    dense = ragged_dense_scatter_golden(src, flat // 3, flat % 3, 2, 3)
    assert bit_equal(dense.reshape(6, 2), src)
    k_one = ragged_dense_scatter_golden(
        src[:2], torch.tensor([0, 1]), torch.tensor([0, 0]), 2, 1
    )
    assert bit_equal(k_one[:, 0], src[:2])


def test_non_contiguous_golden_matches_scalar_loop():
    src = torch.arange(48, dtype=torch.float32).reshape(6, 8)[:, ::2]
    ids = torch.tensor([0, 5, 2, 7, 1, 6], dtype=torch.int64)
    edge_nc = torch.stack((ids // 4, ids // 4), dim=1).reshape(-1)[::2]
    slot_nc = torch.stack((ids % 4, ids % 4), dim=1).reshape(-1)[::2]
    assert (
        not src.is_contiguous()
        and not edge_nc.is_contiguous()
        and not slot_nc.is_contiguous()
    )
    actual = ragged_dense_scatter_golden(src, edge_nc, slot_nc, 2, 4)
    expected = _loop_reference(src, edge_nc, slot_nc, 2, 4)
    assert bit_equal(actual, expected)


@pytest.mark.parametrize(
    "src,edge,slot,num_edges,kmax,error",
    [
        (
            torch.zeros(2),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            1,
            2,
            ValueError,
        ),
        (
            torch.zeros(2, 1),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int64),
            1,
            2,
            TypeError,
        ),
        (
            torch.zeros(2, 1, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            1,
            2,
            TypeError,
        ),
        (
            torch.zeros(2, 1),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            1,
            2,
            ValueError,
        ),
        (
            torch.zeros(2, 1),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            -1,
            2,
            ValueError,
        ),
        (
            torch.zeros(1, 1),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            0,
            2,
            ValueError,
        ),
    ],
)
def test_invalid_metadata_is_rejected(src, edge, slot, num_edges, kmax, error):
    with pytest.raises(error):
        ragged_dense_scatter_golden(src, edge, slot, num_edges, kmax)


def test_invalid_index_value_is_rejected_by_golden():
    src = torch.ones(1, 1)
    edge = torch.tensor([1], dtype=torch.int64)
    slot = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(IndexError):
        ragged_dense_scatter_golden(src, edge, slot, 1, 1)

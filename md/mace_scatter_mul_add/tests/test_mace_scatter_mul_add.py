# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch

from golden_torch import (
    BLOCK_DIMS,
    BLOCK_OFFS,
    NUM_U,
    OUT_DIM,
    W_STRIDE,
    YBLOCK_OFFS,
    golden_scatter_mul_add,
)


def _csr_inputs():
    senders = torch.tensor([0, 1, 0], dtype=torch.int64)
    receivers = torch.tensor([1, 1, 0], dtype=torch.int64)
    edge_index = torch.stack((senders, receivers))
    offsets = torch.tensor([0, 1, 3], dtype=torch.int32)
    csr_e = torch.tensor([2, 0, 1], dtype=torch.int32)
    csr_snd = torch.tensor([0, 0, 1], dtype=torch.int32)
    return edge_index, offsets, csr_e, csr_snd


def _accumulate_block(
    out, dst, sender, edge, block, node_feats, edge_attrs, tp_weights
):
    dim = BLOCK_DIMS[block]
    for u in range(NUM_U):
        for m in range(dim):
            index = BLOCK_OFFS[block] + u * dim + m
            out[dst, index] += (
                node_feats[sender, u].double()
                * tp_weights[edge, 96 * block + u].double()
                * edge_attrs[edge, YBLOCK_OFFS[block] + m].double()
            )


def _accumulate_edge(out, dst, sender, edge, node_feats, edge_attrs, tp_weights):
    for block in range(len(BLOCK_DIMS)):
        _accumulate_block(
            out, dst, sender, edge, block, node_feats, edge_attrs, tp_weights
        )


def _reference_with_csr(node_feats, edge_attrs, tp_weights, offsets, csr_e, csr_snd):
    out = torch.zeros((node_feats.shape[0], OUT_DIM), dtype=torch.float64)
    for dst in range(node_feats.shape[0]):
        for slot in range(int(offsets[dst]), int(offsets[dst + 1])):
            _accumulate_edge(
                out,
                dst,
                int(csr_snd[slot]),
                int(csr_e[slot]),
                node_feats,
                edge_attrs,
                tp_weights,
            )
    return out.float()


def test_csr_matches_independent_reference_and_edge_index_golden():
    edge_index, offsets, csr_e, csr_snd = _csr_inputs()
    node_feats = torch.arange(2 * NUM_U, dtype=torch.float32).reshape(2, NUM_U) / 100.0
    edge_attrs = torch.arange(3 * 16, dtype=torch.float32).reshape(3, 16) / 50.0
    tp_weights = (
        torch.arange(3 * W_STRIDE, dtype=torch.float32).reshape(3, W_STRIDE) / 200.0
    )
    actual = _reference_with_csr(
        node_feats, edge_attrs, tp_weights, offsets, csr_e, csr_snd
    )
    expected = golden_scatter_mul_add(node_feats, edge_attrs, tp_weights, edge_index)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert int((actual != 0).sum()) > 0


def test_empty_edges_produce_zero_output():
    node_feats = torch.randn(3, NUM_U)
    edge_attrs = torch.empty(0, 16)
    tp_weights = torch.empty(0, W_STRIDE)
    edge_index = torch.empty(2, 0, dtype=torch.int64)
    actual = golden_scatter_mul_add(node_feats, edge_attrs, tp_weights, edge_index)
    assert actual.shape == (3, OUT_DIM)
    assert torch.count_nonzero(actual) == 0


def test_invalid_shape_is_rejected():
    node_feats = torch.randn(2, NUM_U)
    with pytest.raises(ValueError):
        golden_scatter_mul_add(
            node_feats,
            torch.empty(0, 16),
            torch.empty(1, W_STRIDE),
            torch.empty(2, 0, dtype=torch.int64),
        )

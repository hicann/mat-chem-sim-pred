# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for MeshEdgeMessagePassing."""

import numpy as np
import pytest


def mesh_edge_message_passing_ref(
    node: np.ndarray,
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    we: np.ndarray,
    be: np.ndarray,
    wn: np.ndarray,
    bn: np.ndarray,
    act: int = 0,
    residual: bool = True,
):
    src, dst = edge_index[0], edge_index[1]
    ein = np.concatenate([node[src], node[dst], edge_attr], axis=1)
    e = ein @ we + be
    e = np.maximum(e, 0.0) if act == 0 else np.tanh(e)
    agg = np.zeros((node.shape[0], e.shape[1]), dtype=np.float32)
    np.add.at(agg, dst, e)
    hin = np.concatenate([node, agg], axis=1)
    inc = hin @ wn + bn
    inc = np.maximum(inc, 0.0) if act == 0 else np.tanh(inc)
    out = node + inc if residual else inc
    return out.astype(np.float32), e.astype(np.float32)


def test_hand_verified_single_edge_and_duplicate_edges():
    node = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    ei = np.array([[0], [1]], dtype=np.int32)
    ea = np.array([[0.5]], dtype=np.float32)
    we = np.ones((5, 1), dtype=np.float32)
    be = np.zeros(1, dtype=np.float32)
    wn = np.ones((3, 2), dtype=np.float32)
    bn = np.zeros(2, dtype=np.float32)
    no, eo = mesh_edge_message_passing_ref(node, ei, ea, we, be, wn, bn)
    assert np.allclose(eo, [[3.5]], atol=1e-6)
    assert np.allclose(no, [[2.0, 1.0], [5.5, 7.5]], atol=1e-6)

    # Duplicate edges accumulate without deduplication
    ei2 = np.array([[0, 0], [1, 1]], dtype=np.int32)
    ea2 = np.array([[0.5], [1.5]], dtype=np.float32)
    no2, eo2 = mesh_edge_message_passing_ref(node, ei2, ea2, we, be, wn, bn)
    assert np.allclose(eo2, [[3.5], [4.5]], atol=1e-6)
    assert np.allclose(no2[1], [10.0, 12.0], atol=1e-6)


@pytest.mark.parametrize(
    "act,residual,dn,de", [(0, True, 36, 20), (1, True, 32, 32), (0, False, 16, 16)]
)
def test_isolated_self_loop_and_modes(act: int, residual: bool, dn: int, de: int):
    rng = np.random.default_rng(act * 100 + dn)
    n_nodes, n_edges = 32, 128
    node = rng.uniform(-1.0, 1.0, (n_nodes, dn)).astype(np.float32)
    ea = rng.uniform(-1.0, 1.0, (n_edges, de)).astype(np.float32)
    src = rng.integers(0, n_nodes - 3, n_edges, dtype=np.int32)
    dst = rng.integers(0, n_nodes - 3, n_edges, dtype=np.int32)
    dst[:4] = src[:4]  # include self-loops; last 3 nodes isolated
    we = rng.uniform(-0.1, 0.1, (2 * dn + de, de)).astype(np.float32)
    be = rng.uniform(-0.1, 0.1, (de,)).astype(np.float32)
    wn = rng.uniform(-0.1, 0.1, (dn + de, dn)).astype(np.float32)
    bn = rng.uniform(-0.1, 0.1, (dn,)).astype(np.float32)
    no, eo = mesh_edge_message_passing_ref(
        node, np.stack([src, dst]), ea, we, be, wn, bn, act=act, residual=residual
    )
    assert no.shape == (n_nodes, dn) and eo.shape == (n_edges, de)
    assert np.all(np.isfinite(no)) and np.all(np.isfinite(eo))

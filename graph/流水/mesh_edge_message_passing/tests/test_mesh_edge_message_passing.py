# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for MeshEdgeMessagePassing."""

import numpy as np
import pytest


def mesh_edge_message_passing_ref(node, edge_index, edge_attr, we, be, wn, bn, act=0, residual=True):
    if act not in (0, 1):
        raise ValueError(f"act must be 0 (ReLU) or 1 (Tanh), got {act}")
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


def test_deterministic_tiny():
    node = np.array([[1.0], [2.0]], dtype=np.float32)
    ei = np.array([[0], [1]], dtype=np.int32)
    ea = np.array([[0.5]], dtype=np.float32)
    we = np.ones((3, 1), dtype=np.float32)
    be = np.zeros((1,), dtype=np.float32)
    wn = np.ones((2, 1), dtype=np.float32)
    bn = np.zeros((1,), dtype=np.float32)
    no, eo = mesh_edge_message_passing_ref(node, ei, ea, we, be, wn, bn, act=0, residual=True)
    np.testing.assert_allclose(eo, [[3.5]], atol=1e-6)
    np.testing.assert_allclose(no, [[2.0], [7.5]], atol=1e-6)


@pytest.mark.parametrize(("n", "e", "dn", "de", "act", "res"), [
    (8, 16, 16, 16, 0, True),
    (16, 48, 32, 32, 1, False),
    (13, 19, 12, 8, 1, True),
])
def test_random_graphs(n, e, dn, de, act, res):
    rng = np.random.default_rng(n * 31 + e * 7 + dn)
    node = rng.standard_normal((n, dn)).astype(np.float32) * 0.2
    ei = rng.integers(0, n, size=(2, e), dtype=np.int32)
    ea = rng.standard_normal((e, de)).astype(np.float32) * 0.2
    we = rng.standard_normal((2 * dn + de, de)).astype(np.float32) * 0.1
    be = rng.standard_normal((de,)).astype(np.float32) * 0.05
    wn = rng.standard_normal((dn + de, dn)).astype(np.float32) * 0.1
    bn = rng.standard_normal((dn,)).astype(np.float32) * 0.05
    no, eo = mesh_edge_message_passing_ref(node, ei, ea, we, be, wn, bn, act=act, residual=res)
    assert no.shape == (n, dn) and eo.shape == (e, de)
    assert np.isfinite(no).all() and np.isfinite(eo).all()


def test_invalid_act():
    with pytest.raises(ValueError):
        mesh_edge_message_passing_ref(
            np.zeros((2, 2), np.float32), np.zeros((2, 1), np.int32), np.zeros((1, 2), np.float32),
            np.zeros((6, 2), np.float32), np.zeros((2,), np.float32),
            np.zeros((4, 2), np.float32), np.zeros((2,), np.float32), act=2)

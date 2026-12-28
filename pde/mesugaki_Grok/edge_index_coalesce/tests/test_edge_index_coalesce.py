# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and invariant tests for EdgeIndexCoalesce."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytest


def edge_index_coalesce_ref(
    src: np.ndarray, dst: np.ndarray, attr: Optional[np.ndarray], num_nodes: int
):
    key = src.astype(np.int64) * num_nodes + dst.astype(np.int64)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    uniq_mask = np.ones_like(sorted_key, dtype=bool)
    if sorted_key.size > 1:
        uniq_mask[1:] = sorted_key[1:] != sorted_key[:-1]
    uniq = sorted_key[uniq_mask]
    out_src = (uniq // num_nodes).astype(np.int32)
    out_dst = (uniq % num_nodes).astype(np.int32)
    inverse = np.searchsorted(uniq, key).astype(np.int32)
    if attr is None:
        out_attr = None
    else:
        out_attr = np.zeros((uniq.shape[0],) + attr.shape[1:], dtype=np.float32)
        np.add.at(out_attr, inverse, attr)
    return out_src, out_dst, out_attr, inverse


def test_basic_empty_and_no_attr():
    s = np.array([0, 0, 3], dtype=np.int32)
    t = np.array([1, 1, 2], dtype=np.int32)
    a = np.array([[1.0], [2.0], [5.0]], dtype=np.float32)
    os, ot, oa, inv = edge_index_coalesce_ref(s, t, a, num_nodes=4)
    assert np.array_equal(os, [0, 3])
    assert np.array_equal(ot, [1, 2])
    assert np.allclose(oa, [[3.0], [5.0]])
    assert np.array_equal(inv, [0, 0, 1])

    os0, ot0, oa0, inv0 = edge_index_coalesce_ref(
        np.zeros(0, np.int32),
        np.zeros(0, np.int32),
        np.zeros((0, 2), np.float32),
        num_nodes=4,
    )
    assert (
        os0.shape == (0,)
        and ot0.shape == (0,)
        and oa0.shape == (0, 2)
        and inv0.shape == (0,)
    )

    osn, otn, oan, invn = edge_index_coalesce_ref(s, t, None, num_nodes=4)
    assert oan is None and np.array_equal(osn[invn], s) and np.array_equal(otn[invn], t)


@pytest.mark.parametrize(
    "num_nodes,k_edges,dim", [(1, 256, 8), (1048576, 1024, 8), (512, 512, 32)]
)
def test_large_node_id_64bit_key_and_invariants(num_nodes: int, k_edges: int, dim: int):
    rng = np.random.default_rng(num_nodes + k_edges)
    s = rng.integers(0, num_nodes, size=k_edges, dtype=np.int32)
    t = rng.integers(0, num_nodes, size=k_edges, dtype=np.int32)
    if num_nodes > 1:
        s[:2] = num_nodes - 1
        t[:2] = [num_nodes - 1, 0]
    a = rng.uniform(0.5, 1.0, size=(k_edges, dim)).astype(np.float32)
    os, ot, oa, inv = edge_index_coalesce_ref(s, t, a, num_nodes=num_nodes)
    assert np.array_equal(os[inv], s)
    assert np.array_equal(ot[inv], t)
    keys = os.astype(np.int64) * num_nodes + ot.astype(np.int64)
    assert np.all(keys[1:] > keys[:-1])
    assert np.allclose(oa.sum(axis=0), a.sum(axis=0), rtol=1e-5)

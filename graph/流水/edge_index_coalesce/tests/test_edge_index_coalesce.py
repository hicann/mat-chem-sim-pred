# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for EdgeIndexCoalesce."""

import numpy as np
import pytest


def edge_index_coalesce_ref(src: np.ndarray, dst: np.ndarray, attr: np.ndarray, num_nodes: int):
    if src.ndim != 1 or dst.shape != src.shape or num_nodes <= 0:
        raise ValueError("src/dst must be matching 1D arrays and num_nodes > 0")
    key = src.astype(np.int64) * num_nodes + dst.astype(np.int64)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    uniq_mask = np.ones_like(sorted_key, dtype=bool)
    uniq_mask[1:] = sorted_key[1:] != sorted_key[:-1]
    uniq = sorted_key[uniq_mask]
    out_src = (uniq // num_nodes).astype(np.int32)
    out_dst = (uniq % num_nodes).astype(np.int32)
    inverse = np.searchsorted(uniq, key).astype(np.int32)
    out_attr = np.zeros((uniq.shape[0],) + attr.shape[1:], dtype=np.float32)
    np.add.at(out_attr, inverse, attr)
    return out_src, out_dst, out_attr, inverse


def test_deterministic_coalesce():
    src = np.array([2, 0, 2], dtype=np.int32)
    dst = np.array([1, 3, 1], dtype=np.int32)
    attr = np.array([[1.5], [2.0], [3.5]], dtype=np.float32)
    os_, od, oa, inv = edge_index_coalesce_ref(src, dst, attr, num_nodes=4)
    np.testing.assert_array_equal(os_, [0, 2])
    np.testing.assert_array_equal(od, [3, 1])
    np.testing.assert_allclose(oa, [[2.0], [5.0]], atol=1e-6)
    np.testing.assert_array_equal(inv, [1, 0, 1])


@pytest.mark.parametrize(("k", "d", "num_nodes"), [(64, 8, 16), (128, 16, 16), (37, 5, 9)])
def test_random_graphs(k, d, num_nodes):
    rng = np.random.default_rng(k * 17 + d)
    src = rng.integers(0, num_nodes, size=(k,), dtype=np.int32)
    dst = rng.integers(0, num_nodes, size=(k,), dtype=np.int32)
    attr = rng.standard_normal((k, d)).astype(np.float32)
    os_, od, oa, inv = edge_index_coalesce_ref(src, dst, attr, num_nodes=num_nodes)
    assert os_.shape == od.shape and oa.shape == (os_.shape[0], d) and inv.shape == (k,)
    np.testing.assert_array_equal(os_[inv], src)
    np.testing.assert_array_equal(od[inv], dst)


def test_invalid():
    with pytest.raises(ValueError):
        edge_index_coalesce_ref(np.zeros((3,), np.int32), np.zeros((3,), np.int32), np.zeros((3, 1), np.float32), 0)

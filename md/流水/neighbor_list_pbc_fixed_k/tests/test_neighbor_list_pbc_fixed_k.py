# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for NeighborListPbcFixedK."""

import numpy as np
import pytest


def neighbor_list_pbc_fixed_k_ref(pos: np.ndarray, box: np.ndarray, r_cut: float, k: int):
    if pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError("pos must be [B, N, 3]")
    if box.ndim != 3 or box.shape[1:] != (3, 3):
        raise ValueError("box must be [B, 3, 3]")
    if pos.shape[0] != box.shape[0] or r_cut <= 0.0 or k <= 0:
        raise ValueError("invalid batch/cutoff/k parameters")
    b, n, _ = pos.shape
    idx = np.full((b, n, k), -1, dtype=np.int32)
    dist = np.full((b, n, k), np.inf, dtype=np.float32)
    num = np.zeros((b, n), dtype=np.int32)
    for bi in range(b):
        cell = box[bi].astype(np.float64)
        inv_cell = np.linalg.inv(cell)
        coords = pos[bi].astype(np.float64)
        for i in range(n):
            diff = coords - coords[i]
            frac = diff @ inv_cell
            frac -= np.round(frac)
            dr = frac @ cell
            d = np.linalg.norm(dr, axis=-1)
            mask = (np.arange(n) != i) & (d < r_cut)
            js = np.nonzero(mask)[0]
            ds = d[js]
            order = np.lexsort((js, ds))
            js = js[order][:k]
            ds = ds[order][:k]
            cnt = len(js)
            num[bi, i] = cnt
            if cnt > 0:
                idx[bi, i, :cnt] = js.astype(np.int32)
                dist[bi, i, :cnt] = ds.astype(np.float32)
    return idx, dist, num


def test_pbc_wrap_and_single_atom():
    pos = np.array([[[1.0, 1.0, 1.0], [9.0, 1.0, 1.0]]], dtype=np.float32)
    box = np.array([np.diag([10.0, 10.0, 10.0])], dtype=np.float32)
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=3.0, k=4)
    np.testing.assert_array_equal(num, [[1, 1]])
    np.testing.assert_array_equal(idx[0, 0], [1, -1, -1, -1])
    np.testing.assert_allclose(dist[0, 0, 0], 2.0, atol=1e-6)
    assert np.isinf(dist[0, 0, 1:]).all()

    idx1, dist1, num1 = neighbor_list_pbc_fixed_k_ref(pos[:, :1, :], box, r_cut=5.0, k=4)
    np.testing.assert_array_equal(num1, [[0]])
    np.testing.assert_array_equal(idx1, [[[-1, -1, -1, -1]]])
    assert np.isinf(dist1).all()


@pytest.mark.parametrize(("b", "n", "k"), [(2, 16, 8), (1, 9, 4), (1, 7, 1)])
def test_triclinic_and_truncation(b, n, k):
    rng = np.random.default_rng(b * 31 + n * 7 + k)
    cell = np.array([[12.0, 0.0, 0.0], [3.0, 12.0, 0.0], [1.5, 2.0, 12.0]], dtype=np.float32)
    box = np.broadcast_to(cell, (b, 3, 3)).copy()
    frac = rng.random((b, n, 3)).astype(np.float32)
    pos = frac @ cell
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=6.0, k=k)
    assert idx.shape == (b, n, k)
    assert dist.shape == (b, n, k)
    assert num.shape == (b, n)
    assert (num <= k).all()


def test_invalid_parameters():
    with pytest.raises(ValueError):
        neighbor_list_pbc_fixed_k_ref(np.zeros((1, 4, 3), dtype=np.float32), np.eye(3, dtype=np.float32)[None], 0.0, 4)

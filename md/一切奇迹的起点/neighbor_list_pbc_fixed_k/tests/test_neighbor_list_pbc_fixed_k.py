# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def _diag_box(a, b, c):
    return np.diag(np.array([a, b, c], dtype=np.float64))


def _triclinic_60_cell():
    a = 8.0
    a1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([a * 0.5, a * np.sqrt(3.0) / 2.0, 0.0], dtype=np.float64)
    a3 = np.array([a * 0.5, a / (2.0 * np.sqrt(3.0)), a * np.sqrt(2.0 / 3.0)], dtype=np.float64)
    return np.stack([a1, a2, a3])


def _naive_pbc_reference(pos, box, r_cut, top_k):
    pos64 = np.asarray(pos, dtype=np.float64)
    box64 = np.asarray(box, dtype=np.float64)
    batches, atoms, _ = pos64.shape
    inv = np.linalg.inv(box64)
    idx = np.full((batches, atoms, top_k), -1, dtype=np.int32)
    dist = np.full((batches, atoms, top_k), np.inf, dtype=np.float32)
    num = np.zeros((batches, atoms), dtype=np.int32)
    rc2 = float(r_cut) * float(r_cut)
    for b in range(batches):
        coords = pos64[b]
        cell = box64[b]
        inv_cell = inv[b]
        for i in range(atoms):
            diff = coords[i] - coords
            frac = diff @ inv_cell
            frac -= np.round(frac)
            cart = frac @ cell
            d2 = np.sum(cart * cart, axis=-1)
            d2[i] = np.inf
            mask = d2 < rc2
            js = np.nonzero(mask)[0]
            if js.size == 0:
                continue
            ds32 = np.sqrt(d2[js]).astype(np.float32)
            order = np.lexsort((js, ds32))
            take = min(int(js.size), int(top_k))
            sel = order[:take]
            idx[b, i, :take] = js[sel].astype(np.int32)
            dist[b, i, :take] = ds32[sel]
            num[b, i] = take
    return idx, dist, num


def _pbc_shift_triples():
    out = []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                out.append((ox, oy, oz))
    return out


def _collect_cell_pairs(f, cell, c, ncell, order, cid_s, r_cut):
    ar = np.arange(f.shape[0])
    i_list, j_list, d_list = [], [], []
    for ox, oy, oz in _pbc_shift_triples():
        nx, ny, nz = c[:, 0] + ox, c[:, 1] + oy, c[:, 2] + oz
        tx, ty, tz = nx % ncell[0], ny % ncell[1], nz % ncell[2]
        tgt = (tx * ncell[1] + ty) * ncell[2] + tz
        lo = np.searchsorted(cid_s, tgt, side="left")
        hi = np.searchsorted(cid_s, tgt, side="right")
        cnt = hi - lo
        total = int(cnt.sum())
        if total == 0:
            continue
        starts = np.cumsum(cnt) - cnt
        ii = np.repeat(ar, cnt)
        jj = order[np.repeat(lo - starts, cnt) + np.arange(total)]
        img = np.stack([(nx - tx) // ncell[0], (ny - ty) // ncell[1], (nz - tz) // ncell[2]], axis=-1)
        df = f[ii] - f[jj] + img[ii]
        df -= np.round(df)
        cart = np.einsum("ij,jk->ik", df, cell)
        d2 = np.sum(cart * cart, axis=-1)
        keep = (d2 < r_cut * r_cut) & (ii != jj)
        if keep.any():
            i_list.append(ii[keep])
            j_list.append(jj[keep])
            d_list.append(np.sqrt(d2[keep]))
    return i_list, j_list, d_list


def _pack_batch_neighbors(i_list, j_list, d_list, atoms, ncell, top_k, idx_b, dist_b):
    ar = np.arange(atoms)
    all_i = np.concatenate(i_list)
    all_j = np.concatenate(j_list)
    all_d = np.concatenate(d_list)
    if ncell.min() <= 2:
        keys = all_i.astype(np.int64) * atoms + all_j
        _, uniq = np.unique(keys, return_index=True)
        all_i, all_j, all_d = all_i[uniq], all_j[uniq], all_d[uniq]
    d32 = all_d.astype(np.float32)
    s = np.lexsort((all_j, d32, all_i))
    all_i, all_j, d32 = all_i[s], all_j[s], d32[s]
    start = np.searchsorted(all_i, ar, side="left")
    stop = np.searchsorted(all_i, ar, side="right")
    take = np.minimum(stop - start, top_k)
    rows = np.repeat(ar, take)
    cols = np.arange(int(take.sum())) - np.repeat(np.cumsum(take) - take, take)
    pick = np.repeat(start, take) + cols
    idx_b[rows, cols] = all_j[pick]
    dist_b[rows, cols] = d32[pick]
    return take


def _cell_list_pbc(pos, box, r_cut, top_k):
    pos64 = np.asarray(pos, dtype=np.float64)
    box64 = np.asarray(box, dtype=np.float64)
    batches, atoms, _ = pos64.shape
    inv = np.linalg.inv(box64)
    frac = pos64 @ inv
    idx = np.full((batches, atoms, top_k), -1, dtype=np.int32)
    dist = np.full((batches, atoms, top_k), np.inf, dtype=np.float32)
    num = np.zeros((batches, atoms), dtype=np.int32)
    for b in range(batches):
        heights = 1.0 / np.linalg.norm(inv[b], axis=0)
        ncell = np.maximum(1, np.floor(heights / r_cut).astype(np.int64))
        c = np.floor(frac[b] * ncell).astype(np.int64) % ncell
        cid = (c[:, 0] * ncell[1] + c[:, 1]) * ncell[2] + c[:, 2]
        order = np.argsort(cid, kind="stable")
        i_list, j_list, d_list = _collect_cell_pairs(frac[b], box64[b], c, ncell, order, cid[order], r_cut)
        if i_list:
            num[b] = _pack_batch_neighbors(i_list, j_list, d_list, atoms, ncell, top_k, idx[b], dist[b])
    return idx, dist, num


def _assert_matches_naive(pos, box, r_cut, top_k):
    pos32 = np.asarray(pos, dtype=np.float32)
    box32 = np.asarray(box, dtype=np.float32)
    c_idx, c_dist, c_num = _cell_list_pbc(pos32, box32, r_cut, top_k)
    n_idx, n_dist, n_num = _naive_pbc_reference(pos32, box32, r_cut, top_k)
    assert c_idx.shape == (pos32.shape[0], pos32.shape[1], top_k)
    assert c_dist.shape == (pos32.shape[0], pos32.shape[1], top_k)
    assert c_num.shape == (pos32.shape[0], pos32.shape[1])
    assert c_idx.dtype == np.int32
    assert c_dist.dtype == np.float32
    assert c_num.dtype == np.int32
    np.testing.assert_array_equal(c_num, n_num)
    np.testing.assert_array_equal(c_idx, n_idx)
    valid = c_idx >= 0
    np.testing.assert_allclose(c_dist[valid], n_dist[valid], rtol=1e-5, atol=1e-5)
    assert np.all(np.isinf(c_dist[~valid]) & (c_dist[~valid] > 0))
    return c_idx, c_dist, c_num


def test_basic_orthogonal():
    rng = np.random.default_rng(0)
    box = np.stack([_diag_box(10.0, 10.0, 10.0), _diag_box(9.0, 10.0, 11.0)])
    pos = np.zeros((2, 10, 3), dtype=np.float64)
    pos[0] = np.array([
        [1.0, 1.0, 1.0], [9.0, 1.0, 1.0], [2.0, 2.0, 2.0], [8.0, 2.0, 2.0],
        [2.0, 2.0, 8.0], [8.0, 2.0, 8.0], [2.0, 8.0, 2.0], [8.0, 8.0, 2.0],
        [2.0, 8.0, 8.0], [8.0, 8.0, 8.0],
    ])
    pos[1] = rng.random((10, 3)) * np.array([9.0, 10.0, 11.0])
    idx, dist, num = _assert_matches_naive(pos, box, 3.0, 8)
    assert num[0, 0] >= 2
    assert idx[0, 0, 0] == 2
    assert np.isclose(dist[0, 0, 0], np.sqrt(3.0), atol=1e-5)


def test_triclinic():
    rng = np.random.default_rng(1)
    cell = np.stack([
        np.array([16.0, 0.0, 0.0]),
        np.array([4.0, 16.0, 0.0]),
        np.array([2.5, 3.0, 16.0]),
    ])
    box = np.repeat(cell[None, :, :], 4, axis=0)
    g = (np.arange(5, dtype=np.float64) + 0.5) / 5.0
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    pos = np.zeros((4, 103, 3), dtype=np.float64)
    for b in range(4):
        sel = rng.permutation(grid.shape[0])[:103]
        pos[b] = grid[sel] @ cell
    _assert_matches_naive(pos, box, 5.0, 64)


def test_single_atom():
    box = _diag_box(10.0, 10.0, 10.0)[None, :, :]
    pos = np.array([[[5.0, 5.0, 5.0]]], dtype=np.float64)
    idx, dist, num = _assert_matches_naive(pos, box, 5.0, 8)
    assert int(num[0, 0]) == 0
    assert np.all(idx == -1)
    assert np.all(np.isinf(dist))


def test_isolated():
    box = np.repeat(_diag_box(20.0, 20.0, 20.0)[None, :, :], 2, axis=0)
    pos = np.zeros((2, 5, 3), dtype=np.float64)
    pos[0] = np.array([
        [3.0, 3.0, 3.0], [9.0, 3.0, 3.0], [3.0, 9.0, 3.0],
        [3.0, 3.0, 9.0], [9.0, 9.0, 9.0],
    ])
    pos[1] = np.array([
        [4.0, 4.0, 4.0], [11.0, 4.0, 4.0], [4.0, 11.0, 4.0],
        [4.0, 4.0, 11.0], [11.0, 11.0, 11.0],
    ])
    idx, _, num = _assert_matches_naive(pos, box, 5.0, 8)
    assert np.all(num == 0)
    assert np.all(idx == -1)


def test_truncate():
    box = _diag_box(40.0, 40.0, 40.0)[None, :, :]
    pos = np.zeros((1, 101, 3), dtype=np.float64)
    center = np.array([20.0, 20.0, 20.0])
    pos[0, 0] = center
    k = np.arange(100, dtype=np.float64)
    z = 1.0 - 2.0 * (k + 0.5) / 100.0
    rxy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = np.pi * (3.0 - np.sqrt(5.0)) * k
    dirs = np.stack([rxy * np.cos(theta), rxy * np.sin(theta), z], axis=1)
    rad = 2.5 + 2.4 * k / 99.0
    pos[0, 1:] = center + dirs * rad[:, None]
    _, dist, num = _assert_matches_naive(pos, box, 5.0, 64)
    assert int(num[0, 0]) == 64
    assert np.all(np.diff(dist[0, 0]) >= 0.0)


def test_exact_rcut_and_near_rcut():
    box = _diag_box(20.0, 20.0, 20.0)[None, :, :]
    pos_eq = np.array([[
        [5.0, 5.0, 5.0], [8.0, 5.0, 5.0], [5.0, 7.0, 5.0], [15.0, 15.0, 15.0],
    ]])
    idx_eq, _, num_eq = _assert_matches_naive(pos_eq, box, 3.0, 8)
    assert int(num_eq[0, 0]) == 1
    assert int(idx_eq[0, 0, 0]) == 2
    pos_near = np.array([[
        [5.0, 5.0, 5.0], [9.9995, 5.0, 5.0], [5.0, 5.0, 0.5], [15.0, 15.0, 15.0],
    ]])
    idx_near, _, num_near = _assert_matches_naive(pos_near, box, 5.0, 8)
    assert int(num_near[0, 0]) == 2
    assert list(idx_near[0, 0, :2]) == [2, 1]


def test_critical_cell():
    box = np.stack([_diag_box(6.0, 6.0, 6.0), _triclinic_60_cell()])
    pos = np.zeros((2, 6, 3), dtype=np.float64)
    pos[0] = np.array([
        [0.3, 3.0, 3.0], [5.7, 3.0, 3.0], [3.0, 0.3, 3.0],
        [3.0, 5.7, 3.0], [3.0, 3.0, 0.3], [3.0, 3.0, 5.7],
    ])
    frac = np.array([
        [0.05, 0.3, 0.3], [0.95, 0.3, 0.3], [0.05, 0.75, 0.3],
        [0.05, 0.3, 0.75], [0.5, 0.5, 0.5], [0.05, 0.05, 0.05],
    ])
    pos[1] = frac @ box[1]
    idx, dist, _ = _assert_matches_naive(pos, box, 3.0, 8)
    assert int(idx[0, 0, 0]) == 1
    assert np.isclose(dist[0, 0, 0], 0.6, atol=1e-4)


def test_tie_and_half_frac():
    box = _diag_box(20.0, 20.0, 20.0)[None, :, :]
    pos_tie = np.array([[
        [10.0, 10.0, 10.0], [2.0, 2.0, 2.0], [5.0, 2.0, 15.0], [15.0, 5.0, 2.0],
        [2.0, 15.0, 5.0], [12.0, 10.0, 10.0], [17.0, 17.0, 17.0], [3.0, 17.0, 3.0],
        [17.0, 3.0, 17.0], [10.0, 12.0, 10.0],
    ]])
    idx_tie, dist_tie, num_tie = _assert_matches_naive(pos_tie, box, 5.0, 8)
    assert int(num_tie[0, 0]) == 2
    assert list(idx_tie[0, 0, :2]) == [5, 9]
    assert np.isclose(dist_tie[0, 0, 0], 2.0, atol=1e-5)
    pos_half = np.array([[
        [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0], [10.0, 10.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.6, 0.0],
    ]])
    _assert_matches_naive(pos_half, box, 5.0, 8)


def test_unaligned_and_large_coord():
    box_u = _diag_box(10.0, 10.0, 10.0)[None, :, :]
    pos_u = np.array([[
        [5.0, 5.0, 5.0], [7.1, 5.0, 5.0], [5.0, 7.4, 5.0], [2.3, 5.0, 5.0],
        [5.0, 5.0, 2.5], [8.6, 8.6, 5.0], [1.4, 1.4, 5.0],
    ]])
    idx_u, _, num_u = _assert_matches_naive(pos_u, box_u, 3.0, 1)
    assert int(num_u[0, 0]) == 1
    assert int(idx_u[0, 0, 0]) == 1
    rng = np.random.default_rng(13)
    box_l = np.repeat(_diag_box(1000.0, 1000.0, 1000.0)[None, :, :], 2, axis=0)
    g = (np.arange(4, dtype=np.float64) - 1.5) * 5.5
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    pos_l = np.zeros((2, 64, 3), dtype=np.float64)
    for b in range(2):
        pos_l[b] = 950.0 + grid + rng.normal(0.0, 0.15, size=(64, 3))
    _assert_matches_naive(pos_l, box_l, 8.0, 32)


if __name__ == "__main__":
    test_basic_orthogonal()
    test_triclinic()
    test_single_atom()
    test_isolated()
    test_truncate()
    test_exact_rcut_and_near_rcut()
    test_critical_cell()
    test_tie_and_half_frac()
    test_unaligned_and_large_coord()

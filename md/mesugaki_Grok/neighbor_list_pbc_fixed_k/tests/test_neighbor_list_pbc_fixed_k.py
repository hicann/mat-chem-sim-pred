# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and contract tests for NeighborListPbcFixedK."""

import itertools

import numpy as np
import pytest


def _build_neighbor_offsets():
    offsets = [(0, 0, 0)]
    for shift in itertools.product((-1, 0, 1), repeat=3):
        if shift != (0, 0, 0):
            offsets.append(shift)
    return offsets


_ALL27 = _build_neighbor_offsets()


def _collect_batch_pairs(
    f: np.ndarray, cell: np.ndarray, inv_b: np.ndarray, r_cut: float
):
    num_atoms = f.shape[0]
    heights = 1.0 / np.linalg.norm(inv_b, axis=0)
    n_cells = np.maximum(1, np.floor(heights / r_cut).astype(np.int64))
    c = np.floor(f * n_cells).astype(np.int64) % n_cells
    cid = (c[:, 0] * n_cells[1] + c[:, 1]) * n_cells[2] + c[:, 2]
    order = np.argsort(cid, kind="stable")
    cid_s = cid[order]
    ar = np.arange(num_atoms)
    is_list, js_list, ds_list = [], [], []
    for ox, oy, oz in _ALL27:
        nx, ny, nz = c[:, 0] + ox, c[:, 1] + oy, c[:, 2] + oz
        tx, ty, tz = nx % n_cells[0], ny % n_cells[1], nz % n_cells[2]
        tgt = (tx * n_cells[1] + ty) * n_cells[2] + tz
        lo = np.searchsorted(cid_s, tgt, side="left")
        hi = np.searchsorted(cid_s, tgt, side="right")
        cnt = hi - lo
        total = int(cnt.sum())
        if total == 0:
            continue
        starts = np.cumsum(cnt) - cnt
        ii = np.repeat(ar, cnt)
        jj = order[np.repeat(lo - starts, cnt) + np.arange(total)]
        shift = np.stack(
            [
                (nx - tx) // n_cells[0],
                (ny - ty) // n_cells[1],
                (nz - tz) // n_cells[2],
            ],
            axis=-1,
        )
        df = f[ii] - f[jj] + shift[ii]
        df -= np.round(df)
        d2 = ((df @ cell) ** 2).sum(-1)
        keep = (d2 < r_cut * r_cut) & (ii != jj)
        if keep.any():
            is_list.append(ii[keep])
            js_list.append(jj[keep])
            ds_list.append(np.sqrt(d2[keep]))
    return is_list, js_list, ds_list, int(n_cells.min())


def neighbor_list_pbc_fixed_k_ref(
    pos: np.ndarray, box: np.ndarray, r_cut: float, k_max: int
):
    pos64 = np.asarray(pos, dtype=np.float64)
    box64 = np.asarray(box, dtype=np.float64)
    batch, num_atoms, _ = pos64.shape
    inv = np.linalg.inv(box64)
    frac = pos64 @ inv
    idx = np.full((batch, num_atoms, k_max), -1, dtype=np.int32)
    dist = np.full((batch, num_atoms, k_max), np.inf, dtype=np.float32)
    num = np.zeros((batch, num_atoms), dtype=np.int32)
    ar = np.arange(num_atoms)

    for b in range(batch):
        is_list, js_list, ds_list, min_cells = _collect_batch_pairs(
            frac[b], box64[b], inv[b], r_cut
        )
        if not is_list:
            continue
        i_arr = np.concatenate(is_list)
        j_arr = np.concatenate(js_list)
        d_arr = np.concatenate(ds_list)
        if min_cells <= 2:
            key = i_arr.astype(np.int64) * num_atoms + j_arr
            _, uniq = np.unique(key, return_index=True)
            i_arr, j_arr, d_arr = i_arr[uniq], j_arr[uniq], d_arr[uniq]
        d32 = d_arr.astype(np.float32)
        s = np.lexsort((j_arr, d32, i_arr))
        i_arr, j_arr, d32 = i_arr[s], j_arr[s], d32[s]
        start = np.searchsorted(i_arr, ar, side="left")
        stop = np.searchsorted(i_arr, ar, side="right")
        take = np.minimum(stop - start, k_max)
        rows = np.repeat(ar, take)
        cols = np.arange(int(take.sum())) - np.repeat(np.cumsum(take) - take, take)
        pick = np.repeat(start, take) + cols
        idx[b][rows, cols] = j_arr[pick]
        dist[b][rows, cols] = d32[pick]
        num[b] = take
    return idx, dist, num


def test_pbc_minimum_image_and_strict_cutoff():
    box = np.array(
        [[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]], dtype=np.float32
    )
    pos = np.array(
        [[[1.0, 1.0, 1.0], [9.0, 1.0, 1.0], [4.0, 1.0, 1.0]]], dtype=np.float32
    )
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=3.0, k_max=4)
    # Atom 0 sees atom 1 at PBC distance 2.0 (< 3.0); atom 2 is at exact 3.0 (excluded).
    assert num[0, 0] == 1
    assert idx[0, 0, 0] == 1
    assert np.isclose(dist[0, 0, 0], 2.0, atol=1e-6)
    assert np.all(idx[0, 0, 1:] == -1)
    assert np.all(np.isposinf(dist[0, 0, 1:]))


def test_single_atom_and_isolated():
    box = np.array(
        [[[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]], dtype=np.float32
    )
    pos_single = np.array([[[5.0, 5.0, 5.0]]], dtype=np.float32)
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos_single, box, r_cut=5.0, k_max=8)
    assert idx.shape == (1, 1, 8)
    assert num[0, 0] == 0
    assert np.all(idx == -1)
    assert np.all(np.isposinf(dist))


def test_tie_breaking_and_truncation():
    box = np.array(
        [[[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]], dtype=np.float32
    )
    pos = np.array(
        [
            [
                [10.0, 10.0, 10.0],
                [12.0, 10.0, 10.0],
                [8.0, 10.0, 10.0],
                [10.0, 12.0, 10.0],
            ]
        ],
        dtype=np.float32,
    )
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=5.0, k_max=2)
    # Atoms 1, 2, 3 are all at distance 2.0 from atom 0 -> ascending index tie-break picks [1, 2].
    assert num[0, 0] == 2
    assert idx[0, 0].tolist() == [1, 2]
    assert np.allclose(dist[0, 0], [2.0, 2.0], atol=1e-6)


@pytest.mark.parametrize("n_atoms,k_max", [(7, 1), (35, 16), (64, 32)])
def test_triclinic_invariants(n_atoms: int, k_max: int):
    rng = np.random.default_rng(42 + n_atoms)
    cell = np.array(
        [[16.0, 0.0, 0.0], [4.0, 16.0, 0.0], [2.5, 3.0, 16.0]], dtype=np.float64
    )
    frac = rng.random((2, n_atoms, 3))
    pos = (frac @ cell).astype(np.float32)
    box = np.broadcast_to(cell, (2, 3, 3)).astype(np.float32).copy()
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=5.0, k_max=k_max)

    assert idx.shape == (2, n_atoms, k_max) and idx.dtype == np.int32
    assert dist.shape == (2, n_atoms, k_max) and dist.dtype == np.float32
    assert num.shape == (2, n_atoms) and num.dtype == np.int32
    for b in range(2):
        for i in range(n_atoms):
            cnt = int(num[b, i])
            assert 0 <= cnt <= k_max
            assert np.all(idx[b, i, :cnt] >= 0)
            assert np.all(idx[b, i, :cnt] != i)
            assert np.all(idx[b, i, cnt:] == -1)
            assert np.all(np.isposinf(dist[b, i, cnt:]))
            if cnt > 1:
                assert np.all(np.diff(dist[b, i, :cnt]) >= 0.0)

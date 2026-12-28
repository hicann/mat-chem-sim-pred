# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import itertools
import logging
import time
import numpy as np

LOGGER = logging.getLogger(__name__)


def _make_case(cid, name, seed, batch_size, num_atoms, k_cap, r_cut, mode):
    return {
        'id': cid,
        'name': name,
        'dtype': 'float32',
        'seed': seed,
        'params': {
            'B': batch_size,
            'N': num_atoms,
            'K': k_cap,
            'r_cut': r_cut,
            'mode': mode,
        },
    }


CASES = [
    _make_case('01', '基础：B=2,N=10,K=8 正交晶胞', 0, 2, 10, 8, 3.0, 'basic_orthogonal'),
    _make_case('02', '常规：B=8,N=103,K=64 三斜晶胞', 1, 8, 103, 64, 5.0, 'triclinic'),
    _make_case('03', '退化：N=1', 2, 1, 1, 8, 5.0, 'single_atom'),
    _make_case('04', '退化：孤立原子', 3, 2, 5, 8, 5.0, 'isolated'),
    _make_case('05', '常规：真实邻居数 3', 4, 1, 8, 64, 5.0, 'three_neighbors'),
    _make_case('06', '常规：真实邻居数等于 K', 5, 1, 9, 8, 2.8, 'full_slots'),
    _make_case('07', '截断：真实邻居数 100，K=64', 6, 1, 101, 64, 5.0, 'truncate'),
    _make_case('08', '边界：d 恰等于 r_cut', 7, 1, 4, 8, 3.0, 'exact_rcut'),
    _make_case('09', '边界：d = r_cut·(1−1e-4)', 8, 1, 4, 8, 5.0, 'near_rcut'),
    _make_case('10', '临界晶胞：L=2·r_cut 与 60° 三斜胞', 9, 2, 6, 8, 3.0, 'critical_cell'),
    _make_case('11', '分数位移落在 ±0.5 中点', 10, 1, 8, 8, 5.0, 'half_frac'),
    _make_case('12', '平局：两个邻居等距', 11, 1, 10, 8, 5.0, 'tie'),
    _make_case('13', '非对齐：N=7, K=1', 12, 1, 7, 1, 3.0, 'unaligned'),
    _make_case('14', '大数值：坐标达 1e3，r_cut=8.0', 13, 2, 64, 32, 8.0, 'large_coord'),
    _make_case('15', '高维：B=1, N=1e5, K=64', 14, 1, 100000, 64, 5.0, 'perf'),
]


def _check_expect(cond, msg):
    if not cond:
        raise ValueError(msg)


def _diag(ax, ay, az):
    return np.diag(np.array([ax, ay, az], dtype=np.float64))


def _six_cell():
    side = 8.0
    a1 = np.array([side, 0.0, 0.0])
    a2 = np.array([side * 0.5, side * np.sqrt(3.0) / 2.0, 0.0])
    a3 = np.array([side * 0.5, side / (2.0 * np.sqrt(3.0)), side * np.sqrt(2.0 / 3.0)])
    return np.stack([a1, a2, a3])


def _fill_basic_or_grid(mode, rng, batch_size, num_atoms, pos, box):
    if mode == 'basic_orthogonal':
        box[0] = _diag(10.0, 10.0, 10.0)
        box[1] = _diag(9.0, 10.0, 11.0)
        pos[0] = np.array([
            [1.0, 1.0, 1.0], [9.0, 1.0, 1.0], [2.0, 2.0, 2.0], [8.0, 2.0, 2.0],
            [2.0, 2.0, 8.0], [8.0, 2.0, 8.0], [2.0, 8.0, 2.0], [8.0, 8.0, 2.0],
            [2.0, 8.0, 8.0], [8.0, 8.0, 8.0],
        ])
        pos[1] = rng.random((num_atoms, 3)) * np.array([9.0, 10.0, 11.0])
    elif mode == 'triclinic':
        cell = np.stack([np.array([16.0, 0.0, 0.0]), np.array([4.0, 16.0, 0.0]), np.array([2.5, 3.0, 16.0])])
        box[:] = cell
        coord = (np.arange(5, dtype=np.float64) + 0.5) / 5.0
        grid = np.stack(np.meshgrid(coord, coord, coord, indexing='ij'), axis=-1).reshape(-1, 3)
        for batch_idx in range(batch_size):
            pos[batch_idx] = grid[rng.permutation(grid.shape[0])[:num_atoms]] @ cell
    elif mode == 'large_coord':
        box[:] = _diag(1000.0, 1000.0, 1000.0)
        coord = (np.arange(4, dtype=np.float64) - 1.5) * 5.5
        grid = np.stack(np.meshgrid(coord, coord, coord, indexing='ij'), axis=-1).reshape(-1, 3)
        for batch_idx in range(batch_size):
            pos[batch_idx] = 950.0 + grid + rng.normal(0.0, 0.15, size=(num_atoms, 3))
    elif mode == 'perf':
        box[:] = _diag(144.0, 144.0, 144.0)
        coord = (np.arange(48, dtype=np.float64) + 0.5) * 3.0
        grid = np.stack(np.meshgrid(coord, coord, coord, indexing='ij'), axis=-1).reshape(-1, 3)
        for batch_idx in range(batch_size):
            sel = rng.permutation(grid.shape[0])[:num_atoms]
            pos[batch_idx] = grid[sel] + rng.normal(0.0, 0.005, size=(num_atoms, 3))


def _make_full_slots_pos():
    rows = [[5.0, 5.0, 5.0]]
    for sx, sy, sz in itertools.product((-1.5, 1.5), repeat=3):
        rows.append([5.0 + sx, 5.0 + sy, 5.0 + sz])
    return np.array(rows)


def _fill_special_modes(mode, num_atoms, pos, box):
    if mode == 'single_atom':
        box[:] = _diag(10.0, 10.0, 10.0)
        pos[:] = np.array([5.0, 5.0, 5.0])
    elif mode == 'isolated':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[3.0, 3.0, 3.0], [9.0, 3.0, 3.0], [3.0, 9.0, 3.0], [3.0, 3.0, 9.0], [9.0, 9.0, 9.0]])
        pos[1] = np.array([[4.0, 4.0, 4.0], [11.0, 4.0, 4.0], [4.0, 11.0, 4.0], [4.0, 4.0, 11.0], [11.0, 11.0, 11.0]])
    elif mode == 'three_neighbors':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([
            [10.0, 10.0, 10.0], [12.0, 10.0, 10.0], [10.0, 12.0, 10.0], [10.0, 10.0, 12.0],
            [2.0, 2.0, 2.0], [2.0, 2.0, 18.0], [18.0, 18.0, 2.0], [18.0, 2.0, 18.0],
        ])
    elif mode == 'full_slots':
        box[:] = _diag(10.0, 10.0, 10.0)
        pos[0] = _make_full_slots_pos()
    elif mode == 'truncate':
        box[:] = _diag(40.0, 40.0, 40.0)
        center = np.array([20.0, 20.0, 20.0])
        pos[0, 0] = center
        idx_arr = np.arange(num_atoms - 1, dtype=np.float64)
        count = float(num_atoms - 1)
        z_val = 1.0 - 2.0 * (idx_arr + 0.5) / count
        rxy = np.sqrt(np.maximum(0.0, 1.0 - z_val * z_val))
        theta = np.pi * (3.0 - np.sqrt(5.0)) * idx_arr
        dirs = np.stack([rxy * np.cos(theta), rxy * np.sin(theta), z_val], axis=1)
        rad = 2.5 + 2.4 * idx_arr / (count - 1.0)
        pos[0, 1:] = center + dirs * rad[:, None]


def _fill_boundary_modes(mode, pos, box):
    if mode == 'exact_rcut':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[5.0, 5.0, 5.0], [8.0, 5.0, 5.0], [5.0, 7.0, 5.0], [15.0, 15.0, 15.0]])
    elif mode == 'near_rcut':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([[5.0, 5.0, 5.0], [9.9995, 5.0, 5.0], [5.0, 5.0, 0.5], [15.0, 15.0, 15.0]])
    elif mode == 'critical_cell':
        box[0] = _diag(6.0, 6.0, 6.0)
        pos[0] = np.array([
            [0.3, 3.0, 3.0], [5.7, 3.0, 3.0], [3.0, 0.3, 3.0],
            [3.0, 5.7, 3.0], [3.0, 3.0, 0.3], [3.0, 3.0, 5.7],
        ])
        cell = _six_cell()
        box[1] = cell
        frac = np.array([
            [0.05, 0.3, 0.3], [0.95, 0.3, 0.3], [0.05, 0.75, 0.3],
            [0.05, 0.3, 0.75], [0.5, 0.5, 0.5], [0.05, 0.05, 0.05],
        ])
        pos[1] = frac @ cell
    elif mode == 'half_frac':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([
            [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0], [10.0, 10.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.6, 0.0],
        ])
    elif mode == 'tie':
        box[:] = _diag(20.0, 20.0, 20.0)
        pos[0] = np.array([
            [10.0, 10.0, 10.0], [2.0, 2.0, 2.0], [5.0, 2.0, 15.0], [15.0, 5.0, 2.0], [2.0, 15.0, 5.0],
            [12.0, 10.0, 10.0], [17.0, 17.0, 17.0], [3.0, 17.0, 3.0], [17.0, 3.0, 17.0], [10.0, 12.0, 10.0],
        ])
    elif mode == 'unaligned':
        box[:] = _diag(10.0, 10.0, 10.0)
        pos[0] = np.array([
            [5.0, 5.0, 5.0], [7.1, 5.0, 5.0], [5.0, 7.4, 5.0], [2.3, 5.0, 5.0],
            [5.0, 5.0, 2.5], [8.6, 8.6, 5.0], [1.4, 1.4, 5.0],
        ])
    else:
        raise ValueError(mode)


def build_case(cid):
    case = CASES[int(cid) - 1]
    params = case['params']
    rng = np.random.default_rng(case['seed'])
    batch_size = int(params['B'])
    num_atoms = int(params['N'])
    k_cap = int(params['K'])
    r_cut = float(params['r_cut'])
    mode = params['mode']
    pos = np.zeros((batch_size, num_atoms, 3), dtype=np.float64)
    box = np.zeros((batch_size, 3, 3), dtype=np.float64)
    if mode in ('basic_orthogonal', 'triclinic', 'large_coord', 'perf'):
        _fill_basic_or_grid(mode, rng, batch_size, num_atoms, pos, box)
    elif mode in ('single_atom', 'isolated', 'three_neighbors', 'full_slots', 'truncate'):
        _fill_special_modes(mode, num_atoms, pos, box)
    else:
        _fill_boundary_modes(mode, pos, box)
    return ({'pos': pos.astype(np.float32), 'box': box.astype(np.float32)}, {'r_cut': r_cut, 'K': k_cap})


def _build_offsets():
    offsets = [(0, 0, 0)]
    for ox, oy, oz in itertools.product((-1, 0, 1), repeat=3):
        if (ox, oy, oz) != (0, 0, 0):
            offsets.append((ox, oy, oz))
    return offsets


_ALL27 = _build_offsets()


def _collect_batch_pairs(frac_b, lat_b, inv_b, num_atoms, r_cut):
    heights = 1.0 / np.linalg.norm(inv_b, axis=0)
    grid_n = np.maximum(1, np.floor(heights / r_cut).astype(np.int64))
    cell_xyz = np.floor(frac_b * grid_n).astype(np.int64) % grid_n
    cell_id = (cell_xyz[:, 0] * grid_n[1] + cell_xyz[:, 1]) * grid_n[2] + cell_xyz[:, 2]
    order = np.argsort(cell_id, kind='stable')
    cid_sorted = cell_id[order]
    atom_ids = np.arange(num_atoms)
    i_parts, j_parts, d_parts = [], [], []
    for ox, oy, oz in _ALL27:
        nx, ny, nz = cell_xyz[:, 0] + ox, cell_xyz[:, 1] + oy, cell_xyz[:, 2] + oz
        tx, ty, tz = nx % grid_n[0], ny % grid_n[1], nz % grid_n[2]
        tgt = (tx * grid_n[1] + ty) * grid_n[2] + tz
        lo = np.searchsorted(cid_sorted, tgt, side='left')
        hi = np.searchsorted(cid_sorted, tgt, side='right')
        cnt = hi - lo
        pair_count = int(cnt.sum())
        if pair_count == 0:
            continue
        starts = np.cumsum(cnt) - cnt
        ii = np.repeat(atom_ids, cnt)
        jj = order[np.repeat(lo - starts, cnt) + np.arange(pair_count)]
        shift = np.stack([(nx - tx) // grid_n[0], (ny - ty) // grid_n[1], (nz - tz) // grid_n[2]], axis=-1)
        diff_f = frac_b[ii] - frac_b[jj] + shift[ii]
        diff_f -= np.round(diff_f)
        dist_sq = ((diff_f @ lat_b) ** 2).sum(-1)
        keep = (dist_sq < r_cut * r_cut) & (ii != jj)
        if keep.any():
            i_parts.append(ii[keep])
            j_parts.append(jj[keep])
            d_parts.append(np.sqrt(dist_sq[keep]))
    return grid_n, i_parts, j_parts, d_parts


def neighbor_list(pos, box, r_cut, k_cap):
    pos64 = np.asarray(pos, dtype=np.float64)
    box64 = np.asarray(box, dtype=np.float64)
    batch_size, num_atoms, _ = pos64.shape
    inv = np.linalg.inv(box64)
    frac = pos64 @ inv
    idx = np.full((batch_size, num_atoms, k_cap), -1, np.int32)
    dist = np.full((batch_size, num_atoms, k_cap), np.inf, np.float32)
    num = np.zeros((batch_size, num_atoms), np.int32)
    atom_ids = np.arange(num_atoms)
    for batch_idx in range(batch_size):
        grid_n, i_parts, j_parts, d_parts = _collect_batch_pairs(
            frac[batch_idx], box64[batch_idx], inv[batch_idx], num_atoms, r_cut
        )
        if not i_parts:
            continue
        src_i = np.concatenate(i_parts)
        dst_j = np.concatenate(j_parts)
        dists = np.concatenate(d_parts)
        if grid_n.min() <= 2:
            key = src_i.astype(np.int64) * num_atoms + dst_j
            _, uniq = np.unique(key, return_index=True)
            src_i, dst_j, dists = src_i[uniq], dst_j[uniq], dists[uniq]
        dists_f32 = dists.astype(np.float32)
        order = np.lexsort((dst_j, dists_f32, src_i))
        src_i, dst_j, dists_f32 = src_i[order], dst_j[order], dists_f32[order]
        start = np.searchsorted(src_i, atom_ids, side='left')
        stop = np.searchsorted(src_i, atom_ids, side='right')
        take = np.minimum(stop - start, k_cap)
        rows = np.repeat(atom_ids, take)
        cols = np.arange(int(take.sum())) - np.repeat(np.cumsum(take) - take, take)
        pick = np.repeat(start, take) + cols
        idx[batch_idx][rows, cols] = dst_j[pick]
        dist[batch_idx][rows, cols] = dists_f32[pick]
        num[batch_idx] = take
    return (idx, dist, num)


def run(cid):
    inputs, attrs = build_case(cid)
    idx, dist, num = neighbor_list(inputs['pos'], inputs['box'], attrs['r_cut'], attrs['K'])
    return {'idx': idx, 'dist': dist, 'num': num}


def _selftest():
    for case in CASES:
        cid = case['id']
        params = case['params']
        batch_size, num_atoms, k_cap = int(params['B']), int(params['N']), int(params['K'])
        t0 = time.perf_counter()
        inputs, attrs = build_case(cid)
        t_build = (time.perf_counter() - t0) * 1000.0
        pos, box = inputs['pos'], inputs['box']
        _check_expect(pos.shape == (batch_size, num_atoms, 3) and pos.dtype == np.float32, (cid, pos.shape))
        _check_expect(box.shape == (batch_size, 3, 3) and box.dtype == np.float32, (cid, box.shape))
        scale = 'pos%s box%s r_cut=%g K=%d slots=%d' % (
            pos.shape, box.shape, attrs['r_cut'], k_cap, batch_size * num_atoms * k_cap
        )
        if params['mode'] == 'perf':
            LOGGER.info('[%s] %s | %s | build %.1f ms | perf skip', cid, case['name'], scale, t_build)
            continue
        t0 = time.perf_counter()
        out = run(cid)
        t_run = (time.perf_counter() - t0) * 1000.0
        _check_expect(out['idx'].shape == (batch_size, num_atoms, k_cap) and out['idx'].dtype == np.int32, cid)
        _check_expect(out['dist'].shape == (batch_size, num_atoms, k_cap) and out['dist'].dtype == np.float32, cid)
        _check_expect(out['num'].shape == (batch_size, num_atoms) and out['num'].dtype == np.int32, cid)
        LOGGER.info('[%s] %s | %s | build %.1f ms | ref %.1f ms', cid, case['name'], scale, t_build, t_run)
    return 0


def impl(pos, box, r_cut, k_cap):
    return neighbor_list(pos, box, r_cut, k_cap)

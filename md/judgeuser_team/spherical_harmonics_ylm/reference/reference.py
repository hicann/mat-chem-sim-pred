# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import logging
import time
import numpy as np

LOGGER = logging.getLogger(__name__)

CASES = [
    {'id': '01', 'name': 'lmax=0，K=1（常量输出）', 'dtype': 'float32', 'seed': 0,
     'params': {'B': 1, 'N': 1, 'K': 1, 'lmax': 0, 'mode': 'random'}},
    {'id': '02', 'name': 'lmax=1，K=8（基础）', 'dtype': 'float32', 'seed': 1,
     'params': {'B': 2, 'N': 16, 'K': 8, 'lmax': 1, 'mode': 'random'}},
    {'id': '03', 'name': 'lmax=1，轴向方向 (0,0,1)', 'dtype': 'float32', 'seed': 2,
     'params': {'B': 1, 'N': 1, 'K': 1, 'lmax': 1, 'mode': 'axis_z'}},
    {'id': '04', 'name': 'lmax=1，轴向方向 (1,0,0)', 'dtype': 'float32', 'seed': 3,
     'params': {'B': 1, 'N': 1, 'K': 1, 'lmax': 1, 'mode': 'axis_x'}},
    {'id': '05', 'name': 'lmax=4（25 个分量），K=64', 'dtype': 'float32', 'seed': 4,
     'params': {'B': 4, 'N': 64, 'K': 64, 'lmax': 4, 'mode': 'random'}},
    {'id': '06', 'name': 'lmax=3，通道顺序校验', 'dtype': 'float32', 'seed': 5,
     'params': {'B': 1, 'N': 2, 'K': 1, 'lmax': 3, 'mode': 'channel_order'}},
    {'id': '07', 'name': 'lmax=2，正负 m 对称性（φ=π/2）', 'dtype': 'float32', 'seed': 6,
     'params': {'B': 1, 'N': 8, 'K': 1, 'lmax': 2, 'mode': 'phi_half_pi'}},
    {'id': '08', 'name': 'lmax=3，极点 (0,0,±1)', 'dtype': 'float32', 'seed': 7,
     'params': {'B': 1, 'N': 2, 'K': 1, 'lmax': 3, 'mode': 'pole'}},
    {'id': '09', 'name': '近极点 x,y 量级 1e-8', 'dtype': 'float32', 'seed': 8,
     'params': {'B': 1, 'N': 4, 'K': 1, 'lmax': 3, 'mode': 'near_pole'}},
    {'id': '10', 'name': '确定性求积节点 lmax=4', 'dtype': 'float32', 'seed': 9,
     'params': {'B': 1, 'N': 45, 'K': 1, 'lmax': 4, 'mode': 'quadrature'}},
    {'id': '11', 'name': '非对齐 K=13', 'dtype': 'float32', 'seed': 10,
     'params': {'B': 3, 'N': 7, 'K': 13, 'lmax': 3, 'mode': 'random'}},
    {'id': '12', 'name': '单位化边界 ‖dir‖−1 = 1e-6', 'dtype': 'float32', 'seed': 11,
     'params': {'B': 1, 'N': 8, 'K': 1, 'lmax': 1, 'mode': 'unit_boundary'}},
    {'id': '13', 'name': '高维 B=8, N=4096, K=64, lmax=3（性能用例）', 'dtype': 'float32', 'seed': 12,
     'params': {'B': 8, 'N': 4096, 'K': 64, 'lmax': 3, 'mode': 'random'}},
    {'id': '14', 'name': 'lmax=3，平方和恒等式', 'dtype': 'float32', 'seed': 13,
     'params': {'B': 1, 'N': 16, 'K': 1, 'lmax': 3, 'mode': 'random'}},
    {'id': '15', 'name': 'lmax=4，满规模 B=4, N=2048, K=64', 'dtype': 'float32', 'seed': 14,
     'params': {'B': 4, 'N': 2048, 'K': 64, 'lmax': 4, 'mode': 'random'}},
]


def _check_expect(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _random_unit(rng, shape):
    vec = rng.normal(0.0, 1.0, shape)
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec


def _fixed(dirs, batch_sz, num_pts, num_nbrs):
    arr = np.asarray(dirs, dtype=np.float64).reshape(num_pts, num_nbrs, 3)
    return np.tile(arr, (batch_sz, 1, 1, 1))


def _build_quadrature_dirs(lmax):
    z_vals, _ = np.polynomial.legendre.leggauss(lmax + 1)
    nphi = 2 * lmax + 1
    phis = 2.0 * np.pi * np.arange(nphi, dtype=np.float64) / nphi
    dirs = []
    for z_val in z_vals:
        rad = np.sqrt(max(0.0, 1.0 - z_val * z_val))
        for phi in phis:
            dirs.append([rad * np.cos(phi), rad * np.sin(phi), z_val])
    return dirs


def _build_unit_boundary_dirs(rng, num_pts):
    rest = _random_unit(rng, (num_pts - 1, 1, 3))[:, 0, :]
    sgn = np.where(np.arange(num_pts - 1) % 2 == 0, 1.0, -1.0)
    tgt = 1.0 + sgn * 9e-07
    rest32 = (rest * tgt[:, None]).astype(np.float32)
    for _ in range(4):
        nrm = np.sqrt((rest32.astype(np.float64) ** 2).sum(-1))
        if np.abs(nrm - 1.0).max() <= 1e-06:
            break
        rest32 = (rest32.astype(np.float64) * (tgt / nrm)[:, None]).astype(np.float32)
    return np.vstack([np.array([[0.8, 0.6, 0.0]]), rest32.astype(np.float64)])


def _build_mode_dirs(mode, rng, batch_sz, num_pts, num_nbrs, lmax):
    static_modes = {
        'axis_z': [[0.0, 0.0, 1.0]],
        'axis_x': [[1.0, 0.0, 0.0]],
        'channel_order': [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
        'pole': [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        'near_pole': [[1e-8, 0.0, 1.0], [0.0, 1e-8, 1.0], [1e-8, 1e-8, -1.0], [-1e-8, 0.0, -1.0]],
    }
    if mode == 'random':
        return _random_unit(rng, (batch_sz, num_pts, num_nbrs, 3))
    if mode in static_modes:
        return _fixed(static_modes[mode], batch_sz, num_pts, num_nbrs)
    if mode == 'phi_half_pi':
        th = (np.arange(num_pts, dtype=np.float64) + 1.0) * np.pi / (num_pts + 1.0)
        return _fixed(np.stack([np.zeros(num_pts), np.sin(th), np.cos(th)], axis=1), batch_sz, num_pts, num_nbrs)
    if mode == 'quadrature':
        return _fixed(_build_quadrature_dirs(lmax), batch_sz, num_pts, num_nbrs)
    if mode == 'unit_boundary':
        return _fixed(_build_unit_boundary_dirs(rng, num_pts), batch_sz, num_pts, num_nbrs)
    raise ValueError(mode)


def build_case(cid):
    case = CASES[int(cid) - 1]
    params = case['params']
    rng = np.random.default_rng(case['seed'])
    batch_sz, num_pts, num_nbrs = int(params['B']), int(params['N']), int(params['K'])
    lmax = int(params['lmax'])
    dirs = _build_mode_dirs(params['mode'], rng, batch_sz, num_pts, num_nbrs, lmax)
    return ({'direction': np.asarray(dirs, dtype=np.float32)}, {'lmax': lmax})


def _factln(num):
    out = 0.0
    for idx in range(1, num + 1):
        out += np.log(float(idx))
    return out


def _legendre_no_cs(deg, ord_m, z_val):
    z_arr = np.asarray(z_val, dtype=np.float64)
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - z_arr * z_arr))
    pmm = np.ones_like(z_arr)
    for idx in range(1, ord_m + 1):
        pmm = pmm * (2 * idx - 1) * somx2
    if deg == ord_m:
        return pmm
    pm1m = z_arr * (2 * ord_m + 1) * pmm
    if deg == ord_m + 1:
        return pm1m
    pll = pmm
    for ll in range(ord_m + 2, deg + 1):
        pll = ((2 * ll - 1) * z_arr * pm1m - (ll + ord_m - 1) * pmm) / (ll - ord_m)
        pmm, pm1m = pm1m, pll
    return pll


def ylm_real(direction, lmax):
    x_val, y_val, z_val = direction[..., 0], direction[..., 1], direction[..., 2]
    rad = np.sqrt(x_val * x_val + y_val * y_val + z_val * z_val)
    z_unit = z_val / rad
    phi = np.arctan2(y_val, x_val)
    out = [np.full_like(z_unit, 0.5 / np.sqrt(np.pi))]
    for deg in range(1, lmax + 1):
        for ord_m in range(-deg, deg + 1):
            abs_m = abs(ord_m)
            poly = _legendre_no_cs(deg, abs_m, z_unit)
            norm = np.sqrt((2 * deg + 1) / (4 * np.pi) * np.exp(_factln(deg - abs_m) - _factln(deg + abs_m)))
            if ord_m == 0:
                out.append(norm * poly)
            elif ord_m > 0:
                out.append(np.sqrt(2) * norm * poly * np.cos(abs_m * phi))
            else:
                out.append(np.sqrt(2) * norm * poly * np.sin(abs_m * phi))
    return np.stack(out, axis=-1).astype(np.float32)


def run(cid):
    inputs, attrs = build_case(cid)
    return {'ylm': ylm_real(inputs['direction'], attrs['lmax'])}


def _selftest():
    for case in CASES:
        cid = case['id']
        params = case['params']
        batch_sz, num_pts, num_nbrs = int(params['B']), int(params['N']), int(params['K'])
        lmax = int(params['lmax'])
        channels = (lmax + 1) ** 2
        t0 = time.perf_counter()
        inputs, _ = build_case(cid)
        t_build = (time.perf_counter() - t0) * 1000.0
        direction = inputs['direction']
        _check_expect(direction.shape == (batch_sz, num_pts, num_nbrs, 3), f"{cid}: {direction.shape}")
        _check_expect(direction.dtype == np.float32, f"{cid}: {direction.dtype}")
        scale = 'direction%s lmax=%d 输出分量=%d' % (direction.shape, lmax, channels)
        if cid == '13':
            LOGGER.info('[%s] %s | %s | 构造 %.1f ms | 性能用例：只构造输入，不执行基准',
                        cid, case['name'], scale, t_build)
            continue
        t0 = time.perf_counter()
        out = run(cid)
        t_run = (time.perf_counter() - t0) * 1000.0
        _check_expect(out['ylm'].shape == (batch_sz, num_pts, num_nbrs, channels), f"{cid}: {out['ylm'].shape}")
        _check_expect(out['ylm'].dtype == np.float32, f"{cid}: {out['ylm'].dtype}")
        LOGGER.info('[%s] %s | %s | 构造 %.1f ms | 基准 %.1f ms', cid, case['name'], scale, t_build, t_run)
    return 0


def impl(direction, lmax):
    return ylm_real(direction, lmax)

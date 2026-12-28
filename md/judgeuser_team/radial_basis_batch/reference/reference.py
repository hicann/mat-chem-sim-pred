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
    {'id': '01', 'name': '常规距离', 'dtype': 'float32', 'seed': 0,
     'params': {'B': 2, 'N': 16, 'K': 8, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '02', 'name': '单基函数', 'dtype': 'float32', 'seed': 1,
     'params': {'B': 1, 'N': 8, 'K': 8, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 1, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '03', 'name': '通道上限', 'dtype': 'float32', 'seed': 2,
     'params': {'B': 2, 'N': 32, 'K': 16, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 16, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '04', 'name': '包络阶数', 'dtype': 'float32', 'seed': 3,
     'params': {'B': 1, 'N': 8, 'K': 8, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 4, 'r_mode': 'uniform'}},
    {'id': '05', 'name': '下界极限', 'dtype': 'float32', 'seed': 4,
     'params': {'B': 1, 'N': 4, 'K': 4, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 2, 'p': 5, 'r_mode': 'r_min'}},
    {'id': '06', 'name': '近极限', 'dtype': 'float32', 'seed': 5,
     'params': {'B': 1, 'N': 4, 'K': 4, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 2, 'p': 5, 'r_mode': 'near_r_min'}},
    {'id': '07', 'name': '钳位分支 r=0.1·r_min', 'dtype': 'float32', 'seed': 6,
     'params': {'B': 1, 'N': 4, 'K': 4, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 2, 'p': 5, 'r_mode': 'clamp'}},
    {'id': '08', 'name': '短路置零', 'dtype': 'float32', 'seed': 7,
     'params': {'B': 1, 'N': 8, 'K': 8, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 5, 'r_mode': 'ge_rc'}},
    {'id': '09', 'name': '空邻居槽位', 'dtype': 'float32', 'seed': 8,
     'params': {'B': 1, 'N': 8, 'K': 8, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 5, 'r_mode': 'empty_slot'}},
    {'id': '10', 'name': '包络连续性', 'dtype': 'float32', 'seed': 9,
     'params': {'B': 1, 'N': 2, 'K': 2, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 5, 'r_mode': 'continuity'}},
    {'id': '11', 'name': '阶数敏感性', 'dtype': 'float32', 'seed': 10,
     'params': {'B': 1, 'N': 4, 'K': 4, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '12', 'name': '半精度路径', 'dtype': 'float16', 'seed': 11,
     'params': {'B': 2, 'N': 16, 'K': 8, 'r_c': 8.0, 'r_min': 0.5, 'N_b': 16, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '13', 'name': '大规模性能', 'dtype': 'float32', 'seed': 12,
     'params': {'B': 2048, 'N': 512, 'K': 32, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 8, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '14', 'name': '非对齐尾块', 'dtype': 'float32', 'seed': 13,
     'params': {'B': 3, 'N': 7, 'K': 13, 'r_c': 5.0, 'r_min': 0.5, 'N_b': 13, 'p': 5, 'r_mode': 'uniform'}},
    {'id': '15', 'name': '参数组合上限', 'dtype': 'float32', 'seed': 14,
     'params': {'B': 1, 'N': 8, 'K': 8, 'r_c': 8.0, 'r_min': 0.5, 'N_b': 16, 'p': 5, 'r_mode': 'uniform'}},
]
PERF_CASES = {'13'}


def _check_expect(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _case(cid):
    for case in CASES:
        if case['id'] == cid:
            return case
    raise KeyError('unknown case id: %s' % cid)


def build_case(cid):
    case = _case(cid)
    pr = case['params']
    rng = np.random.default_rng(case['seed'])
    batch_sz, num_pts, num_nbrs = pr['B'], pr['N'], pr['K']
    r_c, r_min, num_basis, p = pr['r_c'], pr['r_min'], pr['N_b'], pr['p']
    dtype = np.float16 if case['dtype'] == 'float16' else np.float32
    shape = (batch_sz, num_pts, num_nbrs)
    mode = pr['r_mode']
    if mode == 'uniform':
        d = rng.uniform(r_min + 0.05, r_c - 0.05, size=shape)
    elif mode == 'r_min':
        d = np.full(shape, r_min)
    elif mode == 'near_r_min':
        d = np.full(shape, r_min + 1e-07)
    elif mode == 'clamp':
        d = np.full(shape, 0.1 * r_min)
    elif mode == 'ge_rc':
        d = rng.uniform(r_c, r_c * 1.2, size=shape)
    elif mode == 'empty_slot':
        d = np.full(shape, np.inf)
    elif mode == 'continuity':
        flat = np.empty(batch_sz * num_pts * num_nbrs)
        flat[0::2] = r_c - 1e-06
        flat[1::2] = r_c
        d = flat.reshape(shape)
    else:
        raise ValueError('unknown r_mode: %s' % mode)
    idx = np.full(shape, -1) if mode == 'empty_slot' else rng.integers(0, num_pts, size=shape)
    return ({'d': d.astype(dtype), 'idx': idx.astype(np.int32)},
            {'r_c': r_c, 'r_min': r_min, 'N_b': num_basis, 'p': p})


def radial_basis(d, idx, r_c=5.0, r_min=0.5, num_basis=8, p=5, **kwargs):
    num_basis = int(kwargs.get('N_b', num_basis))
    r = np.maximum(d, r_min)
    span = r_c - r_min
    n = np.arange(1, num_basis + 1).reshape(1, 1, 1, num_basis)
    arg = n * np.pi * (r[..., None] - r_min) / span
    x = (r[..., None] - r_min) / span
    den = np.where(x > 0, r[..., None] - r_min, 1.0)
    phi = np.where(x > 0, np.sqrt(2.0 / span) * np.sin(arg) / den, np.sqrt(2.0 / span) * n * np.pi / span)
    env = np.clip(1.0 - r / r_c, 0.0, None) ** p
    out = (phi * env[..., None]).astype(d.dtype)
    out[idx == -1] = 0.0
    out[r >= r_c] = 0.0
    return out


def run(cid):
    inputs, attrs = build_case(cid)
    with np.errstate(invalid='ignore', divide='ignore'):
        rbf = radial_basis(inputs['d'], inputs['idx'], **attrs)
    return {'rbf': rbf}


def _selftest():
    for case in CASES:
        cid = case['id']
        inputs, attrs = build_case(cid)
        d, idx = inputs['d'], inputs['idx']
        batch_sz, num_pts, num_nbrs = d.shape
        want_dtype = np.float16 if case['dtype'] == 'float16' else np.float32
        _check_expect(d.shape == (batch_sz, num_pts, num_nbrs), f"{cid}: {d.shape}")
        _check_expect(idx.shape == (batch_sz, num_pts, num_nbrs), f"{cid}: {idx.shape}")
        _check_expect(d.dtype == want_dtype, f"{cid}: {d.dtype}")
        _check_expect(idx.dtype == np.int32, f"{cid}: {idx.dtype}")
        elements = batch_sz * num_pts * num_nbrs * attrs['N_b']
        head = '[%s] %-8s B=%d N=%d K=%d N_b=%d p=%d r_c=%g r_min=%g 输出元素=%d' % (
            cid, case['name'], batch_sz, num_pts, num_nbrs,
            attrs['N_b'], attrs['p'], attrs['r_c'], attrs['r_min'], elements)
        if cid in PERF_CASES:
            LOGGER.info('%s  （性能用例：只构造输入，不执行基准）', head)
            continue
        t0 = time.perf_counter()
        out = run(cid)['rbf']
        dt = (time.perf_counter() - t0) * 1000.0
        _check_expect(out.shape == (batch_sz, num_pts, num_nbrs, attrs['N_b']), f"{cid}: {out.shape}")
        _check_expect(out.dtype == want_dtype, f"{cid}: {out.dtype}")
        LOGGER.info('%s  用时=%.1f ms', head, dt)
    LOGGER.info('selftest OK：15 条用例构造完成，形状/dtype 与题面 3.6 一致')
    return 0


def impl(d, idx, r_c=5.0, r_min=0.5, num_basis=8, p=5, **kwargs):
    return radial_basis(d, idx, r_c=r_c, r_min=r_min, num_basis=kwargs.get('N_b', num_basis), p=p)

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
    {'id': '01', 'name': '整除：L=8 patch_len=4 stride=4', 'dtype': 'float32', 'seed': 0,
     'params': {'B': 1, 'C': 1, 'L': 8, 'patch_len': 4, 'stride': 4, 'pad': 'zero', 'seq': 'arange'}},
    {'id': '02', 'name': '重叠：L=10 patch_len=4 stride=3', 'dtype': 'float32', 'seed': 1,
     'params': {'B': 2, 'C': 1, 'L': 10, 'patch_len': 4, 'stride': 3, 'pad': 'zero'}},
    {'id': '03', 'name': '尾部丢弃：L=11 patch_len=4 stride=3', 'dtype': 'float32', 'seed': 2,
     'params': {'B': 2, 'C': 1, 'L': 11, 'patch_len': 4, 'stride': 3, 'pad': 'zero'}},
    {'id': '04', 'name': '不重叠：L=64 patch_len=8 stride=8', 'dtype': 'float32', 'seed': 3,
     'params': {'B': 4, 'C': 2, 'L': 64, 'patch_len': 8, 'stride': 8, 'pad': 'zero'}},
    {'id': '05', 'name': '补齐：L=2 patch_len=4 stride=2 pad=last', 'dtype': 'float32', 'seed': 4,
     'params': {'B': 1, 'C': 1, 'L': 2, 'patch_len': 4, 'stride': 2, 'pad': 'last', 'seq': 'arange'}},
    {'id': '06', 'name': '补齐：L=3 patch_len=8 stride=2 pad=zero', 'dtype': 'float32', 'seed': 5,
     'params': {'B': 1, 'C': 1, 'L': 3, 'patch_len': 8, 'stride': 2, 'pad': 'zero'}},
    {'id': '07', 'name': 'stride=1：L=64 patch_len=8，P=57', 'dtype': 'float32', 'seed': 6,
     'params': {'B': 2, 'C': 1, 'L': 64, 'patch_len': 8, 'stride': 1, 'pad': 'zero'}},
    {'id': '08', 'name': '非对称形状：B=3 C=5 L=37 patch_len=6 stride=4', 'dtype': 'float32', 'seed': 7,
     'params': {'B': 3, 'C': 5, 'L': 37, 'patch_len': 6, 'stride': 4, 'pad': 'zero'}},
    {'id': '09', 'name': '极小长度：L=1 patch_len=4 stride=2 pad=last', 'dtype': 'float32', 'seed': 8,
     'params': {'B': 1, 'C': 1, 'L': 1, 'patch_len': 4, 'stride': 2, 'pad': 'last'}},
    {'id': '10', 'name': '输入含 NaN', 'dtype': 'float32', 'seed': 9,
     'params': {'B': 2, 'C': 2, 'L': 16, 'patch_len': 4, 'stride': 4, 'pad': 'zero', 'inject_nan': 2}},
    {'id': '11', 'name': '主力规模（性能）：B=2048 L=336 patch_len=16 stride=8', 'dtype': 'float32', 'seed': 10,
     'params': {'B': 2048, 'C': 8, 'L': 336, 'patch_len': 16, 'stride': 8, 'pad': 'zero', 'perf': True}},
    {'id': '12', 'name': '长序列：L=2048 patch_len=32 stride=16', 'dtype': 'float32', 'seed': 11,
     'params': {'B': 64, 'C': 1, 'L': 2048, 'patch_len': 32, 'stride': 16, 'pad': 'zero'}},
    {'id': '13', 'name': '单块最长：L=512 patch_len=512 stride=512', 'dtype': 'float32', 'seed': 12,
     'params': {'B': 8, 'C': 4, 'L': 512, 'patch_len': 512, 'stride': 512, 'pad': 'zero'}},
    {'id': '14', 'name': 'C 非对齐：C=63 patch_len=8 stride=3', 'dtype': 'float32', 'seed': 13,
     'params': {'B': 5, 'C': 63, 'L': 97, 'patch_len': 8, 'stride': 3, 'pad': 'zero'}},
    {'id': '15', 'name': '单块边界：L=32 patch_len=32 stride=32', 'dtype': 'float32', 'seed': 14,
     'params': {'B': 4, 'C': 2, 'L': 32, 'patch_len': 32, 'stride': 32, 'pad': 'zero'}},
]


def _case(cid):
    for item in CASES:
        if item['id'] == cid:
            return item
    raise KeyError('未知用例编号：%s' % cid)


def build_case(cid):
    case = _case(cid)
    params = case['params']
    dt = np.dtype(case['dtype'])
    rng = np.random.default_rng(case['seed'])
    batch = int(params['B'])
    ch = int(params['C'])
    seq_len = int(params['L'])
    if params.get('seq') == 'arange':
        x = np.arange(batch * ch * seq_len, dtype=dt).reshape(batch, ch, seq_len)
    else:
        x = rng.standard_normal((batch, ch, seq_len), dtype=np.float32).astype(dt)
    for _ in range(int(params.get('inject_nan', 0))):
        bi = int(rng.integers(0, batch))
        ci = int(rng.integers(0, ch))
        li = int(rng.integers(0, seq_len))
        x[bi, ci, li] = np.nan
    attrs = {'patch_len': int(params['patch_len']), 'stride': int(params['stride']), 'pad': params['pad']}
    return ({'x': x}, attrs)


def patch_embed(x, patch_len=16, stride=8, pad='zero'):
    batch, ch, seq_len = x.shape
    if seq_len < patch_len:
        pad_n = patch_len - seq_len
        fill = (np.zeros(x.shape[:-1] + (pad_n,), dtype=x.dtype)
                if pad == 'zero' else np.repeat(x[..., -1:], pad_n, axis=-1))
        xs = np.concatenate([x, fill], axis=-1)
        num_patches = 1
        mask = np.zeros((batch, ch, num_patches), np.int8)
    else:
        xs = x
        num_patches = (seq_len - patch_len) // stride + 1
        mask = np.ones((batch, ch, num_patches), np.int8)
    idx = np.arange(num_patches)[:, None] * stride + np.arange(patch_len)[None, :]
    z = xs[..., idx]
    return (z.astype(np.float32), mask)


def run(cid):
    inputs, attrs = build_case(cid)
    z, pad_mask = patch_embed(inputs['x'], attrs['patch_len'], attrs['stride'], attrs['pad'])
    return {'z': z, 'pad_mask': pad_mask}


def _check_expect(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def selftest():
    for case in CASES:
        cid = case['id']
        t0 = time.perf_counter()
        inputs, attrs = build_case(cid)
        x = inputs['x']
        batch, ch, seq_len = x.shape
        patch_len, stride = attrs['patch_len'], attrs['stride']
        num_patches = 1 if seq_len < patch_len else (seq_len - patch_len) // stride + 1
        if case['params'].get('perf'):
            ms = (time.perf_counter() - t0) * 1000.0
            LOGGER.info('用例 %s %s：性能用例 x=%s，耗时 %.2f ms', cid, case['name'], x.shape, ms)
            continue
        z, pad_mask = patch_embed(x, patch_len, stride, attrs['pad'])
        _check_expect(z.shape == (batch, ch, num_patches, patch_len), (cid, z.shape))
        _check_expect(z.dtype == np.float32, (cid, z.dtype))
        _check_expect(pad_mask.shape == (batch, ch, num_patches), (cid, pad_mask.shape))
        _check_expect(pad_mask.dtype == np.int8, (cid, pad_mask.dtype))
        LOGGER.info('用例 %s %s：x=%s -> z=%s mask=%s，耗时 %.2f ms',
                    cid, case['name'], x.shape, z.shape, pad_mask.shape, (time.perf_counter() - t0) * 1000.0)
    LOGGER.info('selftest 通过：%d 条用例', len(CASES))
    return 0


def impl(x, patch_len, stride, pad):
    return patch_embed(x, patch_len, stride, pad)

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
    {
        'id': '01',
        'name': '常规：N=10 win=4 stride=3',
        'dtype': 'float32',
        'params': {'N': 10, 'C': 1, 'win': 4, 'stride': 3, 'dilation': 1, 'seq': 'arange'},
        'seed': 0,
    },
    {
        'id': '02',
        'name': '恰好整除：N=9 win=3 stride=3',
        'dtype': 'float32',
        'params': {'N': 9, 'C': 1, 'win': 3, 'stride': 3, 'dilation': 1},
        'seed': 1,
    },
    {
        'id': '03',
        'name': '尾部丢弃：N=9 win=4 stride=4',
        'dtype': 'float32',
        'params': {'N': 9, 'C': 1, 'win': 4, 'stride': 4, 'dilation': 1},
        'seed': 2,
    },
    {
        'id': '04',
        'name': '不重叠：win=4 stride=4 N=20',
        'dtype': 'float32',
        'params': {'N': 20, 'C': 2, 'win': 4, 'stride': 4, 'dilation': 1},
        'seed': 3,
    },
    {
        'id': '05',
        'name': '空洞：win=3 stride=2 dilation=4 N=10',
        'dtype': 'float32',
        'params': {'N': 10, 'C': 1, 'win': 3, 'stride': 2, 'dilation': 4, 'seq': 'arange'},
        'seed': 4,
    },
    {
        'id': '06',
        'name': '最大间隔：win=3 stride=1 dilation=3 N=20',
        'dtype': 'float32',
        'params': {'N': 20, 'C': 1, 'win': 3, 'stride': 1, 'dilation': 3},
        'seed': 5,
    },
    {
        'id': '07',
        'name': '下标公式：win=3 stride=4 dilation=2 N=30',
        'dtype': 'float32',
        'params': {'N': 30, 'C': 1, 'win': 3, 'stride': 4, 'dilation': 2},
        'seed': 6,
    },
    {
        'id': '08',
        'name': 'P=0：跨度大于 N',
        'dtype': 'float32',
        'params': {'N': 512, 'C': 1, 'win': 1024, 'stride': 256, 'dilation': 1},
        'seed': 7,
    },
    {
        'id': '09',
        'name': '单元素窗口：win=1 stride=1 N=16',
        'dtype': 'float32',
        'params': {'N': 16, 'C': 1, 'win': 1, 'stride': 1, 'dilation': 1, 'seq': 'arange'},
        'seed': 8,
    },
    {
        'id': '10',
        'name': '输入含 NaN',
        'dtype': 'float32',
        'params': {'N': 32, 'C': 2, 'win': 4, 'stride': 2, 'dilation': 1, 'inject_nan': 2},
        'seed': 9,
    },
    {
        'id': '11',
        'name': '大批量（性能）：N=10⁶ win=1024 stride=256',
        'dtype': 'float32',
        'params': {'N': 1000000, 'C': 1, 'win': 1024, 'stride': 256, 'dilation': 1, 'perf': True},
        'seed': 10,
    },
    {
        'id': '12',
        'name': '非对齐：C=13 win=64 stride=32 N=1000',
        'dtype': 'float32',
        'params': {'N': 1000, 'C': 13, 'win': 64, 'stride': 32, 'dilation': 1},
        'seed': 11,
    },
    {
        'id': '13',
        'name': '窗口上限：win=8192 stride=8192 N=10⁵',
        'dtype': 'float32',
        'params': {'N': 100000, 'C': 1, 'win': 8192, 'stride': 8192, 'dilation': 1},
        'seed': 12,
    },
    {
        'id': '14',
        'name': '稀疏采样：win=8 stride=16 N=1000',
        'dtype': 'float32',
        'params': {'N': 1000, 'C': 1, 'win': 8, 'stride': 16, 'dilation': 1},
        'seed': 13,
    },
    {
        'id': '15',
        'name': '多通道：C=64 win=256 stride=128 N=10⁵',
        'dtype': 'float32',
        'params': {'N': 100000, 'C': 64, 'win': 256, 'stride': 128, 'dilation': 1},
        'seed': 14,
    },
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
    num_rows = int(params['N'])
    num_cols = int(params['C'])
    if params.get('seq') == 'arange':
        x = np.arange(num_rows * num_cols, dtype=dt).reshape(num_rows, num_cols)
    else:
        x = rng.standard_normal((num_rows, num_cols), dtype=np.float32).astype(dt)
    for _ in range(int(params.get('inject_nan', 0))):
        row_idx = int(rng.integers(0, num_rows))
        col_idx = int(rng.integers(0, num_cols))
        x[row_idx, col_idx] = np.nan
    inputs = {'x': x}
    attrs = {
        'win': int(params['win']),
        'stride': int(params['stride']),
        'dilation': int(params['dilation']),
    }
    return (inputs, attrs)


def sliding_window(x, win=1024, stride=256, dilation=1):
    num_rows, num_cols = x.shape
    span = (win - 1) * dilation + 1
    num_windows = (num_rows - span) // stride + 1 if num_rows >= span else 0
    idx = np.arange(num_windows)[:, None] * stride + np.arange(win)[None, :] * dilation
    out = x[idx.reshape(-1), :].reshape(num_windows, win, num_cols)
    return (out.astype(x.dtype), idx.astype(np.int32))


def run(cid):
    inputs, attrs = build_case(cid)
    out, index = sliding_window(inputs['x'], attrs['win'], attrs['stride'], attrs['dilation'])
    return {'out': out, 'index': index}


def _check_expect(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def selftest():
    for case in CASES:
        cid = case['id']
        t0 = time.perf_counter()
        inputs, attrs = build_case(cid)
        x = inputs['x']
        num_rows, num_cols = x.shape
        win = attrs['win']
        stride = attrs['stride']
        dilation = attrs['dilation']
        span = (win - 1) * dilation + 1
        num_windows = (num_rows - span) // stride + 1 if num_rows >= span else 0
        if case['params'].get('perf'):
            ms = (time.perf_counter() - t0) * 1000.0
            LOGGER.info(
                '用例 %s %s：性能用例，x=%s，输入 %.1f MB，out=(%d,%d,%d) 约 %.1f MB，耗时 %.2f ms',
                cid, case['name'], x.shape, x.nbytes / 1e6,
                num_windows, win, num_cols, num_windows * win * num_cols * 4 / 1e6, ms,
            )
            continue
        out, index = sliding_window(x, win, stride, dilation)
        _check_expect(out.shape == (num_windows, win, num_cols), (cid, out.shape))
        _check_expect(out.dtype == np.float32, (cid, out.dtype))
        _check_expect(index.shape == (num_windows, win), (cid, index.shape))
        _check_expect(index.dtype == np.int32, (cid, index.dtype))
        ms = (time.perf_counter() - t0) * 1000.0
        LOGGER.info(
            '用例 %s %s：x=%s -> out=%s index=%s，耗时 %.2f ms',
            cid, case['name'], x.shape, out.shape, index.shape, ms,
        )
    LOGGER.info('selftest 通过：%d 条用例', len(CASES))
    return 0


def impl(x, win, stride, dilation):
    return sliding_window(x, win, stride, dilation)

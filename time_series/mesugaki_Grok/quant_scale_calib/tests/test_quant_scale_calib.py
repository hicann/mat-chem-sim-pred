# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for QuantScaleCalib."""

import numpy as np
import pytest


def _calib_channel_asym(lo: float, hi: float, qmin: int, qmax: int):
    span = float(qmax - qmin)
    if lo > 0.0:
        s, z = hi / span, qmin
    elif hi < 0.0:
        s, z = abs(lo) / span, qmax
    else:
        s = (hi - lo) / span
        z = int(np.round(qmin - lo / s)) if s > 0.0 else qmin
    if s <= 0.0:
        s = 1.0
    return np.float32(s), np.int32(min(max(z, qmin), qmax))


def _calib_channel_sym(
    valid: np.ndarray, lo: float, hi: float, mode: int, qmax: int, percentile: float
):
    if mode == 2:
        p_lo = np.percentile(valid, 100.0 - percentile)
        p_hi = np.percentile(valid, percentile)
        rad = max(abs(float(p_lo)), abs(float(p_hi)))
    else:
        rad = max(abs(lo), abs(hi))
    s = rad / qmax if rad > 0.0 else 1.0
    if mode == 3:
        s = float(np.exp2(np.round(np.log2(s))))
        while s * qmax < rad:
            s *= 2.0
    return np.float32(s), np.int32(0)


def quant_scale_calib_ref(
    x: np.ndarray,
    mode: int = 0,
    qmin: int = -128,
    qmax: int = 127,
    percentile: float = 99.99,
):
    x = np.asarray(x, dtype=np.float32)
    channels = x.shape[-1]
    flat = x.reshape(-1, channels)
    scale = np.ones(channels, dtype=np.float32)
    zp = np.zeros(channels, dtype=np.int32)
    q = np.zeros(x.shape, dtype=np.int8)
    for c in range(channels):
        v = flat[:, c]
        v = v[~np.isnan(v)]
        if v.size == 0:
            continue
        lo, hi = float(np.min(v)), float(np.max(v))
        if mode == 1:
            scale[c], zp[c] = _calib_channel_asym(lo, hi, qmin, qmax)
        else:
            scale[c], zp[c] = _calib_channel_sym(v, lo, hi, mode, qmax, percentile)
        code = np.clip(np.round(x[..., c] / scale[c]) + zp[c], qmin, qmax)
        q[..., c] = np.nan_to_num(code, nan=0.0).astype(np.int8)
    return scale, zp, q


def test_nan_and_round_half_to_even_and_zero_channel():
    x = np.array(
        [
            [0.05, np.nan, 0.0],
            [0.15, np.nan, 0.0],
            [0.25, np.nan, 0.0],
            [12.7, np.nan, 0.0],
        ],
        dtype=np.float32,
    )
    scale, zp, q = quant_scale_calib_ref(x, mode=0, qmin=-128, qmax=127)
    assert np.isclose(scale[0], 0.1, rtol=1e-6)
    assert q[:, 0].tolist() == [0, 2, 2, 127]
    assert scale[1] == 1.0 and zp[1] == 0 and np.all(q[:, 1] == 0)
    assert scale[2] == 1.0 and zp[2] == 0 and np.all(q[:, 2] == 0)


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_all_four_modes_and_dequant_bound(mode: int):
    rng = np.random.default_rng(100 + mode)
    x = rng.normal(loc=0.5, scale=2.0, size=(64, 4)).astype(np.float32)
    x[3, 1] = np.nan
    scale, zp, q = quant_scale_calib_ref(
        x, mode=mode, qmin=-128, qmax=127, percentile=98.0
    )
    assert np.all(scale > 0.0) and np.all(np.isfinite(scale))
    assert np.all((q >= -128) & (q <= 127))
    assert q[3, 1] == 0
    if mode != 1:
        assert np.all(zp == 0)
    if mode != 2:
        valid = ~np.isnan(x)
        x_hat = (q.astype(np.float32) - zp.astype(np.float32)) * scale
        rel = np.linalg.norm(x_hat[valid] - x[valid]) / np.linalg.norm(x[valid])
        assert rel <= 2e-2

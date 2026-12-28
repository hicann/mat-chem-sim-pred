# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def _qs_calib_asym(lo, hi, span, qmin, qmax):
    if lo > 0.0:
        sc = hi / span
        zval = qmin
    elif hi < 0.0:
        sc = abs(lo) / span
        zval = qmax
    else:
        sc = (hi - lo) / span
        zval = int(np.round(qmin - lo / sc)) if sc > 0.0 else qmin
    if sc <= 0.0:
        sc = 1.0
    return np.float32(sc), np.int32(min(max(zval, qmin), qmax))


def _qs_calib_sym(valid, lo, hi, mode, qmax, percentile):
    if mode == 2:
        p_lo = float(np.percentile(valid, 100.0 - percentile))
        p_hi = float(np.percentile(valid, percentile))
        rad = max(abs(p_lo), abs(p_hi))
    else:
        rad = max(abs(lo), abs(hi))
    sc = (rad / float(qmax)) if rad > 0.0 else 1.0
    if mode == 3:
        sc = float(np.exp2(np.round(np.log2(sc))))
        while sc * qmax < rad:
            sc *= 2.0
    return np.float32(sc), np.int32(0)


def qs_ref_calib(x, mode=0, qmin=-128, qmax=127, percentile=99.99):
    arr = np.asarray(x, dtype=np.float32)
    channels = arr.shape[-1]
    flat = arr.reshape(-1, channels)
    scale = np.ones(channels, dtype=np.float32)
    zp = np.zeros(channels, dtype=np.int32)
    q = np.zeros(arr.shape, dtype=np.int8)
    span = float(qmax - qmin)
    for c in range(channels):
        col = flat[:, c]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            continue
        lo = float(np.min(valid))
        hi = float(np.max(valid))
        if mode == 1:
            scale[c], zp[c] = _qs_calib_asym(lo, hi, span, qmin, qmax)
        else:
            scale[c], zp[c] = _qs_calib_sym(valid, lo, hi, mode, qmax, percentile)
        x32 = arr[..., c].astype(np.float32)
        code = np.clip(np.round(x32 / scale[c]) + zp[c], qmin, qmax)
        q[..., c] = np.nan_to_num(code, nan=0.0).astype(np.int8)
    return scale, zp, q


def test_mode0_basic_and_layout_invariance():
    rng = np.random.default_rng(101)
    base = rng.standard_normal(128, dtype=np.float32)
    xa = base.reshape(8, 2, 8).copy()
    xb = base.reshape(4, 4, 8).copy()
    sa, za, qa = qs_ref_calib(xa, mode=0, qmin=-128, qmax=127)
    sb, zb, qb = qs_ref_calib(xb, mode=0, qmin=-128, qmax=127)
    assert sa.shape == (8,)
    assert za.dtype == np.int32
    assert qa.dtype == np.int8
    np.testing.assert_array_equal(sa, sb)
    np.testing.assert_array_equal(za, zb)
    np.testing.assert_array_equal(qa.reshape(-1), qb.reshape(-1))
    assert np.all(za == 0)


def test_mode1_asymmetric_positive_negative_and_zp_clamp():
    rng = np.random.default_rng(102)
    x_pos = np.abs(rng.normal(2.0, 0.5, size=(16, 4))).astype(np.float32)
    sp, zp_p, qp = qs_ref_calib(x_pos, mode=1, qmin=-128, qmax=127)
    assert np.all(sp > 0.0)
    assert np.all(zp_p == -128)
    assert np.all(qp >= -128)
    assert np.all(qp <= 127)

    x_neg = (-np.abs(rng.normal(2.0, 0.5, size=(16, 4)))).astype(np.float32)
    sn, zp_n, qn = qs_ref_calib(x_neg, mode=1, qmin=-8, qmax=7)
    assert np.all(sn > 0.0)
    assert np.all(zp_n == 7)
    assert np.all(qn >= -8)
    assert np.all(qn <= 7)


def test_nan_and_all_nan_channels():
    rng = np.random.default_rng(103)
    x = rng.standard_normal((32, 4)).astype(np.float32)
    x[0, 0] = np.nan
    x[5, 1] = np.nan
    x[:, 2] = np.nan
    scale, zp, q = qs_ref_calib(x, mode=1, qmin=-128, qmax=127)
    assert scale[2] == 1.0
    assert zp[2] == 0
    assert np.all(q[:, 2] == 0)
    assert q[0, 0] == 0
    assert q[5, 1] == 0


def test_mode2_percentile_clipping():
    rng = np.random.default_rng(104)
    x = rng.standard_normal((512, 4)).astype(np.float32)
    x[0, 0] = 50.0
    x[1, 0] = -50.0
    s_pct, z_pct, q_pct = qs_ref_calib(x, mode=2, qmin=-128, qmax=127, percentile=99.5)
    s_sym, _, _ = qs_ref_calib(x, mode=0, qmin=-128, qmax=127)
    assert np.all(z_pct == 0)
    assert s_pct[0] < s_sym[0]
    assert q_pct[0, 0] == 127
    assert q_pct[1, 0] == -128


def test_mode3_power_of_two_scale():
    rng = np.random.default_rng(105)
    x = rng.standard_normal((64, 16)).astype(np.float32) * 3.0
    scale, zp, q = qs_ref_calib(x, mode=3, qmin=-128, qmax=127)
    assert np.all(zp == 0)
    log2_s = np.log2(scale.astype(np.float64))
    np.testing.assert_allclose(log2_s, np.round(log2_s), atol=1e-6)
    absmax = np.max(np.abs(x), axis=0)
    assert np.all(scale * 127.0 >= absmax - 1e-5)
    assert q.shape == x.shape


def test_const_tiny_zero_tie_and_saturation():
    x_const = np.full((16, 2), 2.5, dtype=np.float32)
    x_const[:, 1] = 0.0
    s_c, z_c, q_c = qs_ref_calib(x_const, mode=1, qmin=-128, qmax=127)
    assert s_c[0] > 0.0
    assert s_c[1] == 1.0
    assert z_c[1] == -128
    assert np.all(q_c[:, 1] == -128)

    x_tie = np.array([[12.7], [0.05], [0.15], [0.25]], dtype=np.float32)
    s_t, z_t, q_t = qs_ref_calib(x_tie, mode=0, qmin=-128, qmax=127)
    np.testing.assert_allclose(s_t[0], 0.1, rtol=1e-5)
    assert z_t[0] == 0
    np.testing.assert_array_equal(q_t[:, 0], np.array([127, 0, 2, 2], dtype=np.int8))

    x_sat = np.zeros((16, 1), dtype=np.float32)
    x_sat[0, 0] = 1e6
    x_sat[1, 0] = -1e6
    s_s, _, q_s = qs_ref_calib(x_sat, mode=0, qmin=-128, qmax=127)
    assert s_s[0] > 0.0
    assert q_s[0, 0] == 127
    assert q_s[1, 0] == -127


def test_multi_mode_and_wide_channels():
    for mode in (0, 1, 2, 3):
        rng = np.random.default_rng(200 + mode)
        x = rng.standard_normal((32, 128)).astype(np.float32)
        scale, zp, q = qs_ref_calib(x, mode=mode, qmin=-128, qmax=127, percentile=99.0)
        assert scale.shape == (128,)
        assert zp.shape == (128,)
        assert q.shape == (32, 128)
        assert np.all(np.isfinite(scale))
        assert np.all(scale > 0.0)


if __name__ == "__main__":
    test_mode0_basic_and_layout_invariance()
    test_mode1_asymmetric_positive_negative_and_zp_clamp()
    test_nan_and_all_nan_channels()
    test_mode2_percentile_clipping()
    test_mode3_power_of_two_scale()
    test_const_tiny_zero_tie_and_saturation()
    test_multi_mode_and_wide_channels()

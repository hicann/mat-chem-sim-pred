# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
from reference import quant_scale_calib_ref


def test_examples_mode0_mode1_mode3():
    x1 = np.array([[-2.0], [0.0], [2.0]], dtype=np.float32)
    s0, z0, q0 = quant_scale_calib_ref(x1, mode=0)
    np.testing.assert_allclose(s0, [2.0 / 127.0], rtol=1e-6)
    np.testing.assert_array_equal(z0, [0])
    np.testing.assert_array_equal(q0[:, 0], [-127, 0, 127])

    x2 = np.array([[-2.0], [0.0], [3.0]], dtype=np.float32)
    s1, z1, q1 = quant_scale_calib_ref(x2, mode=1)
    np.testing.assert_allclose(s1, [5.0 / 255.0], rtol=1e-6)
    np.testing.assert_array_equal(z1, [-26])
    np.testing.assert_array_equal(q1[:, 0], [-128, -26, 127])

    s3, z3, q3 = quant_scale_calib_ref(x1, mode=3)
    np.testing.assert_allclose(s3, [0.03125], rtol=1e-6)
    np.testing.assert_array_equal(z3, [0])
    np.testing.assert_array_equal(q3[:, 0], [-64, 0, 64])


def test_round_half_to_even_and_nan_rules():
    x_tie = np.array([[12.7], [0.05], [0.15], [0.25]], dtype=np.float32)
    s, z, q = quant_scale_calib_ref(x_tie, mode=0)
    np.testing.assert_allclose(s, [0.1], rtol=1e-6)
    np.testing.assert_array_equal(z, [0])
    np.testing.assert_array_equal(q[:, 0], [127, 0, 2, 2])

    x_nan = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]], dtype=np.float32)
    sn, zn, qn = quant_scale_calib_ref(x_nan, mode=1)
    assert sn[1] == 1.0 and zn[1] == 0
    np.testing.assert_array_equal(qn[:, 1], [0, 0, 0])


def test_mode1_sign_branches_and_mode2_percentile():
    rng = np.random.default_rng(0)
    x_pos = np.abs(rng.normal(2.0, 0.5, size=(32, 2))).astype(np.float32) + 0.1
    _, zp_pos, _ = quant_scale_calib_ref(x_pos, mode=1, qmin=-128, qmax=127)
    np.testing.assert_array_equal(zp_pos, [-128, -128])

    x_neg = -x_pos
    _, zp_neg, _ = quant_scale_calib_ref(x_neg, mode=1, qmin=-8, qmax=7)
    np.testing.assert_array_equal(zp_neg, [7, 7])

    x_pct = rng.normal(size=(2000, 1)).astype(np.float32)
    x_pct[0, 0] = -12.0
    s_ext, _, _ = quant_scale_calib_ref(x_pct, mode=0)
    s_pct, z_pct, q_pct = quant_scale_calib_ref(x_pct, mode=2, percentile=99.5)
    assert float(s_pct[0]) < float(s_ext[0])
    assert int(z_pct[0]) == 0
    assert int(q_pct[0, 0]) == -128


def test_flatten_order_invariance_and_invalid_rejected():
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((8, 2, 6)).astype(np.float32)
    s_a, z_a, _ = quant_scale_calib_ref(raw, mode=0)
    s_b, z_b, _ = quant_scale_calib_ref(raw.reshape(4, 4, 6), mode=0)
    np.testing.assert_array_equal(s_a, s_b)
    np.testing.assert_array_equal(z_a, z_b)

    with pytest.raises(ValueError, match="mode"):
        quant_scale_calib_ref(raw, mode=4)
    with pytest.raises(ValueError, match="percentile"):
        quant_scale_calib_ref(raw, mode=2, percentile=100.0)
    with pytest.raises(ValueError, match="bounds"):
        quant_scale_calib_ref(raw, mode=0, qmin=-128, qmax=0)

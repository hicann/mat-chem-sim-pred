# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Standalone reference tests for time_series/七七饱/revin_norm."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF_PATH = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_SPEC = importlib.util.spec_from_file_location("revin_norm_reference", _REF_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
revin_norm_ref = _MOD.revin_norm_ref


def test_basic_hand_calc() -> None:
    x = np.array([[[1.0], [3.0]]], dtype=np.float32)
    y, mean, std = revin_norm_ref(x, eps=1e-5, affine=False)
    np.testing.assert_allclose(mean, np.array([[2.0]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(std, np.array([[1.0]], dtype=np.float32), atol=1e-6)
    expected = np.array([[[-1.0 / 1.00001], [1.0 / 1.00001]]], dtype=np.float32)
    np.testing.assert_allclose(y, expected, atol=1e-6)


def test_constant_and_len1_zero_std_guard() -> None:
    x_const = np.full((2, 3, 2), 2.0, dtype=np.float32)
    y, mean, std = revin_norm_ref(x_const)
    np.testing.assert_array_equal(y, np.zeros_like(x_const))
    np.testing.assert_array_equal(mean, np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_array_equal(std, np.zeros((2, 2), dtype=np.float32))

    x_len1 = np.arange(1, 25, dtype=np.float32).reshape(8, 1, 3)
    y1, m1, s1 = revin_norm_ref(x_len1)
    np.testing.assert_array_equal(y1, np.zeros_like(x_len1))
    np.testing.assert_array_equal(m1, x_len1[:, 0, :])
    np.testing.assert_array_equal(s1, np.zeros((8, 3), dtype=np.float32))


def test_nan_propagation_and_all_nan_channel() -> None:
    x = np.array([[[1.0, 2.0], [np.nan, 4.0], [3.0, 6.0]]], dtype=np.float32)
    y, mean, std = revin_norm_ref(x, eps=1e-5)
    assert np.isnan(y[0, 1, 0])
    np.testing.assert_allclose(mean[0, 0], 2.0, atol=1e-6)
    np.testing.assert_allclose(std[0, 0], 1.0, atol=1e-6)

    x_all = np.ones((2, 8, 2), dtype=np.float32)
    x_all[:, :, 0] = np.nan
    y_all, m_all, s_all = revin_norm_ref(x_all)
    assert np.all(np.isnan(y_all[:, :, 0]))
    assert np.all(np.isnan(m_all[:, 0]))
    assert np.all(np.isnan(s_all[:, 0]))


def test_roundtrip_and_affine() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 32, 3), dtype=np.float32)
    gamma = np.array([2.0, -1.5, 0.5], dtype=np.float32)
    beta = np.array([1.0, 0.25, -3.0], dtype=np.float32)
    y, mean, std = revin_norm_ref(x, eps=1e-5, affine=True, gamma=gamma, beta=beta)
    recovered = ((y - beta) / gamma) * (std[:, None, :] + np.float32(1e-5)) + mean[
        :, None, :
    ]
    rel_err = np.linalg.norm(recovered - x) / np.linalg.norm(x)
    assert rel_err <= 1e-5


def test_invalid_inputs_raise() -> None:
    x = np.ones((2, 4, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        revin_norm_ref(x, eps=-1e-5)
    with pytest.raises(ValueError):
        revin_norm_ref(x, affine=True)
    with pytest.raises(ValueError):
        revin_norm_ref(x.astype(np.float16))

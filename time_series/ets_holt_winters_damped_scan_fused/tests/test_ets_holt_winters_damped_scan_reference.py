# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU reference & exact closed-form damped-trend seasonal invariance tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "_ref_ets_hw",
    Path(__file__).resolve().parents[1] / "reference" / "reference.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
ets_holt_winters_damped_scan_reference = _MOD.ets_holt_winters_damped_scan_reference


def test_noiseless_damped_seasonal_trajectory_zero_sse():
    t_len, num_c, m, horizon = 72, 11, 12, 24
    l0 = np.linspace(5.0, 15.0, num_c, dtype=np.float32)
    b0 = np.linspace(-0.2, 0.4, num_c, dtype=np.float32)
    s0 = np.sin(np.arange(m, dtype=np.float32)[:, None] * 2.0 * np.pi / m + np.arange(num_c) * 0.2).astype(
        np.float32
    )
    phi = np.full((num_c,), 0.92, dtype=np.float32)
    alpha = np.full((num_c,), 0.25, dtype=np.float32)
    beta = np.full((num_c,), 0.08, dtype=np.float32)
    gamma = np.full((num_c,), 0.15, dtype=np.float32)

    # Generate exact noiseless damped linear + periodic trajectory
    y = np.zeros((t_len, num_c), dtype=np.float32)
    cum_phi = 0.0
    pow_phi = 1.0
    for t in range(t_len):
        pow_phi *= 0.92
        cum_phi += pow_phi
        y[t] = l0 + cum_phi * b0 + s0[t % m]

    fitted, forecast, sse = ets_holt_winters_damped_scan_reference(
        y, l0, b0, s0, alpha, beta, gamma, phi, horizon=horizon
    )
    assert fitted.shape == (t_len, num_c)
    assert forecast.shape == (horizon, num_c)
    assert sse.shape == (num_c,)
    np.testing.assert_allclose(fitted, y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sse, np.zeros((num_c,), dtype=np.float32), atol=1e-6)

    # Forecast must match continuation of noiseless trajectory
    expected_fc = np.zeros((horizon, num_c), dtype=np.float32)
    for h in range(horizon):
        pow_phi *= 0.92
        cum_phi += pow_phi
        expected_fc[h] = l0 + cum_phi * b0 + s0[(t_len + h) % m]
    np.testing.assert_allclose(forecast, expected_fc, rtol=1e-5, atol=1e-5)


def test_alpha_beta_gamma_zero_stays_static_state():
    t_len, num_c, m, horizon = 36, 5, 6, 12
    rng = np.random.default_rng(77)
    y = rng.normal(2.0, 0.5, size=(t_len, num_c)).astype(np.float32)
    l0 = np.ones((num_c,), dtype=np.float32) * 2.0
    b0 = np.zeros((num_c,), dtype=np.float32)
    s0 = np.zeros((m, num_c), dtype=np.float32)
    zeros = np.zeros((num_c,), dtype=np.float32)
    phi = np.ones((num_c,), dtype=np.float32) * 0.9

    fitted, forecast, sse = ets_holt_winters_damped_scan_reference(
        y, l0, b0, s0, zeros, zeros, zeros, phi, horizon=horizon
    )
    np.testing.assert_allclose(fitted, 2.0, atol=1e-6)
    np.testing.assert_allclose(forecast, 2.0, atol=1e-6)
    np.testing.assert_allclose(sse, np.mean((y - 2.0) ** 2, axis=0), rtol=1e-5, atol=1e-5)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        ets_holt_winters_damped_scan_reference(
            np.zeros((16, 4), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            horizon=8,
        )

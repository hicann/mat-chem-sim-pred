# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for ThetaSesDriftScanFused reference semantics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_OP_ROOT = str(Path(__file__).resolve().parents[1])
if _OP_ROOT not in sys.path:
    sys.path.insert(0, _OP_ROOT)

from reference.reference import theta_ses_drift_scan_reference


def test_linear_trend_with_undamped_theta_extrapolates():
    seq_len, channels, horizon = 12, 3, 6
    t = np.arange(seq_len, dtype=np.float32)[:, None]
    y_seq = (1.0 + 0.25 * t) * np.ones((1, channels), dtype=np.float32)
    l_init = np.ones((channels,), dtype=np.float32)
    alpha = np.full((channels,), 0.4, dtype=np.float32)
    slope = np.full((channels,), 0.25, dtype=np.float32)

    fitted, fcst, mse = theta_ses_drift_scan_reference(
        y_seq, l_init, alpha, slope, horizon=horizon, phi_damp=1.0, theta_weight=0.5
    )
    assert np.all(np.diff(fcst, axis=0) > 0.0)
    assert np.all(mse > 0.0) and fitted.shape == (seq_len, channels)


def test_constant_series_zero_error():
    y_seq = np.full((16, 4), 2.5, dtype=np.float32)
    fitted, fcst, mse = theta_ses_drift_scan_reference(
        y_seq,
        np.full((4,), 2.5, dtype=np.float32),
        np.full((4,), 0.3, dtype=np.float32),
        np.zeros((4,), dtype=np.float32),
        horizon=8,
    )
    assert np.allclose(fitted, 2.5, atol=1e-6)
    assert np.allclose(fcst, 2.5, atol=1e-6)
    assert np.allclose(mse, 0.0, atol=1e-6)


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        theta_ses_drift_scan_reference(
            np.zeros((8, 4), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            np.full((4,), 0.2, dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
            horizon=4,
            phi_damp=0.0,
        )

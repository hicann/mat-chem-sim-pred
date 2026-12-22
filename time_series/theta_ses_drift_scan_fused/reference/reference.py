# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reference implementation for ThetaSesDriftScanFused."""

from __future__ import annotations

import numpy as np


def theta_ses_drift_scan_reference(
    y_seq: np.ndarray,
    l_init: np.ndarray,
    alpha: np.ndarray,
    drift_slope: np.ndarray,
    horizon: int = 24,
    phi_damp: float = 0.92,
    theta_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FP64 reference for damped Theta / SES-drift sequential scan and horizon forecast."""
    if y_seq.ndim != 2:
        raise ValueError("y_seq must be 2D [T, C]")
    seq_len, channels = y_seq.shape
    if l_init.shape != (channels,) or alpha.shape != (channels,) or drift_slope.shape != (channels,):
        raise ValueError("1D channel parameter vector shape mismatch")
    if not (1 <= seq_len <= 4096 and 1 <= channels <= 32768 and 1 <= horizon <= 256):
        raise ValueError("dimensions out of supported range")
    if not (0.0 < phi_damp <= 1.0) or not (0.0 <= theta_weight <= 2.0):
        raise ValueError("invalid phi_damp or theta_weight")

    y64 = np.asarray(y_seq, dtype=np.float64)
    level = np.asarray(l_init, dtype=np.float64).copy()
    a64 = np.asarray(alpha, dtype=np.float64)
    slope = np.asarray(drift_slope, dtype=np.float64)

    fitted = np.zeros((seq_len, channels), dtype=np.float64)
    sse = np.zeros((channels,), dtype=np.float64)
    for t in range(seq_len):
        fitted[t] = level
        err = y64[t] - level
        sse += err * err
        level = a64 * y64[t] + (1.0 - a64) * level
    mse = sse / float(seq_len)

    forecast = np.zeros((horizon, channels), dtype=np.float64)
    pow_phi = 1.0
    cum_phi = 0.0
    for h in range(horizon):
        pow_phi *= float(phi_damp)
        cum_phi += pow_phi
        forecast[h] = level + float(theta_weight) * slope * cum_phi

    return fitted.astype(np.float32), forecast.astype(np.float32), mse.astype(np.float32)


def run_reference(
    y_seq: np.ndarray,
    l_init: np.ndarray,
    alpha: np.ndarray,
    drift_slope: np.ndarray,
    horizon: int = 24,
    phi_damp: float = 0.92,
    theta_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return theta_ses_drift_scan_reference(
        y_seq, l_init, alpha, drift_slope, horizon, phi_damp, theta_weight
    )

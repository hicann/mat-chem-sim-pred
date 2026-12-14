# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for BatchedKalmanFilterRolloutFused (NumPy, no NPU).

Matches the linear KF predict/update equations. Optional Tikhonov damp on S
mirrors the AscendC kernel (eps=1e-6). Default damp=True for kernel alignment.
"""

from __future__ import annotations

import numpy as np

EPS_DAMP = 1e-6


def _invert_s(s: np.ndarray, damp: bool) -> np.ndarray:
    dz = s.shape[0]
    if damp:
        s = s + EPS_DAMP * np.eye(dz, dtype=np.float32)
    return np.linalg.solve(s.astype(np.float64), np.eye(dz, dtype=np.float64)).astype(
        np.float32
    )


def _validate_dimensions(z, x0, u, control_matrix):
    if z.ndim != 3:
        raise ValueError("z must be [B,T,Dz]")
    b, t, dz = z.shape
    dx = x0.shape[1]
    if not (1 <= dx <= 4 and 1 <= dz <= 2):
        raise ValueError("Dx must be in 1..4 and Dz in 1..2")
    du = 0 if u is None else u.shape[2]
    if du < 0 or du > 2:
        raise ValueError("Du must be in 0..2")
    if du > 0 and (u is None or control_matrix is None):
        raise ValueError("u and B required when Du>0")

    return b, t, dz, dx, du


def batched_kalman_filter_rollout_fused(
    z: np.ndarray,
    x0: np.ndarray,
    initial_covariance: np.ndarray,
    transition_matrix: np.ndarray,
    observation_matrix: np.ndarray,
    process_noise: np.ndarray,
    measurement_noise: np.ndarray,
    u: np.ndarray | None = None,
    control_matrix: np.ndarray | None = None,
    *,
    damp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    b, t, dz, dx, du = _validate_dimensions(z, x0, u, control_matrix)

    x = x0.astype(np.float32, copy=True)
    covariance = initial_covariance.astype(np.float32, copy=True)
    transition_matrix = transition_matrix.astype(np.float32, copy=False)
    observation_matrix = observation_matrix.astype(np.float32, copy=False)
    process_noise = process_noise.astype(np.float32, copy=False)
    measurement_noise = measurement_noise.astype(np.float32, copy=False)
    if control_matrix is not None:
        control_matrix = control_matrix.astype(np.float32, copy=False)

    x_out = np.empty((b, t, dx), dtype=np.float32)
    covariance_out = np.empty((b, t, dx, dx), dtype=np.float32)

    for ti in range(t):
        zt = z[:, ti, :]
        # predict
        x_pred = x @ transition_matrix.T
        if du > 0:
            x_pred = x_pred + u[:, ti, :] @ control_matrix.T
        covariance_pred = (
            transition_matrix @ covariance @ transition_matrix.T + process_noise
        )
        # innovation
        y = zt - x_pred @ observation_matrix.T
        innovation_covariance = (
            observation_matrix @ covariance_pred @ observation_matrix.T
            + measurement_noise
        )
        cross_covariance = covariance_pred @ observation_matrix.T
        # gain per-batch (S may differ)
        x_new = np.empty_like(x_pred)
        covariance_new = np.empty_like(covariance_pred)
        for bi in range(b):
            innovation_inverse = _invert_s(innovation_covariance[bi], damp=damp)
            gain = cross_covariance[bi] @ innovation_inverse
            x_new[bi] = x_pred[bi] + gain @ y[bi]
            update = np.eye(dx, dtype=np.float32) - gain @ observation_matrix
            noise = measurement_noise + (
                EPS_DAMP * np.eye(dz, dtype=np.float32) if damp else 0.0
            )
            covariance_new[bi] = (
                update @ covariance_pred[bi] @ update.T + gain @ noise @ gain.T
            )
        x, covariance = x_new, covariance_new
        x_out[:, ti, :] = x
        covariance_out[:, ti, :, :] = covariance
    return x_out, covariance_out

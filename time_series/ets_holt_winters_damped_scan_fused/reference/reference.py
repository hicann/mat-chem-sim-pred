# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference for Damped Additive Holt-Winters ETS(A, Ad, A) Scan & Multi-Horizon Forecast."""

from __future__ import annotations

import numpy as np


def ets_holt_winters_damped_scan_reference(
    series_y: np.ndarray,
    init_level: np.ndarray,
    init_trend: np.ndarray,
    init_season: np.ndarray,
    alpha_param: np.ndarray,
    beta_param: np.ndarray,
    gamma_param: np.ndarray,
    phi_param: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if series_y.ndim != 2 or init_season.ndim != 2:
        raise ValueError("series_y [T, C] and init_season [M, C] must be rank-2")
    t_len, num_c = series_y.shape
    season_m, num_c2 = init_season.shape
    if num_c != num_c2 or t_len < 1:
        raise ValueError("Invalid dimensions")
    if season_m < 2 or season_m > 32:
        raise ValueError("Invalid season length")
    if horizon < 1 or horizon > 192:
        raise ValueError("Invalid forecast horizon")
    for vec in (init_level, init_trend, alpha_param, beta_param, gamma_param, phi_param):
        if vec.shape != (num_c,):
            raise ValueError("Parameter vector shape mismatch; expected [C]")

    y = np.asarray(series_y, dtype=np.float64)
    level = np.asarray(init_level, dtype=np.float64).copy()
    trend = np.asarray(init_trend, dtype=np.float64).copy()
    ring = np.asarray(init_season, dtype=np.float64).copy()
    alpha = np.asarray(alpha_param, dtype=np.float64)
    beta = np.asarray(beta_param, dtype=np.float64)
    gamma = np.asarray(gamma_param, dtype=np.float64)
    phi = np.asarray(phi_param, dtype=np.float64)

    fitted = np.empty((t_len, num_c), dtype=np.float64)
    sse = np.zeros((num_c,), dtype=np.float64)

    for t in range(t_len):
        slot = t % season_m
        base = level + phi * trend
        y_hat = base + ring[slot]
        err = y[t] - y_hat
        fitted[t] = y_hat
        level = base + alpha * err
        trend = phi * trend + beta * err
        ring[slot] = ring[slot] + gamma * err
        sse += err * err

    forecast = np.empty((horizon, num_c), dtype=np.float64)
    phi_pow = phi.copy()
    phi_cum = np.zeros((num_c,), dtype=np.float64)
    for h in range(horizon):
        slot = (t_len + h) % season_m
        phi_cum = phi_cum + phi_pow
        phi_pow = phi_pow * phi
        forecast[h] = level + phi_cum * trend + ring[slot]

    return (
        fitted.astype(np.float32),
        forecast.astype(np.float32),
        (sse / float(t_len)).astype(np.float32),
    )

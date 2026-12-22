# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference for Quantile-Major [Q, M] Chernozhukov Rearrangement + Quantile-Huber Loss & Grad."""

from __future__ import annotations

import math

import numpy as np


def quantile_huber_monotonic_rearrange_grad_reference(
    raw_quantiles: np.ndarray,
    targets: np.ndarray,
    quantile_levels: np.ndarray,
    huber_kappa: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if raw_quantiles.ndim != 2 or targets.ndim != 1 or quantile_levels.ndim != 1:
        raise ValueError("Invalid tensor ranks: expected raw_quantiles [Q, M], targets [M], levels [Q]")
    q, m = raw_quantiles.shape
    if m < 1 or q < 2 or q > 32:
        raise ValueError("Invalid num_quantiles or num_rows")
    if targets.shape != (m,) or quantile_levels.shape != (q,):
        raise ValueError("Shape mismatch on targets or quantile_levels")
    if not math.isfinite(huber_kappa) or huber_kappa < 1.0e-6:
        raise ValueError("huber_kappa must be finite and >= 1e-6")

    raw = np.asarray(raw_quantiles, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    taus = np.asarray(quantile_levels, dtype=np.float64)
    kappa = float(huber_kappa)

    perm = np.argsort(raw, axis=0, kind="stable")
    rearranged = np.take_along_axis(raw, perm, axis=0)

    u = y[None, :] - rearranged
    abs_u = np.abs(u)
    huber_over_k = np.where(abs_u <= kappa, 0.5 * (u * u) / kappa, abs_u - 0.5 * kappa)
    asym_weight = np.where(u >= 0.0, taus[:, None], 1.0 - taus[:, None])
    row_loss = np.mean(asym_weight * huber_over_k, axis=0)

    slope = np.clip(u / kappa, -1.0, 1.0)
    grad_sorted = (-asym_weight * slope) / float(q)
    grad_raw = np.empty_like(grad_sorted)
    np.put_along_axis(grad_raw, perm, grad_sorted, axis=0)

    return (
        rearranged.astype(np.float32),
        grad_raw.astype(np.float32),
        row_loss.astype(np.float32),
    )

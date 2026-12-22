# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reference implementation for HierarchicalForecastMintReconcileFused."""

from __future__ import annotations

import numpy as np


def hierarchical_forecast_mint_reconcile_reference(
    y_hat: np.ndarray,
    w_inv: np.ndarray,
    sum_mat: np.ndarray,
    pg_iters: int = 12,
    reg_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FP64 reference for batched WLS/MinT hierarchy reconciliation with non-negative FISTA."""
    if y_hat.ndim != 2 or w_inv.shape != y_hat.shape or sum_mat.ndim != 2:
        raise ValueError("shape mismatch in hierarchical reconciliation inputs")
    batch, n_tot = y_hat.shape
    if sum_mat.shape[0] != n_tot:
        raise ValueError("sum_mat row count must match y_hat width")
    m_bot = sum_mat.shape[1]
    if not (1 <= batch <= 16384 and 1 <= m_bot <= 16 and m_bot <= n_tot <= 24 and 0 <= pg_iters <= 64):
        raise ValueError("dimensions or iteration count out of range")
    if reg_eps < 1e-12:
        raise ValueError("reg_eps must be >= 1e-12")

    y64 = np.asarray(y_hat, dtype=np.float64)
    w64 = np.asarray(w_inv, dtype=np.float64)
    s64 = np.asarray(sum_mat, dtype=np.float64)
    eye_m = np.eye(m_bot, dtype=np.float64)[None, :, :]

    h_mat = np.einsum("ni,bn,nj->bij", s64, w64, s64) + reg_eps * eye_m
    g_vec = np.einsum("ni,bn->bi", s64, w64 * y64)
    frob = np.sqrt(np.maximum(np.sum(h_mat * h_mat, axis=(1, 2)), 1e-8))
    eta = 1.0 / frob[:, None]

    b = np.maximum(np.linalg.solve(h_mat, g_vec[:, :, None])[..., 0], 0.0)
    z = b.copy()
    t_mom = 1.0
    for _ in range(pg_iters):
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_mom * t_mom))
        beta = (t_mom - 1.0) / t_next
        t_mom = t_next
        b_prev = b
        grad = np.einsum("bij,bj->bi", h_mat, z) - g_vec
        b = np.maximum(z - eta * grad, 0.0)
        z = b + beta * (b - b_prev)

    y_rec = b @ s64.T
    wls_loss = np.sum(w64 * (y_rec - y64) ** 2, axis=-1)
    return y_rec.astype(np.float32), b.astype(np.float32), wls_loss.astype(np.float32)


def run_reference(
    y_hat: np.ndarray,
    w_inv: np.ndarray,
    sum_mat: np.ndarray,
    pg_iters: int = 12,
    reg_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return hierarchical_forecast_mint_reconcile_reference(y_hat, w_inv, sum_mat, pg_iters, reg_eps)

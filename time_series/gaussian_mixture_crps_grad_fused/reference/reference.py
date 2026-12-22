# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reference implementation for GaussianMixtureCrpsGradFused."""

from __future__ import annotations

import math

import numpy as np


def _normal_pdf_cdf_np(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * z * z)
    v_erf = np.vectorize(math.erf, otypes=[np.float64])
    cdf = 0.5 * (1.0 + v_erf(z / math.sqrt(2.0)))
    return pdf, cdf


def gaussian_mixture_crps_grad_reference(
    y_target: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    min_std: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """FP64 reference for closed-form Gaussian Mixture CRPS and exact parameter gradients."""
    if y_target.ndim != 1 or weights.ndim != 2:
        raise ValueError("shape mismatch in GaussianMixtureCrpsGrad inputs")
    if means.shape != weights.shape or stds.shape != weights.shape:
        raise ValueError("means and stds must match weights shape")
    batch, num_k = weights.shape
    if y_target.shape != (batch,):
        raise ValueError("y_target length must match batch_size")
    if not (1 <= batch <= 65536 and 1 <= num_k <= 16) or min_std < 1e-8:
        raise ValueError("invalid batch_size, num_comp, or min_std")

    y64 = np.asarray(y_target, dtype=np.float64)[:, None]
    w64 = np.asarray(weights, dtype=np.float64)
    mu64 = np.asarray(means, dtype=np.float64)
    sig64 = np.maximum(np.asarray(stds, dtype=np.float64), float(min_std))

    delta_y = y64 - mu64
    pdf_y, cdf_y = _normal_pdf_cdf_np(delta_y / sig64)
    a_y = delta_y * (2.0 * cdf_y - 1.0) + 2.0 * sig64 * pdf_y

    crps = np.sum(w64 * a_y, axis=-1)
    grad_w = a_y.copy()
    grad_mu = -w64 * (2.0 * cdf_y - 1.0)
    grad_sig = 2.0 * w64 * pdf_y

    delta_ij = mu64[:, :, None] - mu64[:, None, :]
    s_ij = np.sqrt(sig64[:, :, None] ** 2 + sig64[:, None, :] ** 2)
    pdf_ij, cdf_ij = _normal_pdf_cdf_np(delta_ij / s_ij)
    a_ij = delta_ij * (2.0 * cdf_ij - 1.0) + 2.0 * s_ij * pdf_ij
    ww_ij = w64[:, :, None] * w64[:, None, :]

    crps -= 0.5 * np.sum(ww_ij * a_ij, axis=(1, 2))
    grad_w -= np.sum(w64[:, None, :] * a_ij, axis=-1)
    grad_mu -= np.sum(ww_ij * (2.0 * cdf_ij - 1.0), axis=-1)
    grad_sig -= 2.0 * np.sum(ww_ij * (sig64[:, :, None] / s_ij) * pdf_ij, axis=-1)

    return (
        crps.astype(np.float32),
        grad_w.astype(np.float32),
        grad_mu.astype(np.float32),
        grad_sig.astype(np.float32),
    )


def run_reference(
    y_target: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    min_std: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return gaussian_mixture_crps_grad_reference(y_target, weights, means, stds, min_std)

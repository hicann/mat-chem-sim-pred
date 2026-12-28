# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for RevInNorm."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytest


def revin_norm_ref(
    x: np.ndarray,
    eps: float = 1e-5,
    affine: bool = False,
    gamma: Optional[np.ndarray] = None,
    beta: Optional[np.ndarray] = None,
):
    x = np.asarray(x, dtype=np.float32)
    m = np.nanmean(x, axis=1, keepdims=True)
    sd = np.sqrt(np.nanmean((x - m) ** 2, axis=1, keepdims=True))
    y = (x - m) / (sd + eps)
    zero = np.broadcast_to(sd == 0, y.shape) & ~np.isnan(x)
    y = np.where(zero, 0.0, y)
    if affine:
        y = y * gamma + beta
    return (
        y.astype(np.float32),
        m[:, 0, :].astype(np.float32),
        sd[:, 0, :].astype(np.float32),
    )


def test_constant_and_len1_and_all_nan():
    x_const = np.full((2, 8, 3), 5.0, dtype=np.float32)
    y, m, sd = revin_norm_ref(x_const, eps=1e-5, affine=False)
    assert np.all(y == 0.0)
    assert np.allclose(m, 5.0)
    assert np.all(sd == 0.0)

    gamma = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    beta = np.array([-1.0, 0.5, 2.5], dtype=np.float32)
    y_aff, _, _ = revin_norm_ref(x_const, eps=1e-5, affine=True, gamma=gamma, beta=beta)
    assert np.allclose(y_aff, np.broadcast_to(beta, x_const.shape))

    x_l1 = np.array([[[1.5, -2.5, 3.0]]], dtype=np.float32)
    y1, m1, sd1 = revin_norm_ref(x_l1)
    assert np.all(y1 == 0.0)
    assert np.allclose(m1, [[1.5, -2.5, 3.0]])
    assert np.all(sd1 == 0.0)


def test_nan_preservation_and_roundtrip():
    rng = np.random.default_rng(7)
    x = rng.normal(loc=10.0, scale=2.0, size=(3, 32, 4)).astype(np.float32)
    x[0, 3, 1] = np.nan
    x[1, :, 2] = np.nan

    eps = 1e-5
    y, m, sd = revin_norm_ref(x, eps=eps, affine=False)
    assert np.isnan(y[0, 3, 1])
    assert np.all(np.isnan(y[1, :, 2]))
    assert np.isnan(m[1, 2]) and np.isnan(sd[1, 2])

    valid = ~np.isnan(x)
    x_hat = y * (sd[:, None, :] + eps) + m[:, None, :]
    rel = np.linalg.norm((x_hat[valid] - x[valid]).astype(np.float64)) / np.linalg.norm(
        x[valid].astype(np.float64)
    )
    assert rel < 1e-5


@pytest.mark.parametrize("shape", [(4, 64, 1), (2, 128, 8), (2, 256, 64)])
def test_affine_roundtrip_shapes(shape):
    rng = np.random.default_rng(sum(shape))
    x = rng.normal(size=shape).astype(np.float32)
    gamma = rng.uniform(0.5, 2.0, size=(shape[2],)).astype(np.float32)
    beta = rng.uniform(-1.0, 1.0, size=(shape[2],)).astype(np.float32)
    eps = 1e-5
    y, m, sd = revin_norm_ref(x, eps=eps, affine=True, gamma=gamma, beta=beta)
    x_hat = (y - beta) / gamma * (sd[:, None, :] + eps) + m[:, None, :]
    rel = np.linalg.norm((x_hat - x).astype(np.float64)) / np.linalg.norm(
        x.astype(np.float64)
    )
    assert rel < 1e-5

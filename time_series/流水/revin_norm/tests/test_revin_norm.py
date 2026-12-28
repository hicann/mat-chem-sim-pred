# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for RevINNorm."""

import warnings
import numpy as np
import pytest


def revin_norm_ref(x: np.ndarray, eps: float = 1e-5, affine: bool = False, gamma=None, beta=None):
    if x.ndim != 3:
        raise ValueError(f"x must be 3D [B, L, C], got shape {x.shape}")
    if eps < 0.0:
        raise ValueError("eps must be non-negative")
    if affine and (gamma is None or beta is None):
        raise ValueError("gamma and beta are required when affine=True")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(x, axis=1, keepdims=True)
        sd = np.sqrt(np.nanmean((x - mean) ** 2, axis=1, keepdims=True))
        y = (x - mean) / (sd + eps)
        zero = np.broadcast_to(sd == 0.0, y.shape) & ~np.isnan(x)
        y = np.where(zero, 0.0, y)
        if affine:
            y = y * gamma + beta
    return y.astype(np.float32), mean[:, 0, :].astype(np.float32), sd[:, 0, :].astype(np.float32)


def test_deterministic_basic_and_constant():
    x = np.array([[[1.0], [3.0]]], dtype=np.float32)
    y, mean, sd = revin_norm_ref(x, eps=1e-5, affine=False)
    np.testing.assert_allclose(mean, [[2.0]], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sd, [[1.0]], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y, [[[-1.0 / (1.0 + 1e-5)], [1.0 / (1.0 + 1e-5)]]], rtol=1e-5, atol=1e-5)

    x_const = np.full((2, 3, 2), 2.0, dtype=np.float32)
    yc, mc, sc = revin_norm_ref(x_const)
    np.testing.assert_allclose(mc, 2.0)
    np.testing.assert_allclose(sc, 0.0)
    np.testing.assert_allclose(yc, 0.0)


@pytest.mark.parametrize(
    ("b", "seq_len", "c", "affine"),
    [
        (8, 512, 4, False),
        (4, 32, 2, False),
        (2, 16, 3, True),
        (8, 1, 3, False),
        (5, 7, 3, False),
    ],
)
def test_random_and_roundtrip(b, seq_len, c, affine):
    rng = np.random.default_rng(b * 100 + seq_len * 7 + c)
    x = rng.standard_normal((b, seq_len, c)).astype(np.float32)
    gamma = np.full(c, 2.0, dtype=np.float32) if affine else None
    beta = np.full(c, 1.0, dtype=np.float32) if affine else None
    y, mean, sd = revin_norm_ref(x, eps=1e-5, affine=affine, gamma=gamma, beta=beta)
    assert y.shape == (b, seq_len, c)
    assert mean.shape == (b, c)
    assert sd.shape == (b, c)
    if not affine and seq_len > 1:
        reconstructed = y * (sd[:, None, :] + 1e-5) + mean[:, None, :]
        np.testing.assert_allclose(reconstructed, x, rtol=1e-4, atol=1e-4)


def test_nan_handling():
    x = np.array([[[1.0, 2.0], [np.nan, np.nan], [3.0, 4.0]]], dtype=np.float32)
    y, mean, sd = revin_norm_ref(x, eps=1e-5, affine=False)
    np.testing.assert_allclose(mean, [[2.0, 3.0]], atol=1e-5)
    np.testing.assert_allclose(sd, [[1.0, 1.0]], atol=1e-5)
    assert np.isnan(y[0, 1, 0]) and np.isnan(y[0, 1, 1])

    x_all_nan = np.full((1, 4, 2), np.nan, dtype=np.float32)
    y2, m2, s2 = revin_norm_ref(x_all_nan)
    assert np.isnan(m2).all() and np.isnan(s2).all() and np.isnan(y2).all()


@pytest.mark.parametrize(
    ("shape", "eps", "affine"),
    [
        ((4, 8), 1e-5, False),
        ((2, 4, 2), -1e-5, False),
        ((2, 4, 2), 1e-5, True),
    ],
)
def test_invalid_parameters(shape, eps, affine):
    x = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValueError):
        revin_norm_ref(x, eps=eps, affine=affine)

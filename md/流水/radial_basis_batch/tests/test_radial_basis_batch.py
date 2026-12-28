# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for RadialBasisBatch."""

import numpy as np
import pytest


def radial_basis_batch_ref(
    d: np.ndarray, idx: np.ndarray, r_c: float = 5.0, r_min: float = 0.5, n_b: int = 8, p: int = 5
):
    if d.ndim != 3 or idx.shape != d.shape:
        raise ValueError("d and idx must have matching 3D shape [B, N, K]")
    if r_c <= r_min or r_min < 0.0:
        raise ValueError("invalid radial basis cutoff range")
    if n_b <= 0 or p < 0:
        raise ValueError("invalid radial basis parameters")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.maximum(d.astype(np.float64), r_min)
        span = r_c - r_min
        n = np.arange(1, n_b + 1, dtype=np.float64).reshape(1, 1, 1, n_b)
        dr = r[..., None] - r_min
        arg = n * np.pi * dr / span
        den = np.where(dr > 0.0, dr, 1.0)
        phi = np.where(dr > 0.0, np.sqrt(2.0 / span) * np.sin(arg) / den, np.sqrt(2.0 / span) * n * np.pi / span)
        env = np.clip(1.0 - r / r_c, 0.0, None) ** p
        out = (phi * env[..., None]).astype(d.dtype)
        out[idx == -1] = 0.0
        out[r >= r_c] = 0.0
    return out


def test_deterministic_boundaries():
    d = np.array([[[0.5, 0.1, 5.0, np.inf]]], dtype=np.float32)
    idx = np.array([[[0, 1, 2, -1]]], dtype=np.int32)
    rbf = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    assert rbf.shape == (1, 1, 4, 2)
    np.testing.assert_allclose(rbf[0, 0, 0], rbf[0, 0, 1], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(rbf[0, 0, 2], 0.0)
    np.testing.assert_array_equal(rbf[0, 0, 3], 0.0)


@pytest.mark.parametrize(
    ("b", "n", "k", "n_b", "p", "dtype"),
    [
        (2, 16, 8, 8, 5, np.float32),
        (1, 8, 8, 1, 5, np.float32),
        (2, 32, 16, 16, 5, np.float32),
        (1, 8, 8, 8, 4, np.float32),
        (3, 7, 13, 13, 5, np.float32),
        (2, 16, 8, 16, 5, np.float16),
    ],
)
def test_random_shapes(b, n, k, n_b, p, dtype):
    rng = np.random.default_rng(b * 37 + n * 13 + n_b)
    d = rng.uniform(0.55, 4.95, size=(b, n, k)).astype(dtype)
    idx = rng.integers(0, n, size=(b, n, k), dtype=np.int32)
    out = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=n_b, p=p)
    assert out.shape == (b, n, k, n_b)
    assert out.dtype == dtype
    assert np.isfinite(out).all()


@pytest.mark.parametrize(
    ("r_c", "r_min", "n_b", "p"),
    [(5.0, 5.0, 8, 5), (5.0, -1.0, 8, 5), (5.0, 0.5, 0, 5), (5.0, 0.5, 8, -1)],
)
def test_invalid_parameters(r_c, r_min, n_b, p):
    d = np.ones((1, 2, 2), dtype=np.float32)
    idx = np.zeros((1, 2, 2), dtype=np.int32)
    with pytest.raises(ValueError):
        radial_basis_batch_ref(d, idx, r_c=r_c, r_min=r_min, n_b=n_b, p=p)

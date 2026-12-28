# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and boundary tests for RadialBasisBatch."""

import numpy as np
import pytest


def radial_basis_batch_ref(
    d: np.ndarray,
    idx: np.ndarray,
    r_c: float = 5.0,
    r_min: float = 0.5,
    n_b: int = 8,
    p: int = 5,
) -> np.ndarray:
    r = np.maximum(d.astype(np.float64), r_min)
    span = r_c - r_min
    n = np.arange(1, n_b + 1, dtype=np.float64).reshape(1, 1, 1, n_b)
    diff = r[..., None] - r_min
    arg = n * np.pi * diff / span
    den = np.where(diff > 0.0, diff, 1.0)
    phi = np.where(
        diff > 0.0,
        np.sqrt(2.0 / span) * np.sin(arg) / den,
        np.sqrt(2.0 / span) * n * np.pi / span,
    )
    env = np.clip(1.0 - r / r_c, 0.0, None) ** p
    out = (phi * env[..., None]).astype(d.dtype)
    out[idx == -1] = 0.0
    out[r >= r_c] = 0.0
    return out


def test_rmin_limit_and_clamp_identical():
    idx = np.zeros((1, 2, 2), dtype=np.int32)
    d_exact = np.full((1, 2, 2), 0.5, dtype=np.float32)
    d_clamp = np.full((1, 2, 2), 0.05, dtype=np.float32)
    y_exact = radial_basis_batch_ref(d_exact, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    y_clamp = radial_basis_batch_ref(d_clamp, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    assert np.array_equal(y_exact, y_clamp)
    # Analytical check at r=0.5: sqrt(2/4.5) * (n*pi/4.5) * 0.9^5
    c0 = np.sqrt(2.0 / 4.5) * (np.pi / 4.5) * (0.9**5)
    assert np.allclose(y_exact[..., 0], c0, rtol=1e-6)
    assert np.allclose(y_exact[..., 1], 2.0 * c0, rtol=1e-6)


def test_cutoff_empty_slot_and_continuity():
    d = np.array([[[5.0, 6.0, np.inf, 5.0 - 1e-6]]], dtype=np.float32)
    idx = np.array([[[0, 1, -1, 2]]], dtype=np.int32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5)
    assert np.all(out[0, 0, 0] == 0.0)
    assert np.all(out[0, 0, 1] == 0.0)
    assert np.all(out[0, 0, 2] == 0.0)
    assert np.all(np.abs(out[0, 0, 3]) < 1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("p_order", [4, 5])
def test_random_shapes_and_orders(dtype, p_order: int):
    rng = np.random.default_rng(7 + p_order)
    d = rng.uniform(0.55, 7.95, size=(3, 7, 13)).astype(dtype)
    idx = rng.integers(-1, 7, size=(3, 7, 13), dtype=np.int32)
    out = radial_basis_batch_ref(d, idx, r_c=8.0, r_min=0.5, n_b=13, p=p_order)
    assert out.shape == (3, 7, 13, 13)
    assert out.dtype == dtype
    assert np.all(np.isfinite(out))
    assert np.all(out[idx == -1] == 0.0)

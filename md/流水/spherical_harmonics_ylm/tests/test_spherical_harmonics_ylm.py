# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for SphericalHarmonicsYlm."""

import numpy as np
import pytest


def _factln(n: int) -> float:
    return float(sum(np.log(float(k)) for k in range(1, n + 1)))


def _legendre_no_cs(deg: int, m: int, z: np.ndarray) -> np.ndarray:
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    pmm = np.ones_like(z)
    for i in range(1, m + 1):
        pmm = pmm * (2 * i - 1) * somx2
    if deg == m:
        return pmm
    pm1m = z * (2 * m + 1) * pmm
    if deg == m + 1:
        return pm1m
    pll = pmm
    for ll in range(m + 2, deg + 1):
        pll = ((2 * ll - 1) * z * pm1m - (ll + m - 1) * pmm) / (ll - m)
        pmm, pm1m = pm1m, pll
    return pll


def spherical_harmonics_ylm_ref(direction: np.ndarray, lmax: int) -> np.ndarray:
    if direction.ndim != 4 or direction.shape[-1] != 3:
        raise ValueError(f"direction must be [B, N, K, 3], got {direction.shape}")
    if lmax < 0 or lmax > 4:
        raise ValueError(f"lmax must be in [0, 4], got {lmax}")
    x = direction[..., 0].astype(np.float64)
    y = direction[..., 1].astype(np.float64)
    z = direction[..., 2].astype(np.float64)
    r = np.sqrt(x * x + y * y + z * z)
    z = z / r
    phi = np.arctan2(y, x)
    out = [np.full_like(z, 0.5 / np.sqrt(np.pi))]
    for deg in range(1, lmax + 1):
        for m in range(-deg, deg + 1):
            am = abs(m)
            pv = _legendre_no_cs(deg, am, z)
            nv = np.sqrt((2 * deg + 1) / (4.0 * np.pi) * np.exp(_factln(deg - am) - _factln(deg + am)))
            if m == 0:
                out.append(nv * pv)
            elif m > 0:
                out.append(np.sqrt(2.0) * nv * pv * np.cos(am * phi))
            else:
                out.append(np.sqrt(2.0) * nv * pv * np.sin(am * phi))
    return np.stack(out, axis=-1).astype(np.float32)


def test_axis_and_sum_of_squares_identity():
    d = np.array([[[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.8, 0.0]]]], dtype=np.float32)
    y = spherical_harmonics_ylm_ref(d, lmax=3)
    assert y.shape == (1, 1, 3, 16)
    # Addition theorem: sum_{m=-l}^l |Y_l^m|^2 == (2l+1)/(4*pi)
    offset = 0
    for deg in range(4):
        deg_slice = y[..., offset:offset + 2 * deg + 1]
        sq_sum = (deg_slice.astype(np.float64) ** 2).sum(axis=-1)
        np.testing.assert_allclose(sq_sum, (2 * deg + 1) / (4.0 * np.pi), rtol=1e-5, atol=1e-5)
        offset += 2 * deg + 1


@pytest.mark.parametrize("lmax", [0, 1, 2, 3, 4])
def test_random_and_near_pole(lmax):
    rng = np.random.default_rng(100 + lmax)
    v = rng.standard_normal((2, 8, 5, 3))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v[0, 0, 0] = [1e-8, 0.0, 1.0]
    y = spherical_harmonics_ylm_ref(v.astype(np.float32), lmax=lmax)
    assert y.shape == (2, 8, 5, (lmax + 1) ** 2)
    assert np.isfinite(y).all()


@pytest.mark.parametrize(("shape", "lmax"), [((2, 3), 1), ((1, 1, 1, 2), 1), ((1, 1, 1, 3), -1), ((1, 1, 1, 3), 5)])
def test_invalid_parameters(shape, lmax):
    d = np.ones(shape, dtype=np.float32)
    with pytest.raises(ValueError):
        spherical_harmonics_ylm_ref(d, lmax=lmax)

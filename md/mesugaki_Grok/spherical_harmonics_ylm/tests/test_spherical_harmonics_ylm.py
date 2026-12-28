# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and mathematical invariant tests for SphericalHarmonicsYlm."""

import numpy as np
import pytest


def _factln(n: int) -> float:
    return float(sum(np.log(float(k)) for k in range(1, n + 1)))


def _legendre_no_cs(ell: int, m: int, z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - z64 * z64))
    pmm = np.ones_like(z64)
    for i in range(1, m + 1):
        pmm = pmm * (2 * i - 1) * somx2
    if ell == m:
        return pmm
    pm1m = z64 * (2 * m + 1) * pmm
    if ell == m + 1:
        return pm1m
    pll = pmm
    for ll in range(m + 2, ell + 1):
        pll = ((2 * ll - 1) * z64 * pm1m - (ll + m - 1) * pmm) / (ll - m)
        pmm, pm1m = pm1m, pll
    return pll


def spherical_harmonics_ylm_ref(direction: np.ndarray, lmax: int) -> np.ndarray:
    d = np.asarray(direction, dtype=np.float64)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    z = z / r
    phi = np.arctan2(y, x)
    out = [np.full_like(z, 0.5 / np.sqrt(np.pi))]
    for ell in range(1, lmax + 1):
        for m in range(-ell, ell + 1):
            am = abs(m)
            p_val = _legendre_no_cs(ell, am, z)
            norm = np.sqrt(
                (2 * ell + 1)
                / (4.0 * np.pi)
                * np.exp(_factln(ell - am) - _factln(ell + am))
            )
            if m == 0:
                out.append(norm * p_val)
            elif m > 0:
                out.append(np.sqrt(2.0) * norm * p_val * np.cos(am * phi))
            else:
                out.append(np.sqrt(2.0) * norm * p_val * np.sin(am * phi))
    return np.stack(out, axis=-1).astype(np.float32)


def test_l0_and_channel_order():
    d = np.array([[[[0.8, 0.6, 0.0]]]], dtype=np.float32)
    y0 = spherical_harmonics_ylm_ref(d, lmax=0)
    assert y0.shape == (1, 1, 1, 1)
    assert np.isclose(y0[0, 0, 0, 0], 0.5 / np.sqrt(np.pi), atol=1e-6)

    y1 = spherical_harmonics_ylm_ref(d, lmax=1)
    c1 = np.sqrt(3.0 / (4.0 * np.pi))
    expected = np.array(
        [0.5 / np.sqrt(np.pi), c1 * 0.6, 0.0, c1 * 0.8], dtype=np.float32
    )
    assert np.allclose(y1[0, 0, 0], expected, atol=1e-6)


def test_poles_and_near_poles_finite():
    dirs = np.array(
        [
            [
                [[0.0, 0.0, 1.0]],
                [[0.0, 0.0, -1.0]],
                [[1e-8, 0.0, 1.0]],
                [[0.0, 1e-8, -1.0]],
            ]
        ],
        dtype=np.float32,
    )
    out = spherical_harmonics_ylm_ref(dirs, lmax=3)
    assert out.shape == (1, 4, 1, 16)
    assert np.all(np.isfinite(out))
    # At exact poles m != 0 terms vanish
    for ell in range(1, 4):
        base = ell * ell
        for m in range(-ell, ell + 1):
            if m != 0:
                assert np.isclose(out[0, 0, 0, base + ell + m], 0.0, atol=1e-6)
                assert np.isclose(out[0, 1, 0, base + ell + m], 0.0, atol=1e-6)


@pytest.mark.parametrize("lmax", [0, 1, 2, 3, 4])
def test_addition_theorem_sum_of_squares(lmax: int):
    rng = np.random.default_rng(100 + lmax)
    v = rng.normal(size=(2, 7, 13, 3))
    v = (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)
    y = spherical_harmonics_ylm_ref(v, lmax=lmax)
    assert y.shape == (2, 7, 13, (lmax + 1) ** 2)
    for ell in range(lmax + 1):
        col_lo = ell * ell
        col_hi = (ell + 1) ** 2
        sl = y[..., col_lo:col_hi].astype(np.float64)
        s = np.sum(sl * sl, axis=-1)
        target = (2 * ell + 1) / (4.0 * np.pi)
        assert np.allclose(s, target, rtol=1e-5, atol=1e-6)


def test_gauss_legendre_orthonormality_lmax4():
    lmax = 4
    z_nodes, w_nodes = np.polynomial.legendre.leggauss(lmax + 1)
    n_phi = 2 * lmax + 1
    phis = 2.0 * np.pi * np.arange(n_phi, dtype=np.float64) / n_phi
    dirs = []
    weights = []
    for zz, ww in zip(z_nodes, w_nodes):
        rr = np.sqrt(max(0.0, 1.0 - zz * zz))
        for pp in phis:
            dirs.append([rr * np.cos(pp), rr * np.sin(pp), zz])
            weights.append(ww * (2.0 * np.pi / n_phi))
    d_arr = np.asarray(dirs, dtype=np.float32).reshape(1, len(dirs), 1, 3)
    w_arr = np.asarray(weights, dtype=np.float64)
    y = (
        spherical_harmonics_ylm_ref(d_arr, lmax=lmax)
        .reshape(len(dirs), -1)
        .astype(np.float64)
    )
    gram = (y.T * w_arr) @ y
    assert np.allclose(gram, np.eye((lmax + 1) ** 2), atol=1e-5)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import numpy as np


def _factln(n: int) -> float:
    total = 0.0
    for idx in range(1, n + 1):
        total += math.log(float(idx))
    return total


def _norm_factor(ell: int, m: int) -> float:
    am = abs(m)
    scale = 2.0 if m != 0 else 1.0
    ratio = math.exp(_factln(ell - am) - _factln(ell + am))
    return math.sqrt(scale * (2.0 * ell + 1.0) / (4.0 * math.pi) * ratio)


def _legendre_no_cs(ell: int, m: int, z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - z64 * z64))
    pmm = np.ones_like(z64)
    for idx in range(1, m + 1):
        pmm = pmm * (2 * idx - 1) * somx2
    if ell == m:
        return pmm
    pm1m = z64 * (2 * m + 1) * pmm
    if ell == m + 1:
        return pm1m
    pll = pmm
    for deg in range(m + 2, ell + 1):
        pll = ((2 * deg - 1) * z64 * pm1m - (deg + m - 1) * pmm) / (deg - m)
        pmm, pm1m = pm1m, pll
    return pll


def _ylm_channel(ell: int, m: int, zn: np.ndarray, phi: np.ndarray) -> np.ndarray:
    am = abs(m)
    poly = _legendre_no_cs(ell, am, zn)
    norm = _norm_factor(ell, m)
    if m == 0:
        return norm * poly
    if m > 0:
        return norm * poly * np.cos(am * phi)
    return norm * poly * np.sin(am * phi)


def ylm_reference(direction: np.ndarray, lmax: int) -> np.ndarray:
    d64 = np.asarray(direction, dtype=np.float64)
    x, y, z = d64[..., 0], d64[..., 1], d64[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    zn = z / r
    phi = np.arctan2(y, x)
    channels = [np.full_like(zn, 0.5 / math.sqrt(math.pi))]
    for ell in range(1, lmax + 1):
        for m in range(-ell, ell + 1):
            channels.append(_ylm_channel(ell, m, zn, phi))
    return np.stack(channels, axis=-1).astype(np.float32)


def ylm_cartesian_kernel_model(direction: np.ndarray, lmax: int) -> np.ndarray:
    d32 = np.asarray(direction, dtype=np.float32)
    x, y, z = d32[..., 0], d32[..., 1], d32[..., 2]
    invr = np.float32(1.0) / np.sqrt(x * x + y * y + z * z)
    x, y, z = x * invr, y * invr, z * invr
    k0 = np.float32(_norm_factor(0, 0))
    out = [np.full_like(x, k0, dtype=np.float32)]
    if lmax >= 1:
        k1 = np.float32(_norm_factor(1, 0))
        out.extend([k1 * y, k1 * z, k1 * x])
    if lmax >= 2:
        x2, y2, z2 = x * x, y * y, z * z
        h2c, h2s = x2 - y2, np.float32(2.0) * x * y
        k21 = np.float32(3.0 * _norm_factor(2, 1))
        k22 = np.float32(3.0 * _norm_factor(2, 2))
        k20a = np.float32(1.5 * _norm_factor(2, 0))
        k20b = np.float32(-0.5 * _norm_factor(2, 0))
        t21 = k21 * z
        out.extend([k22 * h2s, t21 * y, k20a * z2 + k20b, t21 * x, k22 * h2c])
    if lmax >= 3:
        h3c = x * (x2 - np.float32(3.0) * y2)
        h3s = y * (np.float32(3.0) * x2 - y2)
        k32 = np.float32(15.0 * _norm_factor(3, 2))
        k33 = np.float32(15.0 * _norm_factor(3, 3))
        k31a = np.float32(7.5 * _norm_factor(3, 1))
        k31b = np.float32(-1.5 * _norm_factor(3, 1))
        k30a = np.float32(2.5 * _norm_factor(3, 0))
        k30b = np.float32(-1.5 * _norm_factor(3, 0))
        t32, t31 = k32 * z, k31a * z2 + k31b
        out.extend([k33 * h3s, t32 * h2s, t31 * y, z * (k30a * z2 + k30b), t31 * x, t32 * h2c, k33 * h3c])
    if lmax >= 4:
        k43 = np.float32(105.0 * _norm_factor(4, 3))
        k44 = np.float32(105.0 * _norm_factor(4, 4))
        k44s = np.float32(210.0 * _norm_factor(4, 4))
        k42a = np.float32(52.5 * _norm_factor(4, 2))
        k42b = np.float32(-7.5 * _norm_factor(4, 2))
        k41a = np.float32(17.5 * _norm_factor(4, 1))
        k41b = np.float32(-7.5 * _norm_factor(4, 1))
        k40a = np.float32(4.375 * _norm_factor(4, 0))
        k40b = np.float32(-3.75 * _norm_factor(4, 0))
        k40c = np.float32(0.375 * _norm_factor(4, 0))
        t42 = k42a * z2 + k42b
        t41 = z * (k41a * z2 + k41b)
        out.extend([
            k44s * h2s * h2c, k43 * z * h3s, t42 * h2s, t41 * y,
            (k40a * z2 + k40b) * z2 + k40c, t41 * x, t42 * h2c,
            k43 * z * h3c, k44 * (h2c * h2c - h2s * h2s),
        ])
    return np.stack(out, axis=-1).astype(np.float32)


def _random_unit(seed: int, shape: tuple) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, shape)
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec.astype(np.float32)


def test_lmax0_to_4_shapes_and_cartesian_equivalence():
    for lmax in range(5):
        dirs = _random_unit(100 + lmax, (2, 16, 8, 3))
        ref = ylm_reference(dirs, lmax)
        ker = ylm_cartesian_kernel_model(dirs, lmax)
        assert ref.shape == (2, 16, 8, (lmax + 1) ** 2)
        assert ref.dtype == np.float32
        np.testing.assert_allclose(ker, ref, rtol=1e-5, atol=2e-6)


def test_axes_lmax1():
    k00 = 0.5 / math.sqrt(math.pi)
    k10 = math.sqrt(3.0 / (4.0 * math.pi))
    dirs = np.array([[[[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]]], dtype=np.float32)
    out = ylm_reference(dirs, 1)
    expected = np.array([[[[k00, 0.0, k10, 0.0]], [[k00, 0.0, 0.0, k10]], [[k00, k10, 0.0, 0.0]]]], dtype=np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ylm_cartesian_kernel_model(dirs, 1), expected, rtol=1e-6, atol=1e-6)


def test_poles_and_near_pole_stability():
    poles = np.array([[[[0.0, 0.0, 1.0]], [[0.0, 0.0, -1.0]]]], dtype=np.float32)
    out_p = ylm_reference(poles, 4)
    ker_p = ylm_cartesian_kernel_model(poles, 4)
    np.testing.assert_allclose(ker_p, out_p, rtol=1e-5, atol=1e-6)
    for ell in range(5):
        m0_idx = ell * ell + ell
        expect_pos = math.sqrt((2 * ell + 1) / (4.0 * math.pi))
        expect_neg = ((-1.0) ** ell) * expect_pos
        np.testing.assert_allclose(out_p[0, 0, 0, m0_idx], expect_pos, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out_p[0, 1, 0, m0_idx], expect_neg, rtol=1e-5, atol=1e-6)

    eps = 1e-8
    near = np.array([
        [[[eps, 0.0, 1.0]], [[0.0, eps, 1.0]], [[eps, eps, -1.0]], [[-eps, 0.0, -1.0]]]
    ], dtype=np.float32)
    out_n = ylm_reference(near, 3)
    ker_n = ylm_cartesian_kernel_model(near, 3)
    assert np.all(np.isfinite(out_n))
    assert np.all(np.isfinite(ker_n))
    np.testing.assert_allclose(ker_n, out_n, rtol=1e-5, atol=1e-6)


def test_phi_half_pi_symmetry():
    n = 8
    theta = (np.arange(n, dtype=np.float64) + 1.0) * math.pi / (n + 1.0)
    dirs = np.stack([np.zeros(n), np.sin(theta), np.cos(theta)], axis=-1).reshape(1, n, 1, 3).astype(np.float32)
    out = ylm_reference(dirs, 2)
    ker = ylm_cartesian_kernel_model(dirs, 2)
    np.testing.assert_allclose(ker, out, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out[..., 3], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[..., 4], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[..., 7], 0.0, atol=1e-6)


def test_quadrature_orthogonality_lmax4():
    lmax = 4
    z_nodes, z_weights = np.polynomial.legendre.leggauss(lmax + 1)
    n_phi = 2 * lmax + 1
    phis = 2.0 * math.pi * np.arange(n_phi, dtype=np.float64) / n_phi
    phi_weight = 2.0 * math.pi / n_phi
    dirs = []
    weights = []
    for zz, zw in zip(z_nodes, z_weights):
        rr = math.sqrt(max(0.0, 1.0 - zz * zz))
        for pp in phis:
            dirs.append([rr * math.cos(pp), rr * math.sin(pp), zz])
            weights.append(zw * phi_weight)
    dir_arr = np.asarray(dirs, dtype=np.float32).reshape(1, len(dirs), 1, 3)
    w_arr = np.asarray(weights, dtype=np.float64)
    ylm = ylm_cartesian_kernel_model(dir_arr, lmax).reshape(len(dirs), 25).astype(np.float64)
    gram = np.einsum("ni,n,nj->ij", ylm, w_arr, ylm)
    np.testing.assert_allclose(gram, np.eye(25), rtol=1e-4, atol=1e-5)


def test_sum_of_squares_identity_and_unaligned_k13():
    dirs = _random_unit(13, (3, 7, 13, 3))
    out = ylm_cartesian_kernel_model(dirs, 3)
    ref = ylm_reference(dirs, 3)
    assert out.shape == (3, 7, 13, 16)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=2e-6)
    for ell in range(4):
        start = ell * ell
        end = (ell + 1) * (ell + 1)
        sq_sum = np.sum(out[..., start:end].astype(np.float64) ** 2, axis=-1)
        expected = (2 * ell + 1) / (4.0 * math.pi)
        np.testing.assert_allclose(sq_sum, expected, rtol=1e-5, atol=1e-6)


def test_unit_boundary_and_scale_invariance():
    dirs = _random_unit(11, (1, 8, 1, 3))
    scales = np.array([1.0 + 9e-7, 1.0 - 9e-7, 2.5, 0.37, 10.0, 0.1, 1.0 + 5e-7, 1.0 - 5e-7], dtype=np.float32)
    scaled = dirs * scales.reshape(1, 8, 1, 1)
    y_unit = ylm_cartesian_kernel_model(dirs, 4)
    y_scaled = ylm_cartesian_kernel_model(scaled, 4)
    np.testing.assert_allclose(y_scaled, y_unit, rtol=1e-5, atol=2e-6)


if __name__ == "__main__":
    test_lmax0_to_4_shapes_and_cartesian_equivalence()
    test_axes_lmax1()
    test_poles_and_near_pole_stability()
    test_phi_half_pi_symmetry()
    test_quadrature_orthogonality_lmax4()
    test_sum_of_squares_identity_and_unaligned_k13()
    test_unit_boundary_and_scale_invariance()

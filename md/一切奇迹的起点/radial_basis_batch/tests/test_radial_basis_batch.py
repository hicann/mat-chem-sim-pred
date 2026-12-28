# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def radial_basis_reference(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5):
    r = np.maximum(d.astype(np.float64), float(r_min))
    span = float(r_c) - float(r_min)
    n = np.arange(1, int(n_b) + 1, dtype=np.float64).reshape(1, 1, 1, int(n_b))
    diff = r[..., None] - float(r_min)
    x = diff / span
    arg = n * np.pi * x
    den = np.where(x > 0.0, diff, 1.0)
    pref = np.sqrt(2.0 / span)
    phi = np.where(
        x > 0.0,
        pref * np.sin(arg) / den,
        pref * n * np.pi / span,
    )
    env = np.clip(1.0 - r / float(r_c), 0.0, None) ** int(p)
    out = (phi * env[..., None]).astype(d.dtype)
    out[idx == -1] = 0.0
    out[r >= float(r_c)] = 0.0
    return out


def radial_basis_poly_cheb(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5):
    orig_dtype = d.dtype
    d_f32 = d.astype(np.float32)
    r = np.clip(d_f32, np.float32(r_min), np.float32(r_c))
    span = float(r_c) - float(r_min)
    inv_span = np.float32(1.0 / span)
    x = (r - np.float32(r_min)) * inv_span
    s = x * x
    s2 = s * s
    h1 = np.float32(-2.467398405e0)
    h2 = np.float32(5.073102117e-1)
    h3 = np.float32(-4.163540527e-2)
    h4 = np.float32(1.723703579e-3)
    g1 = np.float32(-4.112333953e-1)
    g2 = np.float32(5.073258281e-2)
    g3 = np.float32(-2.976310207e-3)
    g4 = np.float32(9.689752187e-5)

    t_half = (np.float32(2.0) + h1 * s) + (h2 + h3 * s + h4 * s2) * s2
    g_val = (np.float32(1.0) + g1 * s) + (g2 + g3 * s + g4 * s2) * s2
    q = x - np.float32(1.0)
    env = q ** int(p)
    sign = -1.0 if (int(p) & 1) != 0 else 1.0
    ratio_p = (span / float(r_c)) ** int(p)
    base_pref = 0.5 * np.sqrt(2.0 / span) * np.pi / span
    c_scale = np.float32(sign * ratio_p * base_pref)

    u0 = np.where(idx == -1, np.float32(0.0), g_val * t_half * env * c_scale)
    t_full = t_half * t_half - np.float32(2.0)

    channels = [u0]
    if int(n_b) > 1:
        channels.append(t_full * u0)
    for k in range(2, int(n_b)):
        channels.append(t_full * channels[k - 1] - channels[k - 2])
    out = np.stack(channels, axis=-1)
    return out.astype(orig_dtype)


def test_uniform_standard():
    rng = np.random.default_rng(0)
    d = rng.uniform(0.55, 4.95, size=(2, 16, 8)).astype(np.float32)
    idx = rng.integers(0, 16, size=(2, 16, 8), dtype=np.int32)
    ref = radial_basis_reference(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5)
    approx = radial_basis_poly_cheb(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5)
    assert ref.shape == (2, 16, 8, 8)
    assert ref.dtype == np.float32
    assert np.all(np.isfinite(ref))
    np.testing.assert_allclose(approx, ref, atol=2e-5, rtol=1e-4)


def test_single_basis_channel():
    rng = np.random.default_rng(1)
    d = rng.uniform(0.55, 4.95, size=(1, 8, 8)).astype(np.float32)
    idx = rng.integers(0, 8, size=(1, 8, 8), dtype=np.int32)
    ref = radial_basis_reference(d, idx, r_c=5.0, r_min=0.5, n_b=1, p=5)
    approx = radial_basis_poly_cheb(d, idx, r_c=5.0, r_min=0.5, n_b=1, p=5)
    assert ref.shape == (1, 8, 8, 1)
    np.testing.assert_allclose(approx, ref, atol=2e-5, rtol=1e-4)


def test_max_basis_channels_nb16():
    for r_c in (5.0, 8.0):
        rng = np.random.default_rng(2)
        d = rng.uniform(0.55, r_c - 0.05, size=(2, 32, 16)).astype(np.float32)
        idx = rng.integers(0, 32, size=(2, 32, 16), dtype=np.int32)
        ref = radial_basis_reference(d, idx, r_c=r_c, r_min=0.5, n_b=16, p=5)
        approx = radial_basis_poly_cheb(d, idx, r_c=r_c, r_min=0.5, n_b=16, p=5)
        assert ref.shape == (2, 32, 16, 16)
        np.testing.assert_allclose(approx, ref, atol=5e-5, rtol=2e-4)


def test_envelope_orders_p4_and_p5():
    rng = np.random.default_rng(3)
    d = rng.uniform(0.55, 4.95, size=(1, 8, 8)).astype(np.float32)
    idx = rng.integers(0, 8, size=(1, 8, 8), dtype=np.int32)
    ref_p4 = radial_basis_reference(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=4)
    ref_p5 = radial_basis_reference(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5)
    approx_p4 = radial_basis_poly_cheb(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=4)
    np.testing.assert_allclose(approx_p4, ref_p4, atol=2e-5, rtol=1e-4)
    ratio = ref_p5 / np.where(np.abs(ref_p4) > 1e-7, ref_p4, 1.0)
    mask = np.abs(ref_p4) > 1e-4
    expected_ratio = np.broadcast_to((1.0 - d / 5.0)[..., None], ref_p4.shape)
    np.testing.assert_allclose(ratio[mask], expected_ratio[mask], atol=1e-5, rtol=1e-5)


def test_r_min_limit_and_near_r_min_and_clamp():
    shape = (1, 4, 4)
    idx = np.zeros(shape, dtype=np.int32)
    d_min = np.full(shape, 0.5, dtype=np.float32)
    d_near = np.full(shape, 0.5 + 1e-7, dtype=np.float32)
    d_clamp = np.full(shape, 0.05, dtype=np.float32)

    out_min = radial_basis_reference(d_min, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    out_near = radial_basis_reference(d_near, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    out_clamp = radial_basis_reference(d_clamp, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    approx_min = radial_basis_poly_cheb(d_min, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)

    assert np.all(np.isfinite(out_min))
    np.testing.assert_array_equal(out_clamp, out_min)
    np.testing.assert_allclose(out_near, out_min, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(approx_min, out_min, atol=2e-5, rtol=1e-4)


def test_ge_rc_and_empty_slot_zeroing():
    rng = np.random.default_rng(7)
    d_ge = rng.uniform(5.0, 6.0, size=(1, 8, 8)).astype(np.float32)
    idx_valid = rng.integers(0, 8, size=(1, 8, 8), dtype=np.int32)
    out_ge = radial_basis_reference(d_ge, idx_valid, r_c=5.0, r_min=0.5, n_b=8, p=5)
    approx_ge = radial_basis_poly_cheb(d_ge, idx_valid, r_c=5.0, r_min=0.5, n_b=8, p=5)
    assert np.all(out_ge == 0.0)
    assert np.all(approx_ge == 0.0)

    d_empty = np.full((1, 8, 8), np.inf, dtype=np.float32)
    idx_empty = np.full((1, 8, 8), -1, dtype=np.int32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out_empty = radial_basis_reference(d_empty, idx_empty, r_c=5.0, r_min=0.5, n_b=8, p=5)
    approx_empty = radial_basis_poly_cheb(d_empty, idx_empty, r_c=5.0, r_min=0.5, n_b=8, p=5)
    assert np.all(out_empty == 0.0)
    assert np.all(approx_empty == 0.0)


def test_continuity_at_cutoff():
    flat = np.array([5.0 - 1e-6, 5.0, 5.0 - 1e-6, 5.0], dtype=np.float32).reshape(1, 2, 2)
    idx = np.zeros((1, 2, 2), dtype=np.int32)
    out = radial_basis_reference(flat, idx, r_c=5.0, r_min=0.5, n_b=8, p=5)
    assert np.all(out[0, 0, 1] == 0.0)
    assert np.all(out[0, 1, 1] == 0.0)
    assert np.max(np.abs(out[0, 0, 0])) < 1e-12


def test_float16_path():
    rng = np.random.default_rng(11)
    d = rng.uniform(0.55, 7.95, size=(2, 16, 8)).astype(np.float16)
    idx = rng.integers(0, 16, size=(2, 16, 8), dtype=np.int32)
    ref = radial_basis_reference(d, idx, r_c=8.0, r_min=0.5, n_b=16, p=5)
    approx = radial_basis_poly_cheb(d, idx, r_c=8.0, r_min=0.5, n_b=16, p=5)
    assert ref.shape == (2, 16, 8, 16)
    assert ref.dtype == np.float16
    assert approx.dtype == np.float16
    np.testing.assert_allclose(approx.astype(np.float32), ref.astype(np.float32), atol=2e-3, rtol=2e-3)


def test_unaligned_tail_dimensions():
    rng = np.random.default_rng(13)
    d = rng.uniform(0.55, 4.95, size=(3, 7, 13)).astype(np.float32)
    idx = rng.integers(0, 7, size=(3, 7, 13), dtype=np.int32)
    ref = radial_basis_reference(d, idx, r_c=5.0, r_min=0.5, n_b=13, p=5)
    approx = radial_basis_poly_cheb(d, idx, r_c=5.0, r_min=0.5, n_b=13, p=5)
    assert ref.shape == (3, 7, 13, 13)
    np.testing.assert_allclose(approx, ref, atol=5e-5, rtol=2e-4)


def run_all_tests():
    test_uniform_standard()
    test_single_basis_channel()
    test_max_basis_channels_nb16()
    test_envelope_orders_p4_and_p5()
    test_r_min_limit_and_near_r_min_and_clamp()
    test_ge_rc_and_empty_slot_zeroing()
    test_continuity_at_cutoff()
    test_float16_path()
    test_unaligned_tail_dimensions()


if __name__ == "__main__":
    run_all_tests()

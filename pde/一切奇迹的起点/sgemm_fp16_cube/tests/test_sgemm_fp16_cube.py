# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def sgemm_fp16_cube_ref(a, b, s_a=11, s_b=11, transpose_a=False, transpose_b=False):
    a_op = np.swapaxes(a, -1, -2) if transpose_a else a
    b_op = np.swapaxes(b, -1, -2) if transpose_b else b
    a_scaled = (a_op * np.float32(2.0 ** s_a)).astype(np.float32)
    b_scaled = (b_op * np.float32(2.0 ** s_b)).astype(np.float32)
    a_hi = a_scaled.astype(np.float16).astype(np.float32)
    a_lo = (a_scaled - a_hi).astype(np.float16).astype(np.float32)
    b_hi = b_scaled.astype(np.float16).astype(np.float32)
    b_lo = (b_scaled - b_hi).astype(np.float16).astype(np.float32)
    acc = (a_hi @ b_hi).astype(np.float32)
    acc = (acc + (a_hi @ b_lo).astype(np.float32)).astype(np.float32)
    acc = (acc + (a_lo @ b_hi).astype(np.float32)).astype(np.float32)
    inv_scale = np.float32(2.0 ** (-(s_a + s_b)))
    return (acc * inv_scale).astype(np.float32)


def make_bounded_normal(rng, shape, scale):
    arr = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
    peak = float(np.max(np.abs(arr)))
    if peak > 0.0:
        floor = np.float32(peak / 1000.0)
        tiny = np.abs(arr) < floor
        if tiny.any():
            arr[tiny] = np.where(arr[tiny] < 0, -floor, floor)
    return arr


def make_near_limit(rng, shape, peak):
    arr = rng.uniform(-0.95 * peak, 0.95 * peak, size=shape).astype(np.float32)
    arr.flat[0] = np.float32(peak)
    arr.flat[1] = np.float32(-peak)
    floor = np.float32(peak / 1000.0)
    tiny = np.abs(arr) < floor
    if tiny.any():
        arr[tiny] = np.where(arr[tiny] < 0, -floor, floor)
    return arr


def test_split_arithmetic_exact_precision():
    a = np.array([[[1.0 + 2.0 ** (-12)]]], dtype=np.float32)
    b = np.array([[[1.0]]], dtype=np.float32)
    out = sgemm_fp16_cube_ref(a, b, s_a=11, s_b=11)
    assert out.shape == (1, 1, 1)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, a @ b, rtol=1e-6, atol=1e-6)


def test_scaled_and_tail_shapes():
    cases = [
        ((1, 64, 64, 64), 11, 11, 0.1, 1),
        ((2, 128, 128, 128), 11, 11, 0.1, 2),
        ((1, 128, 128, 128), 11, 11, 0.01, 5),
        ((3, 177, 13, 1000), 11, 11, 0.1, 6),
        ((1, 128, 128, 128), 11, 11, 0.0001, 7),
        ((1, 64, 64, 512), 0, 0, 1.0, 8),
        ((1, 128, 128, 128), 11, 7, 0.1, 14),
    ]
    for shape, s_a, s_b, scale, seed in cases:
        batch, m_dim, n_dim, k_dim = shape
        rng = np.random.default_rng(seed)
        a = make_bounded_normal(rng, (batch, m_dim, k_dim), scale)
        b = make_bounded_normal(rng, (batch, k_dim, n_dim), scale)
        out = sgemm_fp16_cube_ref(a, b, s_a=s_a, s_b=s_b)
        gold = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        assert out.shape == (batch, m_dim, n_dim)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, gold, rtol=1e-4, atol=1e-5)


def test_near_fp16_limit_and_mixed_sign():
    rng = np.random.default_rng(10)
    a_lim = make_near_limit(rng, (1, 64, 64), 2.0)
    b_lim = make_near_limit(rng, (1, 64, 64), 2.0)
    out_lim = sgemm_fp16_cube_ref(a_lim, b_lim, s_a=11, s_b=11)
    gold_lim = (a_lim.astype(np.float64) @ b_lim.astype(np.float64)).astype(np.float32)
    assert np.all(np.isfinite(out_lim))
    np.testing.assert_allclose(out_lim, gold_lim, rtol=1e-4, atol=1e-4)

    a_mix = make_bounded_normal(rng, (2, 64, 64), 0.1)
    b_mix = make_bounded_normal(rng, (2, 64, 64), 0.1)
    a_mix.flat[0] = np.float32(0.1)
    a_mix.flat[1] = np.float32(-0.1)
    b_mix.flat[0] = np.float32(-0.1)
    b_mix.flat[1] = np.float32(0.1)
    out_mix = sgemm_fp16_cube_ref(a_mix, b_mix, s_a=11, s_b=11)
    gold_mix = (a_mix.astype(np.float64) @ b_mix.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(out_mix, gold_mix, rtol=1e-4, atol=1e-5)


def test_transpose_combinations():
    combos = [(False, False), (False, True), (True, False), (True, True)]
    for transpose_a, transpose_b in combos:
        rng = np.random.default_rng(13)
        a_base = make_bounded_normal(rng, (2, 32, 64), 0.1)
        b_base = make_bounded_normal(rng, (2, 64, 48), 0.1)
        a_raw = np.swapaxes(a_base, -1, -2) if transpose_a else a_base
        b_raw = np.swapaxes(b_base, -1, -2) if transpose_b else b_base
        out = sgemm_fp16_cube_ref(
            a_raw, b_raw, s_a=11, s_b=11, transpose_a=transpose_a, transpose_b=transpose_b
        )
        gold = (a_base.astype(np.float64) @ b_base.astype(np.float64)).astype(np.float32)
        assert out.shape == (2, 32, 48)
        np.testing.assert_allclose(out, gold, rtol=1e-4, atol=1e-5)


def test_outer_product_k1_and_2d_rank():
    rng = np.random.default_rng(11)
    a_k1 = make_bounded_normal(rng, (1, 128, 1), 0.1)
    b_k1 = make_bounded_normal(rng, (1, 1, 128), 0.1)
    out_k1 = sgemm_fp16_cube_ref(a_k1, b_k1, s_a=11, s_b=11)
    gold_k1 = (a_k1.astype(np.float64) @ b_k1.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(out_k1, gold_k1, rtol=1e-4, atol=1e-6)

    a_2d = make_bounded_normal(rng, (32, 48), 0.1)
    b_2d = make_bounded_normal(rng, (48, 24), 0.1)
    out_2d = sgemm_fp16_cube_ref(a_2d, b_2d, s_a=11, s_b=11)
    gold_2d = (a_2d.astype(np.float64) @ b_2d.astype(np.float64)).astype(np.float32)
    assert out_2d.shape == (32, 24)
    np.testing.assert_allclose(out_2d, gold_2d, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    test_split_arithmetic_exact_precision()
    test_scaled_and_tail_shapes()
    test_near_fp16_limit_and_mixed_sign()
    test_transpose_combinations()
    test_outer_product_k1_and_2d_rank()

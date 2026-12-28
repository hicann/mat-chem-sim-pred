# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def patch_embed_overlap_ref(x, patch_len=16, stride=8, pad="zero"):
    if x.ndim != 3:
        raise ValueError("x must be 3-D (B, C, L)")
    if patch_len <= 0 or stride <= 0:
        raise ValueError("patch_len and stride must be positive")
    if pad not in ("zero", "last"):
        raise ValueError("pad must be 'zero' or 'last'")
    batch, channels, seq_len = x.shape
    if seq_len < patch_len:
        k = patch_len - seq_len
        if pad == "zero":
            fill = np.zeros((batch, channels, k), dtype=x.dtype)
        else:
            fill = np.repeat(x[..., -1:], k, axis=-1)
        xs = np.concatenate([x, fill], axis=-1)
        num_p = 1
        mask = np.zeros((batch, channels, num_p), dtype=np.int8)
    else:
        xs = x
        num_p = (seq_len - patch_len) // stride + 1
        mask = np.ones((batch, channels, num_p), dtype=np.int8)
    idx = np.arange(num_p)[:, None] * stride + np.arange(patch_len)[None, :]
    z = xs[..., idx]
    return z.astype(np.float32), mask


def patch_embed_overlap_scalar_loop(x, patch_len, stride, pad):
    batch, channels, seq_len = x.shape
    if seq_len < patch_len:
        z = np.empty((batch, channels, 1, patch_len), dtype=np.float32)
        mask = np.zeros((batch, channels, 1), dtype=np.int8)
        for b in range(batch):
            for c in range(channels):
                fill_val = 0.0 if pad == "zero" else float(x[b, c, seq_len - 1])
                z[b, c, 0, :seq_len] = x[b, c, :]
                z[b, c, 0, seq_len:] = fill_val
        return z, mask
    num_p = (seq_len - patch_len) // stride + 1
    z = np.empty((batch, channels, num_p, patch_len), dtype=np.float32)
    mask = np.ones((batch, channels, num_p), dtype=np.int8)
    for p in range(num_p):
        start = p * stride
        z[:, :, p, :] = x[:, :, start:start + patch_len]
    return z, mask


SUITE_CASES = [
    ("01_divisible", 1, 1, 8, 4, 4, "zero", True, 0, 0),
    ("02_overlap", 2, 1, 10, 4, 3, "zero", False, 0, 1),
    ("03_tail_drop", 2, 1, 11, 4, 3, "zero", False, 0, 2),
    ("04_non_overlap", 4, 2, 64, 8, 8, "zero", False, 0, 3),
    ("05_pad_last", 1, 1, 2, 4, 2, "last", True, 0, 4),
    ("06_pad_zero", 1, 1, 3, 8, 2, "zero", False, 0, 5),
    ("07_stride1", 2, 1, 64, 8, 1, "zero", False, 0, 6),
    ("08_asymmetric", 3, 5, 37, 6, 4, "zero", False, 0, 7),
    ("09_min_len", 1, 1, 1, 4, 2, "last", False, 0, 8),
    ("10_with_nan", 2, 2, 16, 4, 4, "zero", False, 2, 9),
    ("11_perf_scaled", 16, 8, 336, 16, 8, "zero", False, 0, 10),
    ("12_long_seq", 8, 1, 2048, 32, 16, "zero", False, 0, 11),
    ("13_single_512", 8, 4, 512, 512, 512, "zero", False, 0, 12),
    ("14_unaligned_c63", 5, 63, 97, 8, 3, "zero", False, 0, 13),
    ("15_single_32", 4, 2, 32, 32, 32, "zero", False, 0, 14),
]


def _make_input(batch, channels, seq_len, use_arange, inject_nan, seed):
    rng = np.random.default_rng(seed)
    if use_arange:
        x = np.arange(batch * channels * seq_len, dtype=np.float32).reshape(batch, channels, seq_len)
    else:
        x = rng.standard_normal((batch, channels, seq_len), dtype=np.float32)
    for _ in range(inject_nan):
        bi = int(rng.integers(0, batch))
        ci = int(rng.integers(0, channels))
        li = int(rng.integers(0, seq_len))
        x[bi, ci, li] = np.nan
    return x


def test_suite_cases():
    for cid, batch, channels, seq_len, patch_len, stride, pad, use_arange, inject_nan, seed in SUITE_CASES:
        x = _make_input(batch, channels, seq_len, use_arange, inject_nan, seed)
        z_vec, m_vec = patch_embed_overlap_ref(x, patch_len=patch_len, stride=stride, pad=pad)
        z_ref, m_ref = patch_embed_overlap_scalar_loop(x, patch_len=patch_len, stride=stride, pad=pad)
        expected_p = 1 if seq_len < patch_len else (seq_len - patch_len) // stride + 1
        assert z_vec.shape == (batch, channels, expected_p, patch_len), cid
        assert z_vec.dtype == np.float32, cid
        assert m_vec.shape == (batch, channels, expected_p), cid
        assert m_vec.dtype == np.int8, cid
        np.testing.assert_array_equal(m_vec, m_ref)
        np.testing.assert_allclose(z_vec, z_ref, rtol=0.0, atol=0.0, equal_nan=True)


def test_pad_last_exact_values():
    x = np.array([[[10.0, 20.0]]], dtype=np.float32)
    z, mask = patch_embed_overlap_ref(x, patch_len=4, stride=2, pad="last")
    np.testing.assert_array_equal(z, np.array([[[[10.0, 20.0, 20.0, 20.0]]]], dtype=np.float32))
    np.testing.assert_array_equal(mask, np.zeros((1, 1, 1), dtype=np.int8))


def test_pad_zero_multi_row():
    x = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    z, mask = patch_embed_overlap_ref(x, patch_len=8, stride=4, pad="zero")
    assert z.shape == (2, 2, 1, 8)
    np.testing.assert_array_equal(z[:, :, 0, :3], x)
    np.testing.assert_array_equal(z[:, :, 0, 3:], np.zeros((2, 2, 5), dtype=np.float32))
    np.testing.assert_array_equal(mask, np.zeros((2, 2, 1), dtype=np.int8))


def test_tail_drop_exact():
    x = np.arange(11, dtype=np.float32).reshape(1, 1, 11)
    z, mask = patch_embed_overlap_ref(x, patch_len=4, stride=3, pad="zero")
    expected = np.array([[[[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]]], dtype=np.float32)
    np.testing.assert_array_equal(z, expected)
    np.testing.assert_array_equal(mask, np.ones((1, 1, 3), dtype=np.int8))


def test_perf_shape_contract():
    batch, channels, seq_len, patch_len, stride = 2048, 8, 336, 16, 8
    num_p = (seq_len - patch_len) // stride + 1
    assert num_p == 41
    sample_x = np.arange(2 * channels * seq_len, dtype=np.float32).reshape(2, channels, seq_len)
    z, mask = patch_embed_overlap_ref(sample_x, patch_len=patch_len, stride=stride, pad="zero")
    assert z.shape == (2, channels, num_p, patch_len)
    assert mask.shape == (2, channels, num_p)
    assert int(mask.min()) == 1 and int(mask.max()) == 1


def _assert_raises_value_error(fn):
    raised = False
    try:
        fn()
    except ValueError:
        raised = True
    assert raised


def test_invalid_inputs():
    x = np.zeros((1, 1, 8), dtype=np.float32)
    _assert_raises_value_error(lambda: patch_embed_overlap_ref(x, patch_len=0, stride=4, pad="zero"))
    _assert_raises_value_error(lambda: patch_embed_overlap_ref(x, patch_len=4, stride=0, pad="zero"))
    _assert_raises_value_error(lambda: patch_embed_overlap_ref(x, patch_len=4, stride=4, pad="reflect"))
    _assert_raises_value_error(
        lambda: patch_embed_overlap_ref(np.zeros((2, 8), dtype=np.float32), patch_len=4, stride=4, pad="zero")
    )


if __name__ == "__main__":
    test_suite_cases()
    test_pad_last_exact_values()
    test_pad_zero_multi_row()
    test_tail_drop_exact()
    test_perf_shape_contract()
    test_invalid_inputs()

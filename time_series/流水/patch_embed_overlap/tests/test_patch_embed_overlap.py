# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for PatchEmbedOverlap."""

import numpy as np
import pytest


def patch_embed_overlap_ref(x: np.ndarray, patch_len: int, stride: int, pad_mode: int = 0):
    if x.ndim != 3:
        raise ValueError(f"x must be 3D [B, C, L], got shape {x.shape}")
    if patch_len <= 0 or stride <= 0 or pad_mode not in (0, 1):
        raise ValueError("patch_len > 0, stride > 0, and pad_mode in {0, 1} required")
    b, c, seq_len = x.shape
    if seq_len < patch_len:
        pad_k = patch_len - seq_len
        if pad_mode == 0:
            fill = np.zeros((b, c, pad_k), dtype=x.dtype)
        else:
            fill = np.repeat(x[..., -1:], pad_k, axis=-1)
        xs = np.concatenate([x, fill], axis=-1)
        p = 1
        mask = np.zeros((b, c, p), dtype=np.uint8)
    else:
        xs = x
        p = (seq_len - patch_len) // stride + 1
        mask = np.ones((b, c, p), dtype=np.uint8)
    idx = np.arange(p, dtype=np.int64)[:, None] * stride + np.arange(patch_len, dtype=np.int64)[None, :]
    z = xs[..., idx]
    return z.astype(np.float32, copy=False), mask


def test_deterministic_divisible_and_short_pad():
    x = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    z, mask = patch_embed_overlap_ref(x, patch_len=4, stride=4, pad_mode=0)
    np.testing.assert_array_equal(z, np.array([[[[0, 1, 2, 3], [4, 5, 6, 7]]]], dtype=np.float32))
    np.testing.assert_array_equal(mask, np.ones((1, 1, 2), dtype=np.uint8))

    x_short = np.array([[[1.0, 5.0]]], dtype=np.float32)
    z_last, m_last = patch_embed_overlap_ref(x_short, patch_len=4, stride=2, pad_mode=1)
    np.testing.assert_array_equal(z_last, np.array([[[[1.0, 5.0, 5.0, 5.0]]]], dtype=np.float32))
    np.testing.assert_array_equal(m_last, np.zeros((1, 1, 1), dtype=np.uint8))


@pytest.mark.parametrize(
    ("b", "c", "seq_len", "patch_len", "stride", "pad_mode"),
    [
        (2, 1, 10, 4, 3, 0),
        (2, 1, 11, 4, 3, 0),
        (4, 2, 64, 8, 8, 0),
        (1, 1, 3, 8, 2, 0),
        (1, 1, 1, 4, 2, 1),
        (3, 5, 37, 6, 4, 0),
        (5, 63, 97, 8, 3, 0),
        (8, 4, 512, 512, 512, 0),
    ],
)
def test_random_shapes_and_nan(b, c, seq_len, patch_len, stride, pad_mode):
    rng = np.random.default_rng(b * 31 + c * 17 + seq_len)
    x = rng.standard_normal((b, c, seq_len)).astype(np.float32)
    x[0, 0, 0] = np.nan
    z, mask = patch_embed_overlap_ref(x, patch_len=patch_len, stride=stride, pad_mode=pad_mode)
    expected_p = 1 if seq_len < patch_len else (seq_len - patch_len) // stride + 1
    assert z.shape == (b, c, expected_p, patch_len)
    assert mask.shape == (b, c, expected_p)
    assert np.isnan(z[0, 0, 0, 0])
    assert int(mask[0, 0, 0]) == (0 if seq_len < patch_len else 1)


@pytest.mark.parametrize(
    ("shape", "patch_len", "stride", "pad_mode"),
    [
        ((4, 8), 4, 2, 0),
        ((1, 1, 8), 0, 2, 0),
        ((1, 1, 8), 4, 0, 0),
        ((1, 1, 8), 4, 2, 2),
    ],
)
def test_invalid_parameters(shape, patch_len, stride, pad_mode):
    x = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValueError):
        patch_embed_overlap_ref(x, patch_len=patch_len, stride=stride, pad_mode=pad_mode)

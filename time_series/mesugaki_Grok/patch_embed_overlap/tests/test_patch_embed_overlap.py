# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for PatchEmbedOverlap."""

import numpy as np
import pytest


def patch_embed_overlap_ref(
    x: np.ndarray, patch_len: int = 16, stride: int = 8, pad: str = "zero"
):
    batch, channels, seq_len = x.shape
    if seq_len < patch_len:
        k = patch_len - seq_len
        if pad == "zero":
            fill = np.zeros(x.shape[:-1] + (k,), dtype=x.dtype)
        else:
            fill = np.repeat(x[..., -1:], k, axis=-1)
        xs = np.concatenate([x, fill], axis=-1)
        num_patches = 1
        mask = np.zeros((batch, channels, num_patches), dtype=np.int8)
    else:
        xs = x
        num_patches = (seq_len - patch_len) // stride + 1
        mask = np.ones((batch, channels, num_patches), dtype=np.int8)
    idx = np.arange(num_patches)[:, None] * stride + np.arange(patch_len)[None, :]
    z = xs[..., idx]
    return z.astype(np.float32), mask


def test_padding_modes_and_nan():
    x = np.array([[[1.0, np.nan, 3.5]]], dtype=np.float32)
    z0, m0 = patch_embed_overlap_ref(x, patch_len=5, stride=2, pad="zero")
    assert z0.shape == (1, 1, 1, 5)
    assert m0.tolist() == [[[0]]]
    assert np.isnan(z0[0, 0, 0, 1])
    assert z0[0, 0, 0, 3] == 0.0 and z0[0, 0, 0, 4] == 0.0

    z1, m1 = patch_embed_overlap_ref(x, patch_len=5, stride=2, pad="last")
    assert m1.tolist() == [[[0]]]
    assert z1[0, 0, 0, 3] == 3.5 and z1[0, 0, 0, 4] == 3.5


@pytest.mark.parametrize(
    "seq_len,patch_len,stride", [(32, 16, 8), (35, 16, 16), (20, 8, 1), (19, 7, 3)]
)
def test_overlap_and_tail_drop(seq_len: int, patch_len: int, stride: int):
    rng = np.random.default_rng(seq_len + patch_len + stride)
    x = rng.normal(size=(2, 3, seq_len)).astype(np.float32)
    z, mask = patch_embed_overlap_ref(x, patch_len=patch_len, stride=stride)
    expected_p = (seq_len - patch_len) // stride + 1
    assert z.shape == (2, 3, expected_p, patch_len)
    assert mask.shape == (2, 3, expected_p)
    assert np.all(mask == 1)
    for p in range(expected_p):
        s0 = p * stride
        s1 = s0 + patch_len
        assert np.array_equal(z[:, :, p, :], x[:, :, s0:s1])

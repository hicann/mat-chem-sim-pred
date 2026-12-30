# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Standalone reference tests for time_series/七七饱/patch_embed_overlap."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF_PATH = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_SPEC = importlib.util.spec_from_file_location(
    "patch_embed_overlap_reference", _REF_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
patch_embed_overlap_ref = _MOD.patch_embed_overlap_ref


def _naive_patch_embed(
    x: np.ndarray, patch_len: int, stride: int, pad_mode: int
) -> tuple[np.ndarray, np.ndarray]:
    batch, channels, length = x.shape
    patches = 1 if length < patch_len else (length - patch_len) // stride + 1
    z = np.empty((batch, channels, patches, patch_len), dtype=np.float32)
    mask = np.full(
        (batch, channels, patches), 0 if length < patch_len else 1, dtype=np.int8
    )
    for b in range(batch):
        for c in range(channels):
            _fill_single_channel(
                x[b, c], z[b, c], length, patches, patch_len, stride, pad_mode
            )
    return z, mask


def _fill_single_channel(
    src: np.ndarray,
    dst: np.ndarray,
    length: int,
    patches: int,
    patch_len: int,
    stride: int,
    pad_mode: int,
) -> None:
    if length < patch_len:
        fill_val = src[length - 1] if pad_mode == 1 else np.float32(0.0)
        for d in range(patch_len):
            dst[0, d] = src[d] if d < length else fill_val
        return
    for p in range(patches):
        start = p * stride
        stop = start + patch_len
        dst[p, :] = src[start:stop]


def test_exact_divisible_non_overlap() -> None:
    x = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    z, mask = patch_embed_overlap_ref(x, patch_len=4, stride=4, pad_mode=0)
    expected = np.array([[[[0, 1, 2, 3], [4, 5, 6, 7]]]], dtype=np.float32)
    np.testing.assert_array_equal(z, expected)
    np.testing.assert_array_equal(mask, np.ones((1, 1, 2), dtype=np.int8))


def test_overlap_and_tail_drop() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 1, 11), dtype=np.float32)
    z, mask = patch_embed_overlap_ref(x, patch_len=4, stride=3, pad_mode="zero")
    ref_z, ref_mask = _naive_patch_embed(x, 4, 3, 0)
    assert z.shape == (2, 1, 3, 4)
    np.testing.assert_array_equal(z, ref_z)
    np.testing.assert_array_equal(mask, ref_mask)


@pytest.mark.parametrize(
    ("length", "patch_len", "pad_mode"),
    [
        (2, 4, 1),
        (3, 8, 0),
        (1, 4, 1),
        (5, 12, "last"),
    ],
)
def test_short_sequence_padding(length: int, patch_len: int, pad_mode: object) -> None:
    x = np.arange(1, length + 1, dtype=np.float32).reshape(1, 1, length)
    z, mask = patch_embed_overlap_ref(
        x, patch_len=patch_len, stride=2, pad_mode=pad_mode
    )
    mode_int = 1 if pad_mode in (1, "last") else 0
    ref_z, ref_mask = _naive_patch_embed(x, patch_len, 2, mode_int)
    assert z.shape == (1, 1, 1, patch_len)
    np.testing.assert_array_equal(z, ref_z)
    np.testing.assert_array_equal(mask, ref_mask)
    assert np.all(mask == 0)


@pytest.mark.parametrize(
    ("shape", "patch_len", "stride"),
    [
        ((2, 1, 64), 8, 1),
        ((3, 5, 37), 6, 4),
        ((8, 4, 512), 512, 512),
        ((5, 63, 97), 8, 3),
        ((16, 8, 336), 16, 8),
        ((4, 1, 2048), 32, 16),
    ],
)
def test_multi_path_shapes(
    shape: tuple[int, int, int], patch_len: int, stride: int
) -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal(shape, dtype=np.float32)
    z, mask = patch_embed_overlap_ref(x, patch_len=patch_len, stride=stride, pad_mode=0)
    ref_z, ref_mask = _naive_patch_embed(x, patch_len, stride, 0)
    assert z.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(z, ref_z)
    np.testing.assert_array_equal(mask, ref_mask)


def test_nan_passthrough() -> None:
    x = np.arange(64, dtype=np.float32).reshape(2, 2, 16)
    x[0, 1, 5] = np.nan
    x[1, 0, 12] = np.nan
    z, mask = patch_embed_overlap_ref(x, patch_len=4, stride=4, pad_mode=0)
    ref_z, ref_mask = _naive_patch_embed(x, 4, 4, 0)
    assert np.array_equal(z, ref_z, equal_nan=True)
    np.testing.assert_array_equal(mask, ref_mask)


def test_invalid_inputs_raise() -> None:
    x = np.zeros((1, 1, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        patch_embed_overlap_ref(x, patch_len=1, stride=1)
    with pytest.raises(ValueError):
        patch_embed_overlap_ref(x, patch_len=4, stride=5)
    with pytest.raises(ValueError):
        patch_embed_overlap_ref(x, patch_len=4, stride=2, pad_mode=2)
    with pytest.raises(ValueError):
        patch_embed_overlap_ref(x.astype(np.float16), patch_len=4, stride=2)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Standalone NumPy reference for PatchEmbedOverlap."""

from __future__ import annotations

import numpy as np

PAD_ZERO = 0
PAD_LAST = 1
MAX_BATCH = 4096
MAX_CHANNELS = 64
MAX_LENGTH = 4096
MIN_PATCH_LEN = 2
MAX_PATCH_LEN = 512
MAX_OUT_ELEMENTS = 1 << 27


def _normalize_pad_mode(pad_mode: int | str) -> int:
    if isinstance(pad_mode, str):
        if pad_mode == "zero":
            return PAD_ZERO
        if pad_mode == "last":
            return PAD_LAST
        raise ValueError(f"Unsupported pad mode: {pad_mode}")
    if pad_mode in (PAD_ZERO, PAD_LAST):
        return int(pad_mode)
    raise ValueError(f"Unsupported pad mode: {pad_mode}")


def _validate_inputs(
    arr: np.ndarray, patch_len: int, stride: int
) -> tuple[int, int, int]:
    if arr.ndim != 3 or arr.dtype != np.float32:
        raise ValueError("x must be a 3-D float32 array with shape [B, C, L]")
    batch, channels, length = arr.shape
    if batch <= 0 or batch > MAX_BATCH:
        raise ValueError(f"Invalid batch size: {batch}")
    if channels <= 0 or channels > MAX_CHANNELS:
        raise ValueError(f"Invalid channel count: {channels}")
    if length < 1 or length > MAX_LENGTH:
        raise ValueError(f"Invalid sequence length: {length}")
    if patch_len < MIN_PATCH_LEN or patch_len > MAX_PATCH_LEN:
        raise ValueError(f"Invalid patch_len: {patch_len}")
    if stride < 1 or stride > patch_len:
        raise ValueError(f"Invalid stride={stride} for patch_len={patch_len}")
    return batch, channels, length


def patch_embed_overlap_ref(
    x: np.ndarray,
    patch_len: int = 16,
    stride: int = 8,
    pad_mode: int | str = PAD_ZERO,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract overlapping patches from [B, C, L] time series into [B, C, P, D]."""
    arr = np.asarray(x)
    batch, channels, length = _validate_inputs(arr, patch_len, stride)
    mode = _normalize_pad_mode(pad_mode)

    if length < patch_len:
        pad_count = patch_len - length
        fill = (
            np.zeros((batch, channels, pad_count), dtype=np.float32)
            if mode == PAD_ZERO
            else np.repeat(arr[..., -1:], pad_count, axis=-1)
        )
        padded = np.concatenate([arr, fill], axis=-1)
        patches = 1
        pad_mask = np.zeros((batch, channels, patches), dtype=np.int8)
    else:
        padded = arr
        patches = (length - patch_len) // stride + 1
        pad_mask = np.ones((batch, channels, patches), dtype=np.int8)

    if batch * channels * patches * patch_len > MAX_OUT_ELEMENTS:
        raise ValueError("Output tensor exceeds 2^27 elements limit")

    idx = (
        np.arange(patches, dtype=np.int64)[:, None] * stride
        + np.arange(patch_len, dtype=np.int64)[None, :]
    )
    z = np.ascontiguousarray(padded[..., idx], dtype=np.float32)
    return z, pad_mask

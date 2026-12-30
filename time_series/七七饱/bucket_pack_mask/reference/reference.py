# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for BucketPackMask."""

from __future__ import annotations

import numpy as np


def _validate_inputs(
    seqs: np.ndarray,
    offsets: np.ndarray,
    boundaries: np.ndarray,
) -> tuple[int, int, int]:
    if seqs.ndim != 2 or seqs.dtype not in (np.float32, np.float16):
        raise ValueError(f"seqs must be 2D float32/float16, got {seqs.shape} {seqs.dtype}")
    if offsets.ndim != 1 or offsets.dtype != np.int32 or offsets.size < 1:
        raise ValueError(f"offsets must be non-empty 1D int32, got {offsets.shape} {offsets.dtype}")
    if boundaries.ndim != 1 or boundaries.dtype != np.int32:
        raise ValueError(f"boundaries must be 1D int32, got {boundaries.shape} {boundaries.dtype}")
    if boundaries.size < 1 or boundaries.size > 16:
        raise ValueError(f"boundaries length must be in [1, 16], got {boundaries.size}")
    if np.any(boundaries <= 0) or np.any(np.diff(boundaries) <= 0):
        raise ValueError("boundaries must be strictly increasing positive int32 values")
    if int(offsets[0]) != 0 or int(offsets[-1]) != seqs.shape[0]:
        raise ValueError("offsets must start at 0 and end at seqs.shape[0]")
    if np.any(np.diff(offsets) < 0):
        raise ValueError("offsets must be non-decreasing")
    return int(offsets.size - 1), int(seqs.shape[1]), int(boundaries.size)


def _assign_buckets(
    offsets: np.ndarray, boundaries: np.ndarray
) -> tuple[list[list[tuple[int, int, int]]], np.ndarray]:
    batch = int(offsets.size - 1)
    k_num = int(boundaries.size)
    buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(k_num)]
    counts = np.zeros(k_num, dtype=np.int64)
    for b in range(batch):
        s0 = int(offsets[b])
        s1 = int(offsets[b + 1])
        length = s1 - s0
        if length <= 0:
            continue
        for k in range(k_num):
            if length <= int(boundaries[k]):
                buckets[k].append((b, s0, length))
                counts[k] += length
                break
    return buckets, counts


def bucket_pack_mask_ref(
    seqs: np.ndarray,
    offsets: np.ndarray,
    boundaries: np.ndarray,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack variable-length CSR sequences into length buckets with validity mask."""
    batch, channels, k_num = _validate_inputs(seqs, offsets, boundaries)
    buckets, counts = _assign_buckets(offsets, boundaries)
    active = [k for k in range(k_num) if counts[k] > 0]
    inverse = np.full((batch,), -1, dtype=np.int32)
    if not active:
        return (
            np.empty((0, 0, channels), dtype=seqs.dtype),
            np.empty((0, 0), dtype=np.int8),
            inverse,
            np.empty((0,), dtype=np.int32),
        )

    groups = len(active)
    cap = int(max(counts[k] for k in active))
    pad_scalar = np.asarray(pad_value, dtype=seqs.dtype)
    packed = np.full((groups, cap, channels), pad_scalar, dtype=seqs.dtype)
    mask = np.zeros((groups, cap), dtype=np.int8)
    caps = np.empty((groups,), dtype=np.int32)

    for g, k in enumerate(active):
        cur = 0
        for b, s0, length in buckets[k]:
            s1 = s0 + length
            stop = cur + length
            packed[g, cur:stop, :] = seqs[s0:s1, :]
            mask[g, cur:stop] = 1
            inverse[b] = g * cap + cur
            cur = stop
        caps[g] = cur
    return packed, mask, inverse, caps

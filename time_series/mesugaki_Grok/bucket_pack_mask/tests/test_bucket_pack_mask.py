# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for BucketPackMask."""

import numpy as np
import pytest


def _assign_buckets(lens: list[int], boundaries: list[int]) -> list[int]:
    groups = []
    for lb in lens:
        if lb == 0:
            groups.append(-1)
            continue
        gb = -1
        for k, bound in enumerate(boundaries):
            if lb <= bound:
                gb = k
                break
        groups.append(gb)
    return groups


def bucket_pack_mask_ref(
    seqs: np.ndarray,
    offsets: np.ndarray,
    boundaries: list[int],
    pad_value: float = 0.0,
):
    batch = len(offsets) - 1
    lens = [int(offsets[b + 1] - offsets[b]) for b in range(batch)]
    groups = _assign_buckets(lens, boundaries)
    used = sorted({g for g in groups if g >= 0})
    remap = {k: i for i, k in enumerate(used)}
    num_buckets = len(used)
    caps = [0] * num_buckets
    for b in range(batch):
        if groups[b] >= 0:
            caps[remap[groups[b]]] += lens[b]
    cap = max(caps) if caps else 0
    channels = seqs.shape[1] if seqs.ndim == 2 else 0
    packed = np.full((num_buckets, cap, channels), pad_value, dtype=seqs.dtype)
    mask = np.zeros((num_buckets, cap), dtype=np.int8)
    inverse = np.full((batch,), -1, dtype=np.int32)
    row = [0] * num_buckets
    for b in range(batch):
        if groups[b] < 0:
            continue
        j = remap[groups[b]]
        r0 = row[j]
        n = lens[b]
        if n:
            src0 = int(offsets[b])
            src1 = src0 + n
            dst1 = r0 + n
            packed[j, r0:dst1, :] = seqs[src0:src1, :]
            mask[j, r0:dst1] = 1
        inverse[b] = j * cap + r0
        row[j] = r0 + n
    return packed, mask, inverse, np.array(caps, dtype=np.int32)


def test_boundary_equality_zero_and_overflow():
    rng = np.random.default_rng(11)
    lens = [0, 4, 2, 10, 4]
    offsets = np.cumsum([0] + lens, dtype=np.int32)
    seqs = rng.normal(size=(int(offsets[-1]), 3)).astype(np.float32)
    packed, mask, inverse, caps = bucket_pack_mask_ref(
        seqs, offsets, boundaries=[2, 4], pad_value=-1.5
    )
    assert packed.shape == (2, 8, 3)
    assert caps.tolist() == [2, 8]
    assert inverse[0] == -1 and inverse[3] == -1
    assert inverse[2] == 0
    assert inverse[1] == 8 and inverse[4] == 12
    assert np.all(packed[mask == 0] == np.float32(-1.5))


def test_all_empty_and_nan_fp16():
    offsets = np.array([0, 0, 0], dtype=np.int32)
    seqs = np.zeros((0, 4), dtype=np.float32)
    packed, mask, inverse, caps = bucket_pack_mask_ref(seqs, offsets, [4, 8])
    assert packed.shape == (0, 0, 4)
    assert mask.shape == (0, 0)
    assert caps.shape == (0,)
    assert inverse.tolist() == [-1, -1]

    seqs16 = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]], dtype=np.float16)
    off16 = np.array([0, 2, 3], dtype=np.int32)
    p16, m16, inv16, c16 = bucket_pack_mask_ref(seqs16, off16, [2, 4])
    assert p16.dtype == np.float16
    assert c16.tolist() == [3]
    assert inv16.tolist() == [0, 2]
    assert np.all(m16 == 1)
    assert np.isnan(p16[0, 0, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_row_coverage_and_scatter_invariants(dtype):
    rng = np.random.default_rng(99)
    lens = [3, 7, 1, 15, 2, 6, 12]
    offsets = np.cumsum([0] + lens, dtype=np.int32)
    seqs = rng.uniform(-5.0, 5.0, size=(int(offsets[-1]), 5)).astype(dtype)
    packed, mask, inverse, caps = bucket_pack_mask_ref(seqs, offsets, [4, 8, 16])
    cap = packed.shape[1]
    assert int(caps.sum()) == sum(lens)
    assert int(mask.sum()) == sum(lens)
    for b, lb in enumerate(lens):
        j = int(inverse[b]) // cap
        r0 = int(inverse[b]) % cap
        s0 = int(offsets[b])
        s1 = s0 + lb
        r1 = r0 + lb
        assert np.array_equal(packed[j, r0:r1, :], seqs[s0:s1, :])

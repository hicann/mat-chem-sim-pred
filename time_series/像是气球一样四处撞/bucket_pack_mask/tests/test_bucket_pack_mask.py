# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
from reference import bucket_pack_mask_ref


def test_deterministic_multi_bucket_with_zero_and_over_bound():
    seqs = np.arange(20 * 3, dtype=np.float32).reshape(20, 3)
    offsets = np.array([0, 2, 2, 7, 10, 20], dtype=np.int32)
    boundaries = np.array([4, 8], dtype=np.int32)
    packed, mask, inverse, caps = bucket_pack_mask_ref(seqs, offsets, boundaries, pad_value=-1.5)

    assert packed.shape == (2, 5, 3)
    assert mask.shape == (2, 5)
    np.testing.assert_array_equal(caps, np.array([5, 5], dtype=np.int32))
    np.testing.assert_array_equal(inverse, np.array([0, -1, 5, 2, -1], dtype=np.int32))
    np.testing.assert_array_equal(mask, np.ones((2, 5), dtype=np.int8))
    np.testing.assert_array_equal(packed[0, 0:2], seqs[0:2])
    np.testing.assert_array_equal(packed[0, 2:5], seqs[7:10])
    np.testing.assert_array_equal(packed[1, 0:5], seqs[2:7])


def test_padding_mask_and_nan_passthrough():
    seqs = np.arange(9 * 4, dtype=np.float32).reshape(9, 4)
    seqs[1, 2] = np.nan
    offsets = np.array([0, 2, 9], dtype=np.int32)
    boundaries = np.array([3, 8], dtype=np.int32)
    packed, mask, inverse, caps = bucket_pack_mask_ref(seqs, offsets, boundaries, pad_value=-2.25)

    assert packed.shape == (2, 7, 4)
    np.testing.assert_array_equal(caps, np.array([2, 7], dtype=np.int32))
    np.testing.assert_array_equal(inverse, np.array([0, 7], dtype=np.int32))
    np.testing.assert_array_equal(mask[0], np.array([1, 1, 0, 0, 0, 0, 0], dtype=np.int8))
    np.testing.assert_array_equal(mask[1], np.ones((7,), dtype=np.int8))
    assert np.isnan(packed[0, 1, 2])
    np.testing.assert_array_equal(packed[0, 2:7], np.full((5, 4), -2.25, dtype=np.float32))


def test_empty_groups_when_all_zero_or_over_bound():
    seqs = np.ones((10, 5), dtype=np.float32)
    offsets = np.array([0, 5, 5, 10], dtype=np.int32)
    boundaries = np.array([4], dtype=np.int32)
    packed, mask, inverse, caps = bucket_pack_mask_ref(seqs, offsets, boundaries)

    assert packed.shape == (0, 0, 5)
    assert mask.shape == (0, 0)
    assert caps.shape == (0,)
    np.testing.assert_array_equal(inverse, np.array([-1, -1, -1], dtype=np.int32))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_random_sequences_inverse_roundtrip(dtype):
    rng = np.random.default_rng(2026)
    lengths = rng.integers(0, 20, size=24, dtype=np.int32)
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    seqs = rng.standard_normal((int(offsets[-1]), 11)).astype(dtype)
    boundaries = np.array([4, 8, 16], dtype=np.int32)

    packed, mask, inverse, caps = bucket_pack_mask_ref(seqs, offsets, boundaries, pad_value=1.5)
    groups, cap, _ = packed.shape
    flat = packed.reshape(groups * cap, 11)
    flat_mask = mask.reshape(groups * cap)
    assert int(caps.sum()) == int(flat_mask.sum())
    for b, length in enumerate(lengths):
        s0 = int(offsets[b])
        s1 = s0 + int(length)
        if length == 0 or length > 16:
            assert inverse[b] == -1
        else:
            p0 = int(inverse[b])
            p1 = p0 + int(length)
            np.testing.assert_array_equal(flat[p0:p1], seqs[s0:s1])
            np.testing.assert_array_equal(flat_mask[p0:p1], np.ones((int(length),), dtype=np.int8))


def test_invalid_inputs_rejected():
    seqs = np.zeros((4, 2), dtype=np.float32)
    offsets = np.array([0, 2, 4], dtype=np.int32)
    with pytest.raises(ValueError, match="strictly increasing"):
        bucket_pack_mask_ref(seqs, offsets, np.array([4, 4], dtype=np.int32))
    with pytest.raises(ValueError, match="boundaries length"):
        bucket_pack_mask_ref(seqs, offsets, np.arange(1, 18, dtype=np.int32))
    with pytest.raises(ValueError, match="offsets"):
        bucket_pack_mask_ref(seqs, np.array([0, 3], dtype=np.int32), np.array([4], dtype=np.int32))
    with pytest.raises(ValueError, match="seqs"):
        bucket_pack_mask_ref(np.zeros((4,), dtype=np.float32), offsets, np.array([4], dtype=np.int32))

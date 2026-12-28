# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for BucketPackMask."""

import numpy as np
import pytest


def _find_bucket(seq_len: int, boundaries) -> int:
    if seq_len <= 0:
        return -1
    for bucket_idx, limit in enumerate(boundaries):
        if seq_len <= limit:
            return bucket_idx
    return -1


def _assign_buckets(lengths, boundaries):
    bucket_ids = [_find_bucket(seq_len, boundaries) for seq_len in lengths]
    used_buckets = sorted({bucket_id for bucket_id in bucket_ids if bucket_id >= 0})
    remap = {bucket_id: grp_idx for grp_idx, bucket_id in enumerate(used_buckets)}
    caps = [0] * len(used_buckets)
    for bucket_id, seq_len in zip(bucket_ids, lengths):
        if bucket_id >= 0:
            caps[remap[bucket_id]] += seq_len
    return bucket_ids, remap, caps


def _init_outputs(seqs: np.ndarray, batch: int, caps, pad_value: float):
    num_groups = len(caps)
    cap = max(caps) if caps else 0
    packed = np.full((num_groups, cap, seqs.shape[1]), pad_value, dtype=seqs.dtype)
    mask = np.zeros((num_groups, cap), dtype=np.uint8)
    inverse = np.full((batch,), -1, dtype=np.int32)
    return packed, mask, inverse


def _write_seq(outputs, seqs: np.ndarray, dst_loc, src_span):
    idx, grp_idx, dst_row = dst_loc
    src_row, seq_len = src_span
    outputs[0][grp_idx, dst_row:dst_row + seq_len, :] = seqs[src_row:src_row + seq_len, :]
    outputs[1][grp_idx, dst_row:dst_row + seq_len] = 1
    outputs[2][idx] = grp_idx * outputs[0].shape[1] + dst_row


def _fill_sequences(seqs: np.ndarray, offsets: np.ndarray, bucket_ids, remap, outputs):
    cursors = [0] * outputs[0].shape[0]
    for idx, bucket_id in enumerate(bucket_ids):
        if bucket_id >= 0:
            grp_idx = remap[bucket_id]
            src_row = int(offsets[idx])
            seq_len = int(offsets[idx + 1]) - src_row
            _write_seq(outputs, seqs, (idx, grp_idx, cursors[grp_idx]), (src_row, seq_len))
            cursors[grp_idx] += seq_len


def bucket_pack_mask_ref(seqs: np.ndarray, offsets: np.ndarray, boundaries, pad_value: float = 0.0):
    if seqs.ndim != 2 or offsets.ndim != 1:
        raise ValueError("invalid inputs for BucketPackMask")
    if len(offsets) < 2 or len(boundaries) == 0:
        raise ValueError("invalid inputs for BucketPackMask")
    batch = len(offsets) - 1
    lengths = [int(offsets[idx + 1] - offsets[idx]) for idx in range(batch)]
    bucket_ids, remap, caps = _assign_buckets(lengths, boundaries)
    outputs = _init_outputs(seqs, batch, caps, pad_value)
    _fill_sequences(seqs, offsets, bucket_ids, remap, outputs)
    return outputs[0], outputs[1], outputs[2], np.array(caps, dtype=np.int32)


def test_deterministic_two_buckets():
    seqs = np.arange(1, 17, dtype=np.float32).reshape(16, 1)
    offsets = np.array([0, 3, 8, 10, 16], dtype=np.int32)
    packed, mask, inv, caps = bucket_pack_mask_ref(seqs, offsets, [4, 8], pad_value=-1.0)
    assert packed.shape == (2, 11, 1)
    np.testing.assert_array_equal(caps, [5, 11])
    np.testing.assert_array_equal(inv, [0, 11, 3, 16])
    assert int(mask.sum()) == 16


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_drop_and_pad(dtype):
    seqs = np.ones((15, 4), dtype=dtype)
    offsets = np.array([0, 2, 12, 15, 15], dtype=np.int32)
    packed, mask, inv, caps = bucket_pack_mask_ref(seqs, offsets, [4], pad_value=-2.0)
    assert packed.shape == (1, 5, 4)
    np.testing.assert_array_equal(inv, [0, -1, 2, -1])
    np.testing.assert_array_equal(caps, [5])
    assert int(mask.sum()) == 5


def test_invalid():
    with pytest.raises(ValueError):
        bucket_pack_mask_ref(np.zeros((4, 2), np.float32), np.array([0], np.int32), [4])

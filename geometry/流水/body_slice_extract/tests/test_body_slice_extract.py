# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for BodySliceExtract."""

import numpy as np
import pytest


def body_slice_extract_ref(x: np.ndarray, starts: np.ndarray, sizes: np.ndarray, steps: np.ndarray,
                           pad_mode: int = 0, pad_value: float = 0.0) -> np.ndarray:
    bad_rank = x.ndim != 4 or starts.ndim != 2 or starts.shape[1] != 3
    if bad_rank or sizes.shape != starts.shape or steps.shape != starts.shape:
        raise ValueError("invalid tensor shapes for BodySliceExtract")
    b, d1, d2, d3 = x.shape
    if pad_mode not in (0, 1):
        raise ValueError("pad_mode must be 0 (crop) or 1 (pad)")
    s1, s2, s3 = int(sizes[0, 0]), int(sizes[0, 1]), int(sizes[0, 2])
    out = np.full((b, s1, s2, s3), pad_value, dtype=x.dtype)
    dims = (d1, d2, d3)
    for bi in range(b):
        st = [int(starts[bi, a]) for a in range(3)]
        sp = [int(steps[bi, a]) for a in range(3)]
        for a in range(3):
            if st[a] < 0:
                st[a] += dims[a]
            if pad_mode == 0 and st[a] < 0:
                st[a] = 0
        idx0 = st[0] + np.arange(s1) * sp[0]
        idx1 = st[1] + np.arange(s2) * sp[1]
        idx2 = st[2] + np.arange(s3) * sp[2]
        m0 = (idx0 >= 0) & (idx0 < d1)
        m1 = (idx1 >= 0) & (idx1 < d2)
        m2 = (idx2 >= 0) & (idx2 < d3)
        if m0.any() and m1.any() and m2.any():
            out[np.ix_([bi], np.nonzero(m0)[0], np.nonzero(m1)[0], np.nonzero(m2)[0])] = x[
                np.ix_([bi], idx0[m0], idx1[m1], idx2[m2])
            ]
    return out


def test_crop_and_pad_exact():
    x = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4)
    st = np.array([[1, 1, 1]], dtype=np.int32)
    sz = np.array([[2, 2, 2]], dtype=np.int32)
    sp = np.array([[1, 1, 1]], dtype=np.int32)
    y = body_slice_extract_ref(x, st, sz, sp, pad_mode=0)
    np.testing.assert_array_equal(y, x[:, 1:3, 1:3, 1:3])

    st_oob = np.array([[-1, 2, 3]], dtype=np.int32)
    y_pad = body_slice_extract_ref(x, st_oob, sz, sp, pad_mode=1, pad_value=-7.0)
    assert y_pad[0, 0, 0, 0] == x[0, 3, 2, 3]
    assert y_pad[0, 1, 0, 0] == -7.0


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_strided_and_negative_step(dtype):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 8, 8, 8)).astype(dtype)
    st = np.array([[6, 6, 6], [5, 5, 5]], dtype=np.int32)
    sz = np.array([[4, 4, 4], [4, 4, 4]], dtype=np.int32)
    sp = np.array([[-1, -1, -1], [-1, -1, -1]], dtype=np.int32)
    y = body_slice_extract_ref(x, st, sz, sp, pad_mode=1, pad_value=1.5)
    assert y.shape == (2, 4, 4, 4) and y.dtype == dtype


def test_invalid():
    with pytest.raises(ValueError):
        body_slice_extract_ref(np.zeros((1, 4, 4, 4), np.float32), np.zeros((1, 3), np.int32),
                               np.ones((1, 3), np.int32), np.ones((1, 3), np.int32), pad_mode=2)

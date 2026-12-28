# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for SlidingWindowGather."""

import numpy as np
import pytest


def sliding_window_gather_ref(
    x: np.ndarray, win: int = 1024, stride: int = 256, dilation: int = 1
):
    num_steps, channels = x.shape
    span = (win - 1) * dilation + 1
    num_win = (num_steps - span) // stride + 1 if num_steps >= span else 0
    idx = np.arange(num_win)[:, None] * stride + np.arange(win)[None, :] * dilation
    out = x[idx.reshape(-1), :].reshape(num_win, win, channels)
    return out.astype(x.dtype), idx.astype(np.int32)


def test_empty_output_and_win1_and_nan():
    x = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    out_empty, idx_empty = sliding_window_gather_ref(x, win=3, stride=1, dilation=2)
    assert out_empty.shape == (0, 3, 2)
    assert idx_empty.shape == (0, 3)

    out_w1, idx_w1 = sliding_window_gather_ref(x, win=1, stride=2, dilation=1)
    assert out_w1.shape == (2, 1, 2)
    assert idx_w1.tolist() == [[0], [2]]
    assert np.isnan(out_w1[0, 0, 1])
    assert out_w1[1, 0, 0] == 4.0


@pytest.mark.parametrize(
    "num_steps,channels,win,stride,dilation",
    [(64, 4, 16, 16, 1), (50, 3, 8, 5, 2), (40, 2, 4, 3, 4), (33, 1, 7, 4, 3)],
)
def test_dilated_and_strided_windows(
    num_steps: int, channels: int, win: int, stride: int, dilation: int
):
    rng = np.random.default_rng(num_steps + win + dilation)
    x = rng.normal(size=(num_steps, channels)).astype(np.float32)
    out, idx = sliding_window_gather_ref(x, win=win, stride=stride, dilation=dilation)
    span = (win - 1) * dilation + 1
    expected_p = (num_steps - span) // stride + 1
    assert out.shape == (expected_p, win, channels)
    assert idx.shape == (expected_p, win)
    for p in range(expected_p):
        for i in range(win):
            src = p * stride + i * dilation
            assert int(idx[p, i]) == src
            assert np.array_equal(out[p, i], x[src])

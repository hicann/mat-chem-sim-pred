# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for SlidingWindowGather."""

import numpy as np
import pytest


def sliding_window_gather_ref(x: np.ndarray, win: int, stride: int, dilation: int = 1):
    """Independent NumPy reference for 1D dilated sliding window gather."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [N, C], got shape {x.shape}")
    if win <= 0 or stride <= 0 or dilation <= 0:
        raise ValueError("win, stride, and dilation must be positive integers")
    n, c = x.shape
    span = (win - 1) * dilation + 1
    p = (n - span) // stride + 1 if n >= span else 0
    if p == 0:
        return np.empty((0, win, c), dtype=x.dtype), np.empty((0, win), dtype=np.int32)
    idx = np.arange(p, dtype=np.int64)[:, None] * stride + np.arange(win, dtype=np.int64)[None, :] * dilation
    out = x[idx.reshape(-1), :].reshape(p, win, c)
    return out.astype(x.dtype, copy=False), idx.astype(np.int32)


def test_deterministic_overlap():
    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    out, idx = sliding_window_gather_ref(x, win=4, stride=3, dilation=1)
    expected_idx = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]], dtype=np.int32)
    np.testing.assert_array_equal(idx, expected_idx)
    np.testing.assert_array_equal(out[:, :, 0], expected_idx.astype(np.float32))


def test_deterministic_dilated():
    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    out, idx = sliding_window_gather_ref(x, win=3, stride=2, dilation=4)
    expected_idx = np.array([[0, 4, 8]], dtype=np.int32)
    np.testing.assert_array_equal(idx, expected_idx)
    np.testing.assert_array_equal(out[:, :, 0], expected_idx.astype(np.float32))


@pytest.mark.parametrize(
    ("n", "c", "win", "stride", "dilation", "dtype"),
    [
        (9, 1, 3, 3, 1, np.float32),
        (9, 1, 4, 4, 1, np.float32),
        (20, 2, 4, 4, 1, np.float32),
        (30, 1, 3, 4, 2, np.float32),
        (16, 1, 1, 1, 1, np.float32),
        (1000, 13, 64, 32, 1, np.float32),
        (1000, 1, 8, 16, 1, np.float32),
        (64, 8, 8, 4, 2, np.float16),
    ],
)
def test_random_and_multichannel(n, c, win, stride, dilation, dtype):
    rng = np.random.default_rng(1234 + n + c)
    x = rng.standard_normal((n, c)).astype(dtype)
    out, idx = sliding_window_gather_ref(x, win=win, stride=stride, dilation=dilation)
    span = (win - 1) * dilation + 1
    expected_p = (n - span) // stride + 1
    assert out.shape == (expected_p, win, c)
    assert out.dtype == dtype
    assert idx.shape == (expected_p, win)
    assert idx.dtype == np.int32
    for w in range(expected_p):
        for j in range(win):
            src = w * stride + j * dilation
            assert idx[w, j] == src
            np.testing.assert_array_equal(out[w, j], x[src])


def test_boundary_zero_windows_and_nan_propagation():
    x_short = np.zeros((512, 1), dtype=np.float32)
    out, idx = sliding_window_gather_ref(x_short, win=1024, stride=256, dilation=1)
    assert out.shape == (0, 1024, 1)
    assert idx.shape == (0, 1024)

    x_nan = np.arange(64, dtype=np.float32).reshape(32, 2)
    x_nan[5, 1] = np.nan
    out_nan, _ = sliding_window_gather_ref(x_nan, win=4, stride=2, dilation=1)
    assert np.isnan(out_nan[1, 3, 1])
    assert np.isnan(out_nan[2, 1, 1])


@pytest.mark.parametrize(
    ("shape", "win", "stride", "dilation"),
    [
        ((10,), 4, 1, 1),
        ((10, 2), 0, 1, 1),
        ((10, 2), 4, 0, 1),
        ((10, 2), 4, 1, -1),
    ],
)
def test_invalid_parameters(shape, win, stride, dilation):
    x = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValueError):
        sliding_window_gather_ref(x, win=win, stride=stride, dilation=dilation)

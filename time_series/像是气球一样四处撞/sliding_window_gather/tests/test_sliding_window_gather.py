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
from reference import sliding_window_gather_ref


def _loop_oracle(
    x: np.ndarray, win: int, stride: int, dilation: int
) -> tuple[np.ndarray, np.ndarray]:
    n, c = x.shape
    span = (win - 1) * dilation + 1
    p = (n - span) // stride + 1 if n >= span else 0
    out = np.empty((p, win, c), dtype=np.float32)
    idx = np.empty((p, win), dtype=np.int32)
    for w in range(p):
        for i in range(win):
            src = w * stride + i * dilation
            idx[w, i] = src
            out[w, i, :] = x[src, :]
    return out, idx


def test_deterministic_overlap_and_tail_drop():
    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    out, idx = sliding_window_gather_ref(x, win=4, stride=3, dilation=1)
    expected_idx = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]], dtype=np.int32)
    np.testing.assert_array_equal(idx, expected_idx)
    np.testing.assert_array_equal(out[:, :, 0], expected_idx.astype(np.float32))

    x_tail = np.arange(9, dtype=np.float32).reshape(9, 1)
    out_t, idx_t = sliding_window_gather_ref(x_tail, win=4, stride=4, dilation=1)
    assert out_t.shape == (2, 4, 1)
    np.testing.assert_array_equal(
        idx_t, np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    )


def test_dilation_not_interchangeable_with_stride():
    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    out, idx = sliding_window_gather_ref(x, win=3, stride=2, dilation=4)
    assert out.shape == (1, 3, 1)
    np.testing.assert_array_equal(idx, np.array([[0, 4, 8]], dtype=np.int32))
    np.testing.assert_array_equal(
        out[:, :, 0], np.array([[0.0, 4.0, 8.0]], dtype=np.float32)
    )


def test_empty_output_when_span_exceeds_length():
    x = np.zeros((512, 1), dtype=np.float32)
    out, idx = sliding_window_gather_ref(x, win=1024, stride=256, dilation=1)
    assert out.shape == (0, 1024, 1)
    assert idx.shape == (0, 1024)
    assert out.dtype == np.float32
    assert idx.dtype == np.int32


def test_nan_values_preserved_bit_exact():
    x = np.arange(64, dtype=np.float32).reshape(32, 2)
    x[3, 1] = np.nan
    x[7, 0] = -np.inf
    out, idx = sliding_window_gather_ref(x, win=4, stride=2, dilation=1)
    exp_out, exp_idx = _loop_oracle(x, 4, 2, 1)
    assert np.array_equal(idx, exp_idx)
    assert np.array_equal(out, exp_out, equal_nan=True)


@pytest.mark.parametrize(
    ("n", "c", "win", "stride", "dilation"),
    [
        (20, 2, 4, 4, 1),
        (20, 1, 3, 1, 3),
        (30, 1, 3, 4, 2),
        (16, 1, 1, 1, 1),
        (200, 13, 32, 16, 1),
        (200, 1, 8, 16, 1),
        (512, 8, 64, 16, 1),
    ],
)
def test_random_configurations_match_loop_oracle(n, c, win, stride, dilation):
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((n, c)).astype(np.float32)
    out, idx = sliding_window_gather_ref(x, win=win, stride=stride, dilation=dilation)
    exp_out, exp_idx = _loop_oracle(x, win, stride, dilation)
    assert np.array_equal(idx, exp_idx)
    assert np.array_equal(out, exp_out, equal_nan=True)


def test_invalid_parameters_rejected():
    x = np.zeros((16, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="dilation"):
        sliding_window_gather_ref(x, win=3, stride=1, dilation=65)
    with pytest.raises(ValueError, match="win"):
        sliding_window_gather_ref(x, win=0, stride=1, dilation=1)
    with pytest.raises(ValueError, match="stride"):
        sliding_window_gather_ref(x, win=4, stride=0, dilation=1)
    with pytest.raises(ValueError, match="2D"):
        sliding_window_gather_ref(np.zeros((16,), dtype=np.float32), win=4, stride=1)
    with pytest.raises(ValueError, match="dtype"):
        sliding_window_gather_ref(np.zeros((16, 2), dtype=np.float16), win=4, stride=1)

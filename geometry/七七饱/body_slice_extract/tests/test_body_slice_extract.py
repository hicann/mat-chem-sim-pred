# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
from reference import body_slice_extract_ref


def _axis_coords(start: int, size: int, step: int, dim: int, mode: str) -> list[int]:
    st = start + dim if start < 0 else start
    coords = [st + k * step for k in range(size)]
    if mode == "crop":
        return [c for c in coords if 0 <= c < dim]
    return coords


def _valid_pairs(coords: list[int], limit: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for idx, val in enumerate(coords):
        if 0 <= val < limit:
            pairs.append((idx, val))
    return pairs


def _fill_batch_slice(
    x_batch: np.ndarray,
    axes: list[list[int]],
    pad_value: float,
) -> np.ndarray:
    d1, d2, d3 = x_batch.shape
    sub = np.full(
        (len(axes[0]), len(axes[1]), len(axes[2])), pad_value, dtype=x_batch.dtype
    )
    valid_i = _valid_pairs(axes[0], d1)
    valid_j = _valid_pairs(axes[1], d2)
    valid_k = _valid_pairs(axes[2], d3)
    for (i, ci), (j, cj), (k, ck) in itertools.product(valid_i, valid_j, valid_k):
        sub[i, j, k] = x_batch[ci, cj, ck]
    return sub


def _naive_scalar_reference(
    x: np.ndarray,
    starts: np.ndarray,
    sizes: np.ndarray,
    steps: np.ndarray,
    mode: str,
    pad_value: float,
) -> np.ndarray:
    """Loop-based oracle independent of vectorized indexing."""
    dims = x.shape[1:]
    results = []
    for b in range(x.shape[0]):
        axes = [
            _axis_coords(
                int(starts[b, a]), int(sizes[b, a]), int(steps[b, a]), dims[a], mode
            )
            for a in range(3)
        ]
        results.append(_fill_batch_slice(x[b], axes, pad_value))
    return np.stack(results, axis=0)


def test_deterministic_crop_negative_start_and_reverse_step():
    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    starts = np.array([[0, -1, 3]], dtype=np.int32)
    sizes = np.array([[2, 2, 2]], dtype=np.int32)
    steps = np.array([[1, -1, -2]], dtype=np.int32)
    actual = body_slice_extract_ref(x, starts, sizes, steps, mode="crop")
    expected = np.array([[[[11, 9], [7, 5]], [[23, 21], [19, 17]]]], dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        actual, body_slice_extract_ref(x, starts, sizes, steps, mode=1)
    )


def test_deterministic_pad_partial_oob_and_custom_pad_value():
    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    starts = np.array([[0, 1, 2]], dtype=np.int32)
    sizes = np.array([[2, 3, 4]], dtype=np.int32)
    steps = np.array([[1, 1, 1]], dtype=np.int32)
    actual = body_slice_extract_ref(x, starts, sizes, steps, mode="pad", pad_value=-7.5)
    expected = _naive_scalar_reference(x, starts, sizes, steps, "pad", -7.5)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        actual, body_slice_extract_ref(x, starts, sizes, steps, mode=0, pad_value=-7.5)
    )


def test_pad_all_oob_returns_constant_pad_tensor():
    x = np.ones((1, 2, 2, 4), dtype=np.float32)
    starts = np.array([[5, 0, 0]], dtype=np.int32)
    sizes = np.array([[2, 4, 8]], dtype=np.int32)
    steps = np.array([[1, 1, 1]], dtype=np.int32)
    actual = body_slice_extract_ref(x, starts, sizes, steps, mode="pad", pad_value=3.25)
    np.testing.assert_array_equal(actual, np.full((1, 2, 4, 8), 3.25, dtype=np.float32))


def test_crop_empty_output_when_completely_oob():
    x = np.arange(16, dtype=np.float32).reshape(1, 2, 2, 4)
    starts = np.array([[10, 0, 0]], dtype=np.int32)
    sizes = np.array([[3, 2, 2]], dtype=np.int32)
    steps = np.array([[1, 1, 1]], dtype=np.int32)
    actual = body_slice_extract_ref(x, starts, sizes, steps, mode="crop")
    assert actual.shape == (1, 0, 2, 2)
    assert actual.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("mode", ["pad", "crop"])
def test_random_multibatch_matches_scalar_oracle(dtype, mode):
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((3, 5, 6, 7)).astype(dtype)
    if mode == "crop":
        starts = np.array([[0, 1, 2], [-5, 5, -1], [1, 0, 6]], dtype=np.int32)
        sizes = np.array([[2, 3, 2], [2, 3, 2], [2, 3, 2]], dtype=np.int32)
        steps = np.array([[2, 1, 2], [2, -1, -2], [1, 2, -2]], dtype=np.int32)
    else:
        starts = np.array([[-1, 1, 2], [4, 5, -2], [0, -3, 6]], dtype=np.int32)
        sizes = np.array([[4, 4, 5], [4, 4, 5], [4, 4, 5]], dtype=np.int32)
        steps = np.array([[1, 2, 1], [-1, -2, 2], [2, 1, -2]], dtype=np.int32)
    actual = body_slice_extract_ref(x, starts, sizes, steps, mode=mode, pad_value=-1.25)
    expected = _naive_scalar_reference(x, starts, sizes, steps, mode, -1.25)
    np.testing.assert_array_equal(actual, expected)


def test_nan_and_inf_preserved_bit_exact():
    x = np.array(
        [[[[np.nan, np.inf, -np.inf, -0.0], [1.0, 2.0, 3.0, 4.0]]]], dtype=np.float32
    )
    starts = np.array([[0, 0, 0]], dtype=np.int32)
    sizes = np.array([[1, 2, 4]], dtype=np.int32)
    steps = np.array([[1, 1, 1]], dtype=np.int32)
    actual = body_slice_extract_ref(x, starts, sizes, steps, mode="crop")
    assert np.isnan(actual[0, 0, 0, 0])
    assert np.isposinf(actual[0, 0, 0, 1])
    assert np.isneginf(actual[0, 0, 0, 2])
    assert np.signbit(actual[0, 0, 0, 3])


def test_invalid_inputs_rejected():
    x = np.zeros((1, 2, 2, 2), dtype=np.float32)
    starts = np.zeros((1, 3), dtype=np.int32)
    sizes = np.ones((1, 3), dtype=np.int32)
    with pytest.raises(ValueError, match="steps must not contain 0"):
        body_slice_extract_ref(
            x, starts, sizes, np.array([[1, 0, 1]], dtype=np.int32), mode="crop"
        )
    with pytest.raises(ValueError, match="Unsupported"):
        body_slice_extract_ref(
            x, starts, sizes, np.ones((1, 3), dtype=np.int32), mode="invalid"
        )
    with pytest.raises(ValueError, match="4D"):
        body_slice_extract_ref(
            np.zeros((2, 2, 2), dtype=np.float32), starts, sizes, sizes
        )
    with pytest.raises(ValueError, match="dtype"):
        body_slice_extract_ref(
            np.zeros((1, 2, 2, 2), dtype=np.int32), starts, sizes, sizes
        )

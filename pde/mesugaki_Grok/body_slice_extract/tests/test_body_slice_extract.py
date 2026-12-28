# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and boundary tests for BodySliceExtract."""

import numpy as np
import pytest


def _apply_pad_masks(blk: np.ndarray, fill: list, pad_value: float) -> np.ndarray:
    for d, (idx, dim) in enumerate(fill):
        mask = (idx < 0) | (idx >= dim)
        if mask.any():
            blk = np.moveaxis(blk, d, 0)
            blk[np.where(mask)[0]] = pad_value
            blk = np.moveaxis(blk, 0, d)
    return blk


def _extract_single_body(
    vol: np.ndarray,
    start_row: np.ndarray,
    size_row: np.ndarray,
    step_row: np.ndarray,
    mode: str,
    pad_value: float,
) -> np.ndarray:
    sl, fill = [], []
    for d in range(3):
        dim = vol.shape[d]
        s = int(start_row[d])
        if s < 0:
            s += dim
        idx = s + np.arange(int(size_row[d])) * int(step_row[d])
        if mode == "crop":
            sl.append(idx[(idx >= 0) & (idx < dim)])
        else:
            fill.append((idx, dim))
            sl.append(np.clip(idx, 0, dim - 1))
    blk = vol[np.ix_(*sl)]
    if mode == "pad":
        blk = _apply_pad_masks(blk, fill, pad_value)
    return blk


def body_slice_extract_ref(
    x: np.ndarray,
    starts: np.ndarray,
    sizes: np.ndarray,
    steps: np.ndarray,
    mode: str = "pad",
    pad_value: float = 0.0,
) -> np.ndarray:
    outs = [
        _extract_single_body(x[b], starts[b], sizes[b], steps[b], mode, pad_value)
        for b in range(x.shape[0])
    ]
    return np.stack(outs).astype(x.dtype)


def test_negative_start_negative_step_and_pad():
    x = np.broadcast_to(
        np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), (1, 10, 10, 10)
    ).copy()
    y_neg = body_slice_extract_ref(
        x,
        np.array([[9, 0, 0]], np.int32),
        np.array([[3, 1, 1]], np.int32),
        np.array([[-1, 1, 1]], np.int32),
        mode="crop",
    )
    assert np.array_equal(y_neg[:, :, 0, 0], [[9.0, 8.0, 7.0]])

    y_wrap = body_slice_extract_ref(
        x,
        np.array([[-2, 0, 0]], np.int32),
        np.array([[2, 1, 1]], np.int32),
        np.array([[1, 1, 1]], np.int32),
        mode="crop",
    )
    assert np.array_equal(y_wrap[:, :, 0, 0], [[8.0, 9.0]])

    y_pad = body_slice_extract_ref(
        np.ones((1, 10, 10, 10), np.float32),
        np.array([[8, 0, 0]], np.int32),
        np.array([[4, 1, 1]], np.int32),
        np.array([[1, 1, 1]], np.int32),
        mode="pad",
        pad_value=-1.0,
    )
    assert np.array_equal(y_pad[:, :, 0, 0], [[1.0, 1.0, -1.0, -1.0]])


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_empty_crop_nan_preservation_and_fp16(dtype):
    x = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4).astype(dtype)
    if dtype == np.float32:
        x[0, 1, 2, 3] = np.nan
    y = body_slice_extract_ref(
        x,
        np.array([[0, 0, 0]], np.int32),
        np.array([[4, 4, 4]], np.int32),
        np.array([[1, 1, 1]], np.int32),
        mode="crop",
    )
    assert y.dtype == dtype
    assert np.array_equal(y, x, equal_nan=True)

    y_empty = body_slice_extract_ref(
        x,
        np.array([[10, 0, 0]], np.int32),
        np.array([[2, 2, 2]], np.int32),
        np.array([[1, 1, 1]], np.int32),
        mode="crop",
    )
    assert y_empty.shape == (1, 0, 2, 2)

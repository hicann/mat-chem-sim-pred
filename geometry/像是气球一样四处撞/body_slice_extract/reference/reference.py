# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for BodySliceExtract."""

from __future__ import annotations

import numpy as np


def _normalize_mode(mode: str | int) -> str:
    if isinstance(mode, int):
        if mode == 0:
            return "pad"
        if mode == 1:
            return "crop"
        raise ValueError(f"Unsupported integer mode: {mode}")
    if mode not in ("pad", "crop"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    return mode


def _axis_indices(start: int, size: int, step: int, dim: int) -> np.ndarray:
    if step == 0:
        raise ValueError("steps must not contain 0")
    if size < 0:
        raise ValueError(f"sizes must be non-negative, got {size}")
    norm_start = start + dim if start < 0 else start
    return norm_start + np.arange(size, dtype=np.int64) * int(step)


def _validate_meta(
    batch: int, starts: np.ndarray, sizes: np.ndarray, steps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts_arr = np.asarray(starts, dtype=np.int64)
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    steps_arr = np.asarray(steps, dtype=np.int64)
    for name, arr in (
        ("starts", starts_arr),
        ("sizes", sizes_arr),
        ("steps", steps_arr),
    ):
        if arr.shape != (batch, 3):
            raise ValueError(f"{name} must have shape ({batch}, 3), got {arr.shape}")
    return starts_arr, sizes_arr, steps_arr


def _extract_pad_mode(
    x: np.ndarray,
    starts_arr: np.ndarray,
    sizes_arr: np.ndarray,
    steps_arr: np.ndarray,
    pad_value: float,
) -> np.ndarray:
    batch, d1, d2, d3 = x.shape
    dims = (d1, d2, d3)
    if not np.all(sizes_arr == sizes_arr[0:1]):
        raise ValueError("pad mode requires uniform sizes across batch")
    s_shape = tuple(int(v) for v in sizes_arr[0])
    fill = np.asarray(pad_value, dtype=x.dtype)
    y = np.full((batch, s_shape[0], s_shape[1], s_shape[2]), fill, dtype=x.dtype)
    for b in range(batch):
        valid_coords = []
        dst_coords = []
        for axis in range(3):
            idx = _axis_indices(
                int(starts_arr[b, axis]),
                int(sizes_arr[b, axis]),
                int(steps_arr[b, axis]),
                dims[axis],
            )
            mask = (idx >= 0) & (idx < dims[axis])
            valid_coords.append(idx[mask])
            dst_coords.append(np.nonzero(mask)[0])
        if all(len(v) > 0 for v in valid_coords):
            y[
                b,
                dst_coords[0][:, None, None],
                dst_coords[1][None, :, None],
                dst_coords[2][None, None, :],
            ] = x[
                b,
                valid_coords[0][:, None, None],
                valid_coords[1][None, :, None],
                valid_coords[2][None, None, :],
            ]
    return y


def _extract_crop_batch(
    x_batch: np.ndarray,
    starts_row: np.ndarray,
    sizes_row: np.ndarray,
    steps_row: np.ndarray,
) -> np.ndarray:
    dims = x_batch.shape
    valid_coords = []
    for axis in range(3):
        idx = _axis_indices(
            int(starts_row[axis]),
            int(sizes_row[axis]),
            int(steps_row[axis]),
            dims[axis],
        )
        valid_coords.append(idx[(idx >= 0) & (idx < dims[axis])])
    cur_shape = tuple(len(v) for v in valid_coords)
    if all(n > 0 for n in cur_shape):
        return x_batch[
            valid_coords[0][:, None, None],
            valid_coords[1][None, :, None],
            valid_coords[2][None, None, :],
        ]
    return np.empty(cur_shape, dtype=x_batch.dtype)


def _extract_crop_mode(
    x: np.ndarray,
    starts_arr: np.ndarray,
    sizes_arr: np.ndarray,
    steps_arr: np.ndarray,
) -> np.ndarray:
    per_batch_slices = []
    out_shape = None
    for b in range(x.shape[0]):
        sub = _extract_crop_batch(x[b], starts_arr[b], sizes_arr[b], steps_arr[b])
        if out_shape is None:
            out_shape = sub.shape
        elif sub.shape != out_shape:
            raise ValueError(
                f"crop mode requires uniform valid output shape across batch, got {out_shape} vs {sub.shape}"
            )
        per_batch_slices.append(sub)
    return np.stack(per_batch_slices, axis=0)


def body_slice_extract_ref(
    x: np.ndarray,
    starts: np.ndarray,
    sizes: np.ndarray,
    steps: np.ndarray,
    mode: str | int = "pad",
    pad_value: float = 0.0,
) -> np.ndarray:
    """Reference batched 3D strided slice extraction with crop/pad modes."""
    mode_str = _normalize_mode(mode)
    if x.ndim != 4:
        raise ValueError(f"x must be 4D [B, D1, D2, D3], got shape {x.shape}")
    if x.dtype not in (np.float32, np.float16):
        raise ValueError(f"x dtype must be float32 or float16, got {x.dtype}")
    starts_arr, sizes_arr, steps_arr = _validate_meta(x.shape[0], starts, sizes, steps)
    if mode_str == "pad":
        return _extract_pad_mode(x, starts_arr, sizes_arr, steps_arr, pad_value)
    return _extract_crop_mode(x, starts_arr, sizes_arr, steps_arr)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import numpy as np


def resolve_axis_indices(start, size, step, dim_len, mode):
    eff_start = start + dim_len if start < 0 else start
    coords = eff_start + np.arange(size, dtype=np.int64) * step
    if mode == "crop":
        valid = (coords >= 0) & (coords < dim_len)
        return coords[valid], None
    oob_mask = (coords < 0) | (coords >= dim_len)
    return np.clip(coords, 0, dim_len - 1), oob_mask


def apply_oob_padding(subvol, oob_masks, pad_value):
    for axis, mask in enumerate(oob_masks):
        if mask is None or not mask.any():
            continue
        subvol = np.moveaxis(subvol, axis, 0)
        subvol[np.where(mask)[0]] = pad_value
        subvol = np.moveaxis(subvol, 0, axis)
    return subvol


def extract_single_volume(vol, start_row, size_row, step_row, mode, pad_value):
    axis_idx = []
    oob_masks = []
    for axis in range(3):
        idx, mask = resolve_axis_indices(
            int(start_row[axis]),
            int(size_row[axis]),
            int(step_row[axis]),
            vol.shape[axis],
            mode,
        )
        axis_idx.append(idx)
        oob_masks.append(mask)
    subvol = vol[np.ix_(*axis_idx)]
    if mode == "pad":
        return apply_oob_padding(subvol, oob_masks, pad_value)
    return subvol


def extract_body_slices(x, starts, sizes, steps, mode="pad", pad_value=0.0):
    blocks = [
        extract_single_volume(x[b], starts[b], sizes[b], steps[b], mode, pad_value)
        for b in range(x.shape[0])
    ]
    return np.stack(blocks).astype(x.dtype)


def expected_crop_len(start, size, step, dim_len):
    eff_start = start + dim_len if start < 0 else start
    coords = eff_start + np.arange(size, dtype=np.int64) * step
    return int(np.count_nonzero((coords >= 0) & (coords < dim_len)))


def build_input_volume(batch, dims, dtype, gen, seed):
    rng = np.random.default_rng(seed)
    shape = (batch, dims[0], dims[1], dims[2])
    dt = np.dtype(dtype)
    if gen == "ones":
        return np.ones(shape, dtype=dt)
    if gen == "arange":
        axis_vals = np.arange(dims[0], dtype=dt).reshape(1, dims[0], 1, 1)
        return np.broadcast_to(axis_vals, shape).copy()
    vol = rng.standard_normal(shape, dtype=np.float32).astype(dt)
    if gen == "nan":
        vol[rng.random(shape) < 0.01] = np.nan
    return vol


SUITE_CASES = [
    ("01", "float32", 1, [10, 10, 10], [[2, 3, 4]], [[4, 4, 4]], [[1, 1, 1]], "crop", 0.0, "ones", 0),
    ("02", "float32", 1, [10, 10, 10], [[-2, 0, 0]], [[2, 1, 1]], [[1, 1, 1]], "crop", 0.0, "ones", 1),
    ("03", "float32", 1, [10, 10, 10], [[9, 0, 0]], [[3, 1, 1]], [[-1, 1, 1]], "crop", 0.0, "arange", 2),
    ("04", "float32", 1, [10, 10, 10], [[7, 0, 0]], [[5, 2, 2]], [[1, 1, 1]], "crop", 0.0, "normal", 3),
    ("05", "float32", 1, [10, 10, 10], [[8, 0, 0]], [[4, 1, 1]], [[1, 1, 1]], "pad", -1.0, "ones", 4),
    ("06", "float32", 1, [10, 10, 10], [[2, 3, 4]], [[0, 4, 4]], [[1, 1, 1]], "pad", 0.0, "normal", 5),
    ("07", "float32", 1, [10, 10, 10], [[12, 0, 0]], [[4, 2, 2]], [[1, 1, 1]], "crop", 0.0, "normal", 6),
    ("08", "float32", 1, [100, 100, 100], [[5, 5, 5]], [[4, 4, 4]], [[2, 2, 2]], "crop", 0.0, "normal", 7),
    ("09", "float32", 2, [64, 64, 64], [[0, 0, 0], [10, 10, 10]], [[6, 6, 6]] * 2, [[1, 1, 1]] * 2,
     "crop", 0.0, "nan", 8),
    ("11", "float32", 8, [128, 128, 128], [[i * 8, i * 8, i * 8] for i in range(8)], [[64, 64, 64]] * 8,
     [[1, 1, 1]] * 8, "crop", 0.0, "normal", 10),
    ("12", "float16", 1, [256, 256, 256], [[32, 32, 32]], [[64, 64, 64]], [[1, 1, 1]], "crop", 0.0, "normal", 11),
    ("13", "float32", 1, [64, 64, 64], [[100, 0, 0]], [[4, 4, 4]], [[1, 1, 1]], "pad", -1.0, "normal", 12),
    ("14", "float32", 4, [128, 128, 128], [[0, 0, 0], [8, 0, 0], [16, 0, 0], [24, 0, 0]], [[16, 128, 128]] * 4,
     [[1, 1, 1]] * 4, "crop", 0.0, "normal", 13),
    ("15", "float32", 1, [64, 64, 64], [[0, 0, 0]], [[64, 64, 64]], [[1, 1, 1]], "crop", 0.0, "normal", 14),
]


def run_suite_case(case_tuple):
    cid, dtype, batch, dims, starts, sizes, steps, mode, pad_val, gen, seed = case_tuple
    x = build_input_volume(batch, dims, dtype, gen, seed)
    st = np.array(starts, dtype=np.int32)
    sz = np.array(sizes, dtype=np.int32)
    sp = np.array(steps, dtype=np.int32)
    y = extract_body_slices(x, st, sz, sp, mode=mode, pad_value=pad_val)
    assert y.dtype == np.dtype(dtype)
    if mode == "pad":
        exp_shape = (batch, sizes[0][0], sizes[0][1], sizes[0][2])
    else:
        exp_shape = (
            batch,
            expected_crop_len(starts[0][0], sizes[0][0], steps[0][0], dims[0]),
            expected_crop_len(starts[0][1], sizes[0][1], steps[0][1], dims[1]),
            expected_crop_len(starts[0][2], sizes[0][2], steps[0][2], dims[2]),
        )
    assert y.shape == exp_shape
    if cid == "03":
        np.testing.assert_array_equal(y[:, :, 0, 0], [[9.0, 8.0, 7.0]])
    if cid == "05":
        np.testing.assert_array_equal(y[:, :, 0, 0], [[1.0, 1.0, -1.0, -1.0]])
    if cid == "09":
        np.testing.assert_array_equal(np.isnan(y[0]), np.isnan(x[0, 0:6, 0:6, 0:6]))
    if cid == "13":
        assert np.all(y == -1.0)
    if cid == "15":
        np.testing.assert_array_equal(y, x)


def test_suite_cases():
    for case_tuple in SUITE_CASES:
        run_suite_case(case_tuple)


def test_large_cube_contract_and_values():
    x = build_input_volume(1, [64, 64, 64], "float32", "normal", 9)
    st = np.array([[16, 16, 16]], dtype=np.int32)
    sz = np.array([[32, 32, 32]], dtype=np.int32)
    sp = np.array([[1, 1, 1]], dtype=np.int32)
    y = extract_body_slices(x, st, sz, sp, mode="crop", pad_value=0.0)
    assert y.shape == (1, 32, 32, 32)
    np.testing.assert_array_equal(y[0], x[0, 16:48, 16:48, 16:48])


def test_negative_step_pad_and_fp16_fill():
    x = np.arange(24, dtype=np.float16).reshape(1, 2, 3, 4)
    st = np.array([[1, 2, 1]], dtype=np.int32)
    sz = np.array([[3, 2, 3]], dtype=np.int32)
    sp = np.array([[-1, -2, -1]], dtype=np.int32)
    y = extract_body_slices(x, st, sz, sp, mode="pad", pad_value=-2.5)
    assert y.shape == (1, 3, 2, 3)
    assert y.dtype == np.float16
    assert float(y[0, 0, 0, 0]) == float(x[0, 1, 2, 1])
    assert float(y[0, 0, 0, 2]) == -2.5
    assert np.all(y[0, 2, :, :] == np.float16(-2.5))


def test_crop_negative_start_positive_step_alignment():
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 2, 8)
    st = np.array([[0, 0, -10]], dtype=np.int32)
    sz = np.array([[1, 2, 6]], dtype=np.int32)
    sp = np.array([[1, 1, 2]], dtype=np.int32)
    y = extract_body_slices(x, st, sz, sp, mode="crop", pad_value=0.0)
    assert y.shape == (1, 1, 2, 4)
    np.testing.assert_array_equal(y[0, 0, 0], np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float32))
    np.testing.assert_array_equal(y[0, 0, 1], np.array([8.0, 10.0, 12.0, 14.0], dtype=np.float32))


if __name__ == "__main__":
    test_suite_cases()
    test_large_cube_contract_and_values()
    test_negative_step_pad_and_fp16_fill()
    test_crop_negative_start_positive_step_alignment()

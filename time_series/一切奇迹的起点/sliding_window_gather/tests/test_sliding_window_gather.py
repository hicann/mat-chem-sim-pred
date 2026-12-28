# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

SW_CASES = [
    ("01", 10, 1, 4, 3, 1, "arange", 0, 0),
    ("02", 9, 1, 3, 3, 1, "rand", 0, 1),
    ("03", 9, 1, 4, 4, 1, "rand", 0, 2),
    ("04", 20, 2, 4, 4, 1, "rand", 0, 3),
    ("05", 10, 1, 3, 2, 4, "arange", 0, 4),
    ("06", 20, 1, 3, 1, 3, "rand", 0, 5),
    ("07", 30, 1, 3, 4, 2, "rand", 0, 6),
    ("08", 512, 1, 1024, 256, 1, "rand", 0, 7),
    ("09", 16, 1, 1, 1, 1, "arange", 0, 8),
    ("10", 32, 2, 4, 2, 1, "rand", 2, 9),
    ("11", 1000000, 1, 1024, 256, 1, "rand", 0, 10),
    ("12", 1000, 13, 64, 32, 1, "rand", 0, 11),
    ("13", 100000, 1, 8192, 8192, 1, "rand", 0, 12),
    ("14", 1000, 1, 8, 16, 1, "rand", 0, 13),
    ("15", 100000, 64, 256, 128, 1, "rand", 0, 14),
]


def sw_reference_gather(x, win, stride, dilation):
    n_len, dim_c = x.shape
    span = (win - 1) * dilation + 1
    num_win = (n_len - span) // stride + 1 if n_len >= span else 0
    idx = np.arange(num_win, dtype=np.int64)[:, None] * stride
    idx = idx + np.arange(win, dtype=np.int64)[None, :] * dilation
    out = x[idx.reshape(-1), :].reshape(num_win, win, dim_c)
    return out.astype(x.dtype), idx.astype(np.int32)


def _sw_is_sp8(num_win, dim_c, win, stride, dilation):
    ok_base = dilation < 2 and dim_c < 2 and win == 8
    if not ok_base or stride <= 8 or (stride & 7) != 0:
        return False
    bstep = stride >> 3
    in_bk = (num_win - 1) * bstep + 1
    ok_win = 2 <= num_win <= 64 and in_bk <= 512
    return ok_win and (bstep << 3) <= 255 and stride <= 0xFFFFFF


def sw_select_route(n_len, dim_c, win, stride, dilation, is_fp16=False, aiv_cores=40):
    span = (win - 1) * dilation + 1
    num_win = (n_len - span) // stride + 1 if n_len >= span else 0
    if num_win == 0:
        return "noop"
    tot_rows = num_win * win
    if is_fp16:
        return "fb_f16"
    y_bytes = tot_rows * dim_c * 4
    i_bytes = tot_rows * 4
    if dilation < 2 and stride == win:
        if y_bytes <= 2048 and i_bytes <= 2048:
            return "mix_cpy"
    if dim_c == 2 and win == 4 and dilation < 2:
        in_b = ((num_win - 1) * stride + 4) * 8
        ok_g2d = 2 <= num_win <= 16 and ((in_b + 31) & ~31) <= 16384
        if ok_g2d and (15 * stride + 4) * 8 <= 16384:
            return "mix_g2d_w4"
    if dim_c < 2 and tot_rows <= 64:
        in_b = ((num_win - 1) * stride + (win - 1) * dilation + 1) * 4
        if ((in_b + 31) & ~31) <= 32768:
            return "mix_g1d"
    if _sw_is_sp8(num_win, dim_c, win, stride, dilation):
        return "mix_sp8"
    return _sw_select_multicore(num_win, dim_c, win, stride, dilation, tot_rows, y_bytes, aiv_cores)


def _sw_select_half_overlap(num_win, win, seg_b, y_bytes):
    if (seg_b & 31) != 0:
        return None
    ok_hov = y_bytes >= 1048576 and (win & 63) == 0 and win <= 4096
    if ok_hov and seg_b == 32768 and num_win >= 2:
        return "hov32k_3s"
    if y_bytes <= 524288 and win == 64 and 2 <= num_win <= 2048:
        return "med64_4c"
    return None


def _sw_select_multicore(num_win, dim_c, win, stride, dilation, tot_rows, y_bytes, aiv_cores):
    die_aiv = (aiv_cores >> 1) if aiv_cores >= 4 else (aiv_cores if aiv_cores >= 2 else 1)
    if dilation >= 2 or die_aiv < 2:
        return "fb_f32"
    if stride == win and dim_c < 2:
        if tot_rows >= 8192 and (tot_rows & 127) == 0:
            return "contig_2stg"
    seg_b = stride * dim_c * 4
    if win == 2 * stride and (win & 7) == 0:
        half_route = _sw_select_half_overlap(num_win, win, seg_b, y_bytes)
        if half_route is not None:
            return half_route
    if dim_c < 2 and stride == 256 and win == 1024:
        if y_bytes >= 262144 and 2 <= num_win <= 4194304:
            return "ov4x_dbuf8"
    return "fb_f32"


def _make_input(n_len, dim_c, seq_mode, inject_nan, seed, dtype=np.float32):
    rng = np.random.default_rng(seed)
    if seq_mode == "arange":
        x = np.arange(n_len * dim_c, dtype=dtype).reshape(n_len, dim_c)
    else:
        x = rng.standard_normal((n_len, dim_c), dtype=np.float32).astype(dtype)
    for _ in range(inject_nan):
        row = int(rng.integers(0, n_len))
        col = int(rng.integers(0, dim_c))
        x[row, col] = np.nan
    return x


def _check_single_case(n_len, dim_c, win, stride, dilation, seq_mode, inject_nan, seed):
    x = _make_input(n_len, dim_c, seq_mode, inject_nan, seed, dtype=np.float32)
    out, index = sw_reference_gather(x, win, stride, dilation)
    span = (win - 1) * dilation + 1
    expected_p = (n_len - span) // stride + 1 if n_len >= span else 0
    assert out.shape == (expected_p, win, dim_c)
    assert index.shape == (expected_p, win)
    assert out.dtype == np.float32
    assert index.dtype == np.int32
    if expected_p > 0:
        sample_p = sorted({0, expected_p // 2, expected_p - 1})
        for p in sample_p:
            expected_row = p * stride + np.arange(win, dtype=np.int32) * dilation
            np.testing.assert_array_equal(index[p], expected_row)
            np.testing.assert_array_equal(out[p], x[expected_row])


def test_all_reference_cases():
    for case in SW_CASES:
        _, n_len, dim_c, win, stride, dilation, seq_mode, inject_nan, seed = case
        _check_single_case(n_len, dim_c, win, stride, dilation, seq_mode, inject_nan, seed)


def test_nan_bit_preservation():
    x = _make_input(32, 2, "rand", 2, 9, dtype=np.float32)
    out, index = sw_reference_gather(x, 4, 2, 1)
    assert np.isnan(out).sum() > 0
    gathered = x[index.reshape(-1), :].reshape(out.shape)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(gathered))
    np.testing.assert_array_equal(out.view(np.uint32), gathered.view(np.uint32))


def test_zero_window_boundary():
    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    out, index = sw_reference_gather(x, 4, 1, 3)
    assert out.shape == (0, 4, 2)
    assert index.shape == (0, 4)
    assert sw_select_route(6, 2, 4, 1, 3) == "noop"


def test_single_window_exact_span():
    x = np.arange(21, dtype=np.float32).reshape(7, 3)
    out, index = sw_reference_gather(x, 4, 5, 2)
    assert out.shape == (1, 4, 3)
    np.testing.assert_array_equal(index, np.array([[0, 2, 4, 6]], dtype=np.int32))
    np.testing.assert_array_equal(out[0], x[[0, 2, 4, 6]])


def test_fp16_support():
    x = _make_input(48, 5, "rand", 0, 21, dtype=np.float16)
    out, index = sw_reference_gather(x, 6, 3, 2)
    assert out.dtype == np.float16
    assert index.dtype == np.int32
    assert out.shape == (13, 6, 5)
    np.testing.assert_array_equal(out[4], x[index[4]])
    assert sw_select_route(48, 5, 6, 3, 2, is_fp16=True) == "fb_f16"


def test_route_coverage_for_all_fast_paths():
    assert sw_select_route(20, 2, 4, 4, 1) == "mix_cpy"
    assert sw_select_route(32, 2, 4, 2, 1) == "mix_g2d_w4"
    assert sw_select_route(10, 1, 3, 2, 4) == "mix_g1d"
    assert sw_select_route(1000, 1, 8, 16, 1) == "mix_sp8"
    assert sw_select_route(100000, 1, 8192, 8192, 1) == "contig_2stg"
    assert sw_select_route(100000, 64, 256, 128, 1) == "hov32k_3s"
    assert sw_select_route(1000, 13, 64, 32, 1) == "med64_4c"
    assert sw_select_route(1000000, 1, 1024, 256, 1) == "ov4x_dbuf8"
    assert sw_select_route(512, 7, 5, 3, 2) == "fb_f32"


if __name__ == "__main__":
    test_all_reference_cases()
    test_nan_bit_preservation()
    test_zero_window_boundary()
    test_single_window_exact_span()
    test_fp16_support()
    test_route_coverage_for_all_fast_paths()

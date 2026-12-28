# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and Dekker FP16-emulation precision tests for SgemmFp16Cube."""

import numpy as np
import pytest


def sgemm_fp16_cube_ref(
    a: np.ndarray,
    b: np.ndarray,
    s_a: int = 11,
    s_b: int = 11,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> np.ndarray:
    a_op = np.swapaxes(a, -1, -2) if transpose_a else a
    b_op = np.swapaxes(b, -1, -2) if transpose_b else b
    a2 = (a_op * np.float32(2.0**s_a)).astype(np.float32)
    b2 = (b_op * np.float32(2.0**s_b)).astype(np.float32)
    a_hi = a2.astype(np.float16).astype(np.float32)
    a_lo = (a2 - a_hi).astype(np.float16).astype(np.float32)
    b_hi = b2.astype(np.float16).astype(np.float32)
    b_lo = (b2 - b_hi).astype(np.float16).astype(np.float32)
    s = (a_hi @ b_hi).astype(np.float32)
    s = (s + (a_hi @ b_lo).astype(np.float32)).astype(np.float32)
    s = (s + (a_lo @ b_hi).astype(np.float32)).astype(np.float32)
    return (s * np.float32(2.0 ** (-(s_a + s_b)))).astype(np.float32)


def test_dekker_split_low_bits_and_small_magnitude():
    a = np.array([[[1.0 + 2.0 ** (-12)]]], dtype=np.float32)
    b = np.array([[[1.0]]], dtype=np.float32)
    c = sgemm_fp16_cube_ref(a, b, s_a=11, s_b=11)
    assert abs(float(c[0, 0, 0]) - (1.0 + 2.0 ** (-12))) < 1e-7

    rng = np.random.default_rng(7)
    a_small = (rng.standard_normal((1, 64, 64)) * 1e-4).astype(np.float32)
    b_small = (rng.standard_normal((1, 64, 64)) * 1e-4).astype(np.float32)
    c_scaled = sgemm_fp16_cube_ref(a_small, b_small, s_a=11, s_b=11)
    c_fp64 = a_small.astype(np.float64) @ b_small.astype(np.float64)
    rel = np.linalg.norm(c_scaled.astype(np.float64) - c_fp64) / np.linalg.norm(c_fp64)
    assert rel <= 4.0 * np.sqrt(64.0) * (2.0**-24)


@pytest.mark.parametrize(
    "ta,tb,s_a,s_b",
    [
        (False, False, 11, 11),
        (False, True, 11, 11),
        (True, False, 11, 7),
        (True, True, 0, 0),
    ],
)
def test_transpose_combos_and_non_aligned_tails(ta: bool, tb: bool, s_a: int, s_b: int):
    rng = np.random.default_rng(13 + int(ta) * 2 + int(tb))
    scale = 1.0 if s_a == 0 else 0.1
    a_log = (rng.standard_normal((2, 33, 47)) * scale).astype(np.float32)
    b_log = (rng.standard_normal((2, 47, 19)) * scale).astype(np.float32)
    a_phys = np.swapaxes(a_log, -1, -2).copy() if ta else a_log
    b_phys = np.swapaxes(b_log, -1, -2).copy() if tb else b_log
    c = sgemm_fp16_cube_ref(
        a_phys, b_phys, s_a=s_a, s_b=s_b, transpose_a=ta, transpose_b=tb
    )
    c64 = a_log.astype(np.float64) @ b_log.astype(np.float64)
    assert c.shape == (2, 33, 19)
    rel = np.linalg.norm(c.astype(np.float64) - c64) / np.linalg.norm(c64)
    assert rel <= 4.0 * np.sqrt(47.0) * (2.0**-24)

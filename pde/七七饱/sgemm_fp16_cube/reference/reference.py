# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference implementation for SgemmFp16Cube."""

from __future__ import annotations

import numpy as np

MAX_BATCH = 32
MAX_DIM = 4096
MAX_OUT_ELEMENTS = 1 << 28
MAX_TOTAL_ELEMENTS = 3 << 28


def _check_bounds(batch: int, m: int, n: int, k_a: int) -> None:
    if not (1 <= batch <= MAX_BATCH) or not (1 <= m <= MAX_DIM):
        raise ValueError("matrix dimensions out of range")
    if not (1 <= n <= MAX_DIM) or not (1 <= k_a <= MAX_DIM):
        raise ValueError("matrix dimensions out of range")
    if batch * m * n > MAX_OUT_ELEMENTS or batch * (m * k_a + k_a * n + m * n) > MAX_TOTAL_ELEMENTS:
        raise ValueError("matrix workload exceeds size limit")


def _validate_inputs(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    s_a: int,
    s_b: int,
    transpose_a: bool,
    transpose_b: bool,
) -> tuple[int, int, int, int]:
    if a_arr.ndim != 3 or b_arr.ndim != 3:
        raise ValueError("A and B must be 3D tensors")
    if a_arr.shape[0] != b_arr.shape[0]:
        raise ValueError("batch dimensions of A and B must match")
    if not (0 <= s_a <= 11) or not (0 <= s_b <= 11):
        raise ValueError("s_a and s_b must be in [0, 11]")
    batch = int(a_arr.shape[0])
    m = int(a_arr.shape[2] if transpose_a else a_arr.shape[1])
    k_a = int(a_arr.shape[1] if transpose_a else a_arr.shape[2])
    k_b = int(b_arr.shape[2] if transpose_b else b_arr.shape[1])
    n = int(b_arr.shape[1] if transpose_b else b_arr.shape[2])
    if k_a != k_b:
        raise ValueError(f"inner K mismatch: {k_a} vs {k_b}")
    _check_bounds(batch, m, n, k_a)
    return batch, m, n, k_a


def sgemm_fp16_cube_reference(
    a: np.ndarray,
    b: np.ndarray,
    s_a: int = 11,
    s_b: int = 11,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> np.ndarray:
    """Compute Dekker-split FP16x3 GEMM with FP32 accumulation and power-of-two scaling."""
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)
    _validate_inputs(a_arr, b_arr, s_a, s_b, transpose_a, transpose_b)
    a_op = np.swapaxes(a_arr, -1, -2) if transpose_a else a_arr
    b_op = np.swapaxes(b_arr, -1, -2) if transpose_b else b_arr
    a2 = (a_op * np.float32(2.0 ** s_a)).astype(np.float32)
    b2 = (b_op * np.float32(2.0 ** s_b)).astype(np.float32)
    a_h = a2.astype(np.float16).astype(np.float32)
    a_l = (a2 - a_h).astype(np.float16).astype(np.float32)
    b_h = b2.astype(np.float16).astype(np.float32)
    b_l = (b2 - b_h).astype(np.float16).astype(np.float32)
    acc = (a_h @ b_h).astype(np.float32)
    acc = (acc + (a_h @ b_l).astype(np.float32)).astype(np.float32)
    acc = (acc + (a_l @ b_h).astype(np.float32)).astype(np.float32)
    return (acc * np.float32(2.0 ** (-(s_a + s_b)))).astype(np.float32)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for SgemmFp16Cube NumPy reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF_PATH = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_SPEC = importlib.util.spec_from_file_location("sgemm_fp16_reference", _REF_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
sgemm_fp16_cube_reference = _MOD.sgemm_fp16_cube_reference


def test_split_arithmetic_and_small_scale() -> None:
    a = np.array([[[1.0 + 2.0 ** -12]]], dtype=np.float32)
    b = np.array([[[1.0]]], dtype=np.float32)
    c = sgemm_fp16_cube_reference(a, b, s_a=11, s_b=11)
    assert np.isclose(c[0, 0, 0], a[0, 0, 0], rtol=1e-6)

    rng = np.random.default_rng(0)
    a_s = (rng.standard_normal((1, 64, 64)) * 1e-4).astype(np.float32)
    b_s = (rng.standard_normal((1, 64, 64)) * 1e-4).astype(np.float32)
    c_s = sgemm_fp16_cube_reference(a_s, b_s, s_a=11, s_b=11)
    ref64 = a_s.astype(np.float64) @ b_s.astype(np.float64)
    rel = np.linalg.norm(c_s - ref64) / np.linalg.norm(ref64)
    assert rel <= 4.0 * np.sqrt(64.0) * (2.0 ** -24)


@pytest.mark.parametrize("ta,tb", [(False, False), (False, True), (True, False), (True, True)])
def test_transpose_combinations(ta: bool, tb: bool) -> None:
    rng = np.random.default_rng(3)
    m, n, k = 32, 48, 64
    a_log = (rng.standard_normal((2, m, k)) * 0.1).astype(np.float32)
    b_log = (rng.standard_normal((2, k, n)) * 0.1).astype(np.float32)
    a_in = np.swapaxes(a_log, -1, -2) if ta else a_log
    b_in = np.swapaxes(b_log, -1, -2) if tb else b_log
    c = sgemm_fp16_cube_reference(a_in, b_in, s_a=11, s_b=7, transpose_a=ta, transpose_b=tb)
    ref64 = a_log.astype(np.float64) @ b_log.astype(np.float64)
    rel = np.linalg.norm(c - ref64) / np.linalg.norm(ref64)
    assert c.shape == (2, m, n)
    assert rel <= 4.0 * np.sqrt(k) * (2.0 ** -24)


def test_rejects_bad_shift() -> None:
    a = np.ones((1, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="s_a and s_b"):
        sgemm_fp16_cube_reference(a, a, s_a=12)

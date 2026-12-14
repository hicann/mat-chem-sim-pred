#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Correctness tests for Toto2QuantileSort9 CPU reference (no NPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_spec = importlib.util.spec_from_file_location("toto2_sort9_cpu_reference", _REF)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
toto2_quantile_sort9_fused = _mod.toto2_quantile_sort9_fused


def test_sorted_identity():
    x = np.arange(9, dtype=np.float32).reshape(9, 1)
    y = toto2_quantile_sort9_fused(x)
    assert np.array_equal(y, x)


def test_reverse_column():
    x = np.arange(9, dtype=np.float32)[::-1].reshape(9, 1)
    y = toto2_quantile_sort9_fused(x)
    assert np.array_equal(y[:, 0], np.arange(9, dtype=np.float32))


def test_batch_random_matches_numpy_sort():
    rng = np.random.default_rng(7)
    groups = 64
    x = rng.standard_normal((9, groups), dtype=np.float32)
    y = toto2_quantile_sort9_fused(x)
    expect = np.sort(x, axis=0)
    assert np.array_equal(y, expect)


def test_rejects_bad_k():
    with pytest.raises(ValueError):
        toto2_quantile_sort9_fused(np.zeros((8, 4), dtype=np.float32))


def test_rejects_bad_rank():
    with pytest.raises(ValueError):
        toto2_quantile_sort9_fused(np.zeros((9,), dtype=np.float32))

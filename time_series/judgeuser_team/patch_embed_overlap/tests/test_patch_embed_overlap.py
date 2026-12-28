# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import pathlib

import numpy as np
import pytest

OP_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "patch_embed_overlap_reference", OP_ROOT / "reference" / "reference.py"
)
ref = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ref)


def test_deterministic_overlap_and_pad():
    x = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    z, m = ref.patch_embed(x, patch_len=4, stride=4, pad="zero")
    np.testing.assert_array_equal(z, np.array([[[[0, 1, 2, 3], [4, 5, 6, 7]]]], dtype=np.float32))
    np.testing.assert_array_equal(m, np.ones((1, 1, 2), dtype=np.int8))

    xs = np.array([[[1.0, 2.0]]], dtype=np.float32)
    z_last, m_last = ref.patch_embed(xs, patch_len=4, stride=2, pad="last")
    np.testing.assert_array_equal(z_last, np.array([[[[1.0, 2.0, 2.0, 2.0]]]], dtype=np.float32))
    np.testing.assert_array_equal(m_last, np.zeros((1, 1, 1), dtype=np.int8))

    z_zero, m_zero = ref.patch_embed(xs, patch_len=4, stride=2, pad="zero")
    np.testing.assert_array_equal(z_zero, np.array([[[[1.0, 2.0, 0.0, 0.0]]]], dtype=np.float32))
    np.testing.assert_array_equal(m_zero, np.zeros((1, 1, 1), dtype=np.int8))


def test_nan_preserved():
    x = np.arange(16, dtype=np.float32).reshape(2, 1, 8)
    x[1, 0, 3] = np.nan
    z, _ = ref.patch_embed(x, patch_len=4, stride=2, pad="zero")
    assert np.isnan(z[1, 0, 0, 3])
    assert np.isnan(z[1, 0, 1, 1])


@pytest.mark.parametrize("case", [c for c in ref.CASES if not c["params"].get("perf")])
def test_all_spec_cases(case):
    inputs, attrs = ref.build_case(case["id"])
    x = inputs["x"]
    z, m = ref.impl(x, **attrs)
    b, c, l = x.shape
    pl, st = attrs["patch_len"], attrs["stride"]
    p = 1 if l < pl else (l - pl) // st + 1
    assert z.shape == (b, c, p, pl)
    assert z.dtype == np.float32
    assert m.shape == (b, c, p)
    assert m.dtype == np.int8
    expected_mask = 0 if l < pl else 1
    assert int(m.min()) == expected_mask and int(m.max()) == expected_mask

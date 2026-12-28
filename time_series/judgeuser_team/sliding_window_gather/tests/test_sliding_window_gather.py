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
    "sliding_window_gather_reference", OP_ROOT / "reference" / "reference.py"
)
ref = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ref)


def test_deterministic_hand_checked():
    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    out, idx = ref.sliding_window(x, win=4, stride=3, dilation=1)
    expected_idx = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]], dtype=np.int32)
    np.testing.assert_array_equal(idx, expected_idx)
    np.testing.assert_array_equal(out[..., 0], expected_idx.astype(np.float32))


def test_dilation_and_empty_boundary():
    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    out, idx = ref.sliding_window(x, win=3, stride=2, dilation=4)
    np.testing.assert_array_equal(idx, np.array([[0, 4, 8]], dtype=np.int32))
    np.testing.assert_array_equal(out[..., 0], np.array([[0, 4, 8]], dtype=np.float32))

    x_short = np.zeros((5, 2), dtype=np.float32)
    out_empty, idx_empty = ref.sliding_window(x_short, win=6, stride=1, dilation=1)
    assert out_empty.shape == (0, 6, 2)
    assert idx_empty.shape == (0, 6)
    assert out_empty.dtype == np.float32
    assert idx_empty.dtype == np.int32


def test_nan_preserved_verbatim():
    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    x[2, 1] = np.nan
    out, idx = ref.sliding_window(x, win=3, stride=1, dilation=1)
    assert idx.shape == (4, 3)
    for p in range(4):
        for w in range(3):
            np.testing.assert_array_equal(
                np.isnan(out[p, w]), np.isnan(x[idx[p, w]])
            )


@pytest.mark.parametrize("case", [c for c in ref.CASES if not c["params"].get("perf")])
def test_all_spec_cases(case):
    inputs, attrs = ref.build_case(case["id"])
    x = inputs["x"]
    out, idx = ref.impl(x, **attrs)
    n, c = x.shape
    span = (attrs["win"] - 1) * attrs["dilation"] + 1
    p = (n - span) // attrs["stride"] + 1 if n >= span else 0
    assert out.shape == (p, attrs["win"], c)
    assert out.dtype == np.float32
    assert idx.shape == (p, attrs["win"])
    assert idx.dtype == np.int32
    if p > 0:
        assert int(idx.min()) == 0
        assert int(idx.max()) == (p - 1) * attrs["stride"] + (attrs["win"] - 1) * attrs["dilation"]

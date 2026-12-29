# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for EdgeIndexCoalesce NumPy reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF_PATH = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_SPEC = importlib.util.spec_from_file_location("eic_reference", _REF_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
edge_index_coalesce_reference = _MOD.edge_index_coalesce_reference


def test_basic_hand_checked() -> None:
    src = np.array([0, 0, 3], dtype=np.int32)
    dst = np.array([1, 1, 2], dtype=np.int32)
    attr = np.array([[1.0], [2.0], [5.0]], dtype=np.float32)
    out_src, out_dst, out_attr, inv = edge_index_coalesce_reference(src, dst, attr, 4)
    np.testing.assert_array_equal(out_src, [0, 3])
    np.testing.assert_array_equal(out_dst, [1, 2])
    np.testing.assert_allclose(out_attr, [[3.0], [5.0]], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(inv, [0, 0, 1])


def test_sparse_large_num_nodes_and_empty() -> None:
    src = np.array([1048575, 0, 1048575, 512], dtype=np.int32)
    dst = np.array([1048575, 1048575, 1048575, 512], dtype=np.int32)
    attr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    out_src, out_dst, out_attr, inv = edge_index_coalesce_reference(src, dst, attr, 1048576)
    np.testing.assert_array_equal(out_src[inv], src)
    np.testing.assert_array_equal(out_dst[inv], dst)
    np.testing.assert_array_equal(out_src, [0, 512, 1048575])
    np.testing.assert_allclose(out_attr[2], [6.0, 8.0], rtol=1e-6, atol=1e-6)

    es, ed, ea, ei = edge_index_coalesce_reference(
        np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32), np.empty((0, 4), dtype=np.float32), 4
    )
    assert es.shape == (0,) and ed.shape == (0,) and ea.shape == (0, 4) and ei.shape == (0,)


def test_zero_attr_and_none_attr_and_reject_bad() -> None:
    src = np.array([2, 0, 2], dtype=np.int32)
    dst = np.array([1, 3, 1], dtype=np.int32)
    out_src, out_dst, out_attr, inv = edge_index_coalesce_reference(src, dst, None, 4)
    assert out_attr is None
    np.testing.assert_array_equal(out_src, [0, 2])
    np.testing.assert_array_equal(out_dst, [3, 1])
    np.testing.assert_array_equal(inv, [1, 0, 1])
    with pytest.raises(ValueError, match="num_nodes"):
        edge_index_coalesce_reference(src, dst, None, 0)

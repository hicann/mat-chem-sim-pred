# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
from reference import cg_tensor_product_ref


def test_scalar_and_multi_path_sum_examples():
    a = np.array([[3.0]], dtype=np.float32)
    b = np.array([[4.0]], dtype=np.float32)
    w = np.array([[[[2.0]]]], dtype=np.float32)
    path = np.array([[0, 0, 0, 0]], dtype=np.int32)
    np.testing.assert_allclose(cg_tensor_product_ref(a, b, w, path, l_1=0, l_2=0), [[24.0]])

    a2 = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    b2 = np.array([[0.5]], dtype=np.float32)
    w_single = np.diag([1.0, 2.0, 3.0]).astype(np.float32).reshape(1, 3, 3, 1)
    w_pair = np.concatenate([w_single, w_single], axis=0)
    p_pair = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.int32)
    out = cg_tensor_product_ref(a2, b2, w_pair, p_pair, l_1=1, l_2=0)
    np.testing.assert_allclose(out, [[1.0, 4.0, 9.0]], atol=1e-6)


def test_disjoint_lout_and_empty_paths():
    a = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    b = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    w = np.zeros((2, 5, 3, 3), dtype=np.float32)
    w[0, 0, 0, 0] = 2.0
    w[1, 2, 1, 2] = 1.0
    path = np.array([[0, 0, 0, 0], [2, 0, 0, 1]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, l_1=1, l_2=1)
    assert out.shape == (1, 6)
    np.testing.assert_allclose(out, [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], atol=1e-6)

    empty = cg_tensor_product_ref(
        np.zeros((2, 4, 3), dtype=np.float32),
        np.zeros((2, 4, 1), dtype=np.float32),
        np.zeros((0, 3, 3, 1), dtype=np.float32),
        np.zeros((0, 4), dtype=np.int32),
        l_1=1,
        l_2=0,
    )
    assert empty.shape == (2, 4, 0)


def test_invalid_inputs_rejected():
    a = np.ones((2, 3), dtype=np.float32)
    b = np.ones((2, 3), dtype=np.float32)
    w = np.ones((1, 3, 3, 3), dtype=np.float32)
    p = np.array([[1, 0, 0, 0]], dtype=np.int32)
    with pytest.raises(ValueError, match="l_1"):
        cg_tensor_product_ref(a, b, w, p, l_1=4, l_2=1)
    with pytest.raises(ValueError, match="leading dims"):
        cg_tensor_product_ref(a, np.ones((3, 3), dtype=np.float32), w, p, l_1=1, l_2=1)

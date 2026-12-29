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
from reference import neighbor_list_pbc_fixed_k_ref


def test_pbc_minimum_image_boundary_and_tie_order():
    box = np.array([[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]], dtype=np.float32)
    pos = np.array([[[1.0, 1.0, 1.0], [9.0, 1.0, 1.0], [4.0, 1.0, 1.0], [1.0, 3.0, 1.0]]], dtype=np.float32)
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=3.0, k=4)
    assert int(num[0, 0]) == 2
    np.testing.assert_array_equal(idx[0, 0], [1, 3, -1, -1])
    np.testing.assert_allclose(dist[0, 0, :2], [2.0, 2.0], atol=1e-6)
    assert np.all(np.isposinf(dist[0, 0, 2:]))


def test_single_atom_and_truncation():
    box = np.array([[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]], dtype=np.float32)
    idx, dist, num = neighbor_list_pbc_fixed_k_ref(np.zeros((1, 1, 3), dtype=np.float32), box, r_cut=5.0, k=4)
    assert int(num[0, 0]) == 0
    np.testing.assert_array_equal(idx[0, 0], [-1, -1, -1, -1])
    assert np.all(np.isposinf(dist[0, 0]))

    rng = np.random.default_rng(12)
    pts = rng.uniform(0.0, 4.0, size=(1, 20, 3)).astype(np.float32)
    idx2, dist2, num2 = neighbor_list_pbc_fixed_k_ref(pts, box, r_cut=5.0, k=6)
    assert np.all(num2 <= 6)
    for i in range(20):
        valid = int(num2[0, i])
        assert np.all(np.diff(dist2[0, i, :valid]) >= 0.0)


def test_invalid_inputs_rejected():
    pos = np.zeros((1, 4, 3), dtype=np.float32)
    box = np.eye(3, dtype=np.float32).reshape(1, 3, 3) * 10.0
    with pytest.raises(ValueError, match="r_cut"):
        neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=2.0, k=8)
    with pytest.raises(ValueError, match="k"):
        neighbor_list_pbc_fixed_k_ref(pos, box, r_cut=5.0, k=129)

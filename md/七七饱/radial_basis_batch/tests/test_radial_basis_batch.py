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
from reference import radial_basis_batch_ref


def test_limit_clamp_and_regular_examples():
    d = np.array([[[0.05, 0.5, 0.5 + 1e-7, 2.0, 5.2]]], dtype=np.float32)
    idx = np.array([[[0, 1, 2, 3, 4]]], dtype=np.int32)
    out = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=2, p=5)
    np.testing.assert_array_equal(out[0, 0, 0], out[0, 0, 1])
    np.testing.assert_allclose(out[0, 0, 1], [0.274826, 0.549652], rtol=1e-4)
    np.testing.assert_allclose(out[0, 0, 2], out[0, 0, 1], atol=1e-5)
    np.testing.assert_allclose(out[0, 0, 3, 0], 0.029932, rtol=1e-4)
    np.testing.assert_array_equal(out[0, 0, 4], [0.0, 0.0])


def test_empty_neighbor_cutoff_continuity_and_p_orders():
    d = np.array([[[2.0, 5.0 - 1e-6, 5.0, np.inf]]], dtype=np.float32)
    idx = np.array([[[0, 1, 2, -1]]], dtype=np.int32)
    out5 = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=5)
    out4 = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=8, p=4)
    np.testing.assert_array_equal(out5[0, 0, 2], np.zeros(8, dtype=np.float32))
    np.testing.assert_array_equal(out5[0, 0, 3], np.zeros(8, dtype=np.float32))
    assert np.max(np.abs(out5[0, 0, 1])) < 1e-6
    assert not np.allclose(out5[0, 0, 0], out4[0, 0, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_dtype_and_unaligned_shapes(dtype):
    rng = np.random.default_rng(2026)
    d = rng.uniform(0.3, 6.0, size=(3, 7, 13)).astype(dtype)
    idx = rng.integers(-1, 16, size=(3, 7, 13), dtype=np.int32)
    out = radial_basis_batch_ref(d, idx, r_c=5.0, r_min=0.5, n_b=13, p=5)
    assert out.shape == (3, 7, 13, 13)
    assert out.dtype == dtype
    assert np.all(out[idx == -1] == 0.0)


def test_invalid_inputs_rejected():
    d = np.ones((1, 4, 4), dtype=np.float32)
    idx = np.zeros((1, 4, 4), dtype=np.int32)
    with pytest.raises(ValueError, match="n_b"):
        radial_basis_batch_ref(d, idx, n_b=17)
    with pytest.raises(ValueError, match="p"):
        radial_basis_batch_ref(d, idx, p=3)
    with pytest.raises(ValueError, match="cutoff"):
        radial_basis_batch_ref(d, idx, r_c=2.0, r_min=0.5)

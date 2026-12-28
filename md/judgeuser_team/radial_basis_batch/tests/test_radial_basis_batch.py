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
    "radial_basis_batch_reference", OP_ROOT / "reference" / "reference.py"
)
ref = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ref)


def test_clamp_cutoff_and_empty_slots():
    d = np.array([[[0.05, 0.5, 5.0, 2.0]]], dtype=np.float32)
    idx = np.array([[[0, 1, 2, -1]]], dtype=np.int32)
    out = ref.radial_basis(d, idx, r_c=5.0, r_min=0.5, N_b=4, p=5)
    np.testing.assert_allclose(out[0, 0, 0], out[0, 0, 1], rtol=1e-6)
    np.testing.assert_array_equal(out[0, 0, 2], np.zeros(4, dtype=np.float32))
    np.testing.assert_array_equal(out[0, 0, 3], np.zeros(4, dtype=np.float32))


@pytest.mark.parametrize("case", [c for c in ref.CASES if not c["params"].get("perf")])
def test_all_spec_cases(case):
    inputs, attrs = ref.build_case(case["id"])
    out = ref.impl(inputs["d"], inputs["idx"], **attrs)
    b, n, k = inputs["d"].shape
    assert out.shape == (b, n, k, attrs["N_b"])
    assert out.dtype == inputs["d"].dtype
    assert np.all(np.isfinite(out))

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
    "spherical_harmonics_ylm_reference", OP_ROOT / "reference" / "reference.py"
)
ref = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ref)


def test_l0_constant_and_poles():
    d = np.array([[[[0.0, 0.0, 1.0]]]], dtype=np.float32)
    y0 = ref.ylm_real(d, lmax=0)
    np.testing.assert_allclose(y0, np.full((1, 1, 1, 1), 1.0 / np.sqrt(4.0 * np.pi), dtype=np.float32), rtol=1e-6)
    y3 = ref.ylm_real(d, lmax=3)
    assert np.all(np.isfinite(y3))
    for l in range(4):
        s = float(np.sum(y3[..., l * l:(l + 1) ** 2].astype(np.float64) ** 2))
        assert abs(s - (2 * l + 1) / (4.0 * np.pi)) / ((2 * l + 1) / (4.0 * np.pi)) < 1e-6


@pytest.mark.parametrize("case", [c for c in ref.CASES if not c["params"].get("perf")])
def test_all_spec_cases(case):
    inputs, attrs = ref.build_case(case["id"])
    y = ref.impl(inputs["direction"], **attrs)
    b, n, k, _ = inputs["direction"].shape
    lmax = attrs["lmax"]
    assert y.shape == (b, n, k, (lmax + 1) ** 2)
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))

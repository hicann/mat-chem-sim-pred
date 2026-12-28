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
    "neighbor_list_pbc_fixed_k_reference", OP_ROOT / "reference" / "reference.py"
)
ref = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ref)


@pytest.mark.parametrize("case", [c for c in ref.CASES if not c["params"].get("perf")])
def test_all_spec_cases(case):
    inputs, attrs = ref.build_case(case["id"])
    idx, dist, num = ref.impl(inputs["pos"], inputs["box"], attrs["r_cut"], attrs["K"])
    b, n, _ = inputs["pos"].shape
    k = attrs["K"]
    assert idx.shape == (b, n, k) and idx.dtype == np.int32
    assert dist.shape == (b, n, k) and dist.dtype == np.float32
    assert num.shape == (b, n) and num.dtype == np.int32
    assert int(num.max()) <= k and int(num.min()) >= 0

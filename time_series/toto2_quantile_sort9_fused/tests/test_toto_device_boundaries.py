# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real-device sorting checks, including tails and core/tile boundaries."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def device_operator():
    build = os.environ.get("TOTO_BUILD_DIR")
    if not build or not torch.npu.is_available():
        pytest.skip("TOTO_BUILD_DIR and an Ascend NPU are required")
    spec = importlib.util.spec_from_file_location(
        "toto_npu_validation", ROOT / "tests" / "validate_benchmark.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DirectOperator(Path(build))


@pytest.mark.parametrize("groups", [1, 7, 8, 31, 127, 128, 129, 5119, 5120, 5121])
def test_finite_values_tails_and_tiles(device_operator, groups):
    rng = np.random.default_rng(950 + groups)
    values = rng.integers(-10, 11, size=(9, groups)).astype(np.float32) / 4
    tensor = torch.from_numpy(values).to("npu:0")
    output = torch.empty_like(tensor)
    device_operator(tensor, output)
    torch.npu.synchronize()
    np.testing.assert_array_equal(output.cpu().numpy(), np.sort(values, axis=0))

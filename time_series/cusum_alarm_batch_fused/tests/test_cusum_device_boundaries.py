# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real-device CUSUM boundary tests; set CUSUM_BUILD_DIR to a fresh build."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def device_operator():
    build = os.environ.get("CUSUM_BUILD_DIR")
    if not build or not torch.npu.is_available():
        pytest.skip("CUSUM_BUILD_DIR and an Ascend NPU are required")
    module = load_module(
        "cusum_npu_validation", ROOT / "tests" / "validate_benchmark.py"
    )
    return module.DirectCusumAlarm(Path(build))


@pytest.mark.parametrize(
    "batch,length",
    [(1, 1), (7, 7), (39, 31), (40, 33), (41, 1023), (41, 1024), (41, 1025), (81, 17)],
)
@pytest.mark.parametrize("reset", [False, True])
def test_odd_rows_core_boundary_and_chunk_boundary(
    device_operator, batch, length, reset
):
    rng = np.random.default_rng(20261028 + batch + length)
    x = rng.integers(-16, 17, size=(batch, length)).astype(np.float32) / 4.0
    mu = rng.integers(-2, 3, size=batch).astype(np.float32) / 4.0
    k = np.full(batch, 0.25, dtype=np.float32)
    h = np.full(batch, 3.0, dtype=np.float32)
    reference = load_module("cusum_cpu_boundary", ROOT / "reference" / "reference.py")
    expected = reference.cusum_alarm_batch_fused(x, mu, k, h, reset_on_alarm=reset)
    inputs = [torch.from_numpy(v).to("npu:0") for v in (x, mu, k, h)]
    actual = device_operator(*inputs, reset_on_alarm=reset)
    torch.npu.synchronize()
    for device_value, cpu_value in zip(actual, expected):
        np.testing.assert_array_equal(device_value.cpu().numpy(), cpu_value)

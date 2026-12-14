# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run small-covariance Kalman comparisons on an Ascend NPU."""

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
    build = os.environ.get("KALMAN_BUILD_DIR")
    if not build or not torch.npu.is_available():
        pytest.skip("KALMAN_BUILD_DIR and an Ascend NPU are required")
    spec = importlib.util.spec_from_file_location(
        "kalman_npu_validation", ROOT / "tests" / "validate_benchmark.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DirectBatchedKalmanFilter(Path(build))


@pytest.mark.parametrize(
    "p0",
    [
        [[1e-6]],
        [[1.0]],
        [[1e-6, 0.0], [0.0, 1e-6]],
        [[1e-6, 1e-6], [1e-6, 1e-6]],
        [[0.01, 0.0099], [0.0099, 0.01]],
    ],
)
def test_state_and_covariance_match_fp64_regularized_solve(device_operator, p0):
    p_np = np.array(p0, dtype=np.float32)
    dimension = len(p_np)
    identity = torch.eye(dimension, dtype=torch.float32, device="npu:0")
    zero = torch.zeros_like(identity)
    z = torch.ones((1, 1, dimension), dtype=torch.float32, device="npu:0")
    x0 = torch.zeros((1, dimension), dtype=torch.float32, device="npu:0")
    p0_device = torch.from_numpy(p_np[None]).to("npu:0")
    x, p = device_operator(z, None, x0, p0_device, identity, None, identity, zero, zero)
    torch.npu.synchronize()
    p64 = p_np.astype(np.float64)
    gain = np.linalg.solve((p64 + 1e-6 * np.eye(dimension)).T, p64.T).T
    np.testing.assert_allclose(
        x.cpu().numpy()[0, 0], gain @ np.ones(dimension), rtol=2e-5, atol=2e-7
    )
    np.testing.assert_allclose(
        p.cpu().numpy()[0, 0], p64 - gain @ p64, rtol=5e-3, atol=2e-9
    )


@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("steps", [8, 64])
def test_multistep_against_float64_solve(device_operator, dimension, steps):
    rng = np.random.default_rng(1200 + dimension + steps)
    z_np = rng.normal(size=(3, steps, dimension)).astype(np.float32)
    p_np = np.broadcast_to(
        np.eye(dimension, dtype=np.float32) * 1e-5, (3, dimension, dimension)
    ).copy()
    identity = torch.eye(dimension, dtype=torch.float32, device="npu:0")
    noise = torch.eye(dimension, dtype=torch.float32, device="npu:0") * 1e-7
    x, p = device_operator(
        torch.from_numpy(z_np).to("npu:0"),
        None,
        torch.zeros((3, dimension), device="npu:0"),
        torch.from_numpy(p_np).to("npu:0"),
        identity,
        None,
        identity,
        noise,
        noise,
    )
    torch.npu.synchronize()
    x64 = np.zeros((3, dimension), dtype=np.float64)
    p64 = p_np.astype(np.float64)
    expected_x, expected_p = [], []
    eye = np.eye(dimension)
    for t in range(steps):
        predicted = p64 + 1e-7 * eye
        gain = np.linalg.solve(predicted + 1.1e-6 * eye, predicted)
        x64 = x64 + np.einsum("bij,bj->bi", gain, z_np[:, t] - x64)
        p64 = predicted - gain @ predicted
        expected_x.append(x64.copy())
        expected_p.append(p64.copy())
    np.testing.assert_allclose(
        x.cpu().numpy(), np.stack(expected_x, axis=1), rtol=2e-5, atol=1e-6
    )
    actual_p = p.cpu().numpy()
    np.testing.assert_allclose(
        actual_p, np.stack(expected_p, axis=1), rtol=2e-5, atol=1e-11
    )
    assert np.linalg.eigvalsh(actual_p).min() >= 0

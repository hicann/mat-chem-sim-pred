# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU unit tests for Kalman reference (no NPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_spec = importlib.util.spec_from_file_location("kalman_cpu_reference", _REF)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
batched_kalman_filter_rollout_fused = _mod.batched_kalman_filter_rollout_fused


def _manual_1d_one_step():
    z = np.array([[[2.0]]], dtype=np.float32)
    x0 = np.array([[0.0]], dtype=np.float32)
    initial_covariance = np.array([[[1.0]]], dtype=np.float32)
    transition_matrix = np.array([[1.0]], dtype=np.float32)
    observation_matrix = np.array([[1.0]], dtype=np.float32)
    process_noise = np.array([[0.0]], dtype=np.float32)
    measurement_noise = np.array([[1.0]], dtype=np.float32)
    x, covariance = batched_kalman_filter_rollout_fused(
        z,
        x0,
        initial_covariance,
        transition_matrix,
        observation_matrix,
        process_noise,
        measurement_noise,
        damp=True,
    )
    s = 2.0 + 1e-6
    k = 1.0 / s
    x_exp = k * 2.0
    p_exp = 1.0 - k * 1.0
    assert np.allclose(x[0, 0], x_exp, rtol=0, atol=1e-5)
    assert np.allclose(covariance[0, 0], p_exp, rtol=0, atol=1e-5)


def test_one_step_1d():
    _manual_1d_one_step()


@pytest.mark.parametrize("dimension", [1, 2])
def test_small_positive_covariance_matches_independent_damped_solve(dimension):
    z = np.ones((1, 1, dimension), dtype=np.float32)
    x0 = np.zeros((1, dimension), dtype=np.float32)
    initial_covariance = np.eye(dimension, dtype=np.float32)[None] * 1e-6
    identity = np.eye(dimension, dtype=np.float32)
    zeros = np.zeros_like(identity)
    actual, covariance = batched_kalman_filter_rollout_fused(
        z, x0, initial_covariance, identity, identity, zeros, zeros, damp=True
    )
    expected_gain = np.linalg.solve(
        initial_covariance[0].astype(np.float64) + 1e-6 * np.eye(dimension),
        initial_covariance[0].astype(np.float64),
    )
    np.testing.assert_allclose(
        actual[0, 0], expected_gain @ np.ones(dimension), rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        covariance[0, 0],
        initial_covariance[0] - expected_gain @ initial_covariance[0],
        rtol=1e-6,
        atol=1e-12,
    )


def test_batch_rollout_shapes_and_finite():
    rng = np.random.default_rng(0)
    b, t, dx, dz, du = 3, 8, 2, 1, 1
    z = rng.standard_normal((b, t, dz), dtype=np.float32)
    u = rng.standard_normal((b, t, du), dtype=np.float32)
    x0 = np.zeros((b, dx), dtype=np.float32)
    initial_covariance = np.repeat(np.eye(dx, dtype=np.float32)[None, ...], b, axis=0)
    transition_matrix = np.array([[1.0, 0.1], [0.0, 1.0]], dtype=np.float32)
    control_matrix = np.array([[0.005], [0.1]], dtype=np.float32)
    observation_matrix = np.array([[1.0, 0.0]], dtype=np.float32)
    process_noise = np.eye(dx, dtype=np.float32) * 0.01
    measurement_noise = np.array([[0.1]], dtype=np.float32)
    x, covariance = batched_kalman_filter_rollout_fused(
        z,
        x0,
        initial_covariance,
        transition_matrix,
        observation_matrix,
        process_noise,
        measurement_noise,
        u=u,
        control_matrix=control_matrix,
    )
    assert x.shape == (b, t, dx)
    assert covariance.shape == (b, t, dx, dx)
    assert np.isfinite(x).all() and np.isfinite(covariance).all()


def test_rejects_bad_dx():
    z = np.zeros((1, 1, 1), dtype=np.float32)
    x0 = np.zeros((1, 5), dtype=np.float32)
    initial_covariance = np.eye(5, dtype=np.float32)[None, ...]
    with pytest.raises(ValueError):
        batched_kalman_filter_rollout_fused(
            z,
            x0,
            initial_covariance,
            np.eye(5, dtype=np.float32),
            np.zeros((1, 5), dtype=np.float32),
            np.eye(5, dtype=np.float32),
            np.eye(1, dtype=np.float32),
        )


def test_rejects_bad_rank():
    with pytest.raises(ValueError):
        batched_kalman_filter_rollout_fused(
            np.zeros((2,), dtype=np.float32),
            np.zeros((1, 1), dtype=np.float32),
            np.eye(1, dtype=np.float32)[None],
            np.eye(1, dtype=np.float32),
            np.eye(1, dtype=np.float32),
            np.eye(1, dtype=np.float32),
            np.eye(1, dtype=np.float32),
        )

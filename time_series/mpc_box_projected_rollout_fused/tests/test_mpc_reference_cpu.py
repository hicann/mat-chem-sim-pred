# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference tests for MPC box-projected rollout."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "mpc_cpu_reference", ROOT / "reference" / "reference.py"
)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
mpc_box_projected_rollout = reference.mpc_box_projected_rollout
host_params_accepted = reference.host_params_accepted


def test_box_projection_respects_bounds():
    rng = np.random.default_rng(20261027)
    batch_size, horizon, state_size, control_size = 2, 5, 2, 1
    x0 = rng.normal(size=(batch_size, state_size)).astype(np.float32) * 0.1
    u_init = rng.normal(size=(batch_size, horizon, control_size)).astype(np.float32)
    state_matrix = (
        np.eye(state_size, dtype=np.float32)[None, :, :].repeat(batch_size, axis=0)
        * 0.9
    )
    control_matrix = (
        rng.normal(size=(batch_size, state_size, control_size)).astype(np.float32) * 0.1
    )
    x_ref = np.zeros((batch_size, horizon, state_size), dtype=np.float32)
    q = np.ones(state_size, dtype=np.float32)
    r = np.ones(control_size, dtype=np.float32) * 0.1
    u_min = np.array([-0.2], dtype=np.float32)
    u_max = np.array([0.2], dtype=np.float32)
    u_opt, u0 = mpc_box_projected_rollout(
        x0,
        u_init,
        state_matrix,
        control_matrix,
        x_ref,
        q,
        r,
        u_min,
        u_max,
        optimization=(8, 0.05),
    )
    assert u_opt.shape == (batch_size, horizon, control_size)
    assert u0.shape == (batch_size, control_size)
    assert np.all(u_opt >= u_min - 1e-6)
    assert np.all(u_opt <= u_max + 1e-6)
    np.testing.assert_allclose(u0, u_opt[:, 0, :], atol=0)


def test_zero_iters_returns_clipped_init_only_via_positive_iters_path():
    # num_iters must be >0 on device host; reference still accepts positive.
    batch_size, horizon, state_size, control_size = 1, 3, 2, 1
    x0 = np.zeros((batch_size, state_size), dtype=np.float32)
    u_init = np.array([[[0.5], [-0.5], [0.0]]], dtype=np.float32)
    state_matrix = np.eye(state_size, dtype=np.float32)[None, :, :]
    control_matrix = np.zeros((batch_size, state_size, control_size), dtype=np.float32)
    x_ref = np.zeros((batch_size, horizon, state_size), dtype=np.float32)
    q = np.ones(state_size, dtype=np.float32)
    r = np.ones(control_size, dtype=np.float32)
    u_min = np.array([-0.25], dtype=np.float32)
    u_max = np.array([0.25], dtype=np.float32)
    u_opt, _ = mpc_box_projected_rollout(
        x0,
        u_init,
        state_matrix,
        control_matrix,
        x_ref,
        q,
        r,
        u_min,
        u_max,
        optimization=(1, 0.0),
    )
    np.testing.assert_allclose(
        u_opt[0, :, 0], np.array([0.25, -0.25, 0.0], dtype=np.float32), atol=1e-6
    )


@pytest.mark.parametrize("horizon,state_size,control_size", [(4, 2, 1), (8, 4, 2)])
def test_finite_output(horizon, state_size, control_size):
    rng = np.random.default_rng(7 + horizon)
    batch_size = 3
    x0 = rng.normal(size=(batch_size, state_size)).astype(np.float32) * 0.05
    u_init = (
        rng.normal(size=(batch_size, horizon, control_size)).astype(np.float32) * 0.05
    )
    state_matrix = (
        np.eye(state_size, dtype=np.float32)[None].repeat(batch_size, 0) * 0.8
    )
    control_matrix = (
        rng.normal(size=(batch_size, state_size, control_size)).astype(np.float32)
        * 0.05
    )
    x_ref = rng.normal(size=(batch_size, horizon, state_size)).astype(np.float32) * 0.05
    q = np.ones(state_size, dtype=np.float32)
    r = np.ones(control_size, dtype=np.float32) * 0.2
    u_min = -np.ones(control_size, dtype=np.float32)
    u_max = np.ones(control_size, dtype=np.float32)
    problem = (x0, u_init, state_matrix, control_matrix, x_ref, q, r, u_min, u_max)
    u_opt, u0 = mpc_box_projected_rollout(*problem, optimization=(5, 0.05))
    assert np.isfinite(u_opt).all() and np.isfinite(u0).all()


def test_rejects_mismatched_dynamics():
    x0 = np.zeros((1, 2), dtype=np.float32)
    controls = np.zeros((1, 3, 1), dtype=np.float32)
    bad_a = np.zeros((1, 3, 3), dtype=np.float32)
    dynamics = np.zeros((1, 2, 1), dtype=np.float32)
    target = np.zeros((1, 3, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="incompatible dynamics shape"):
        mpc_box_projected_rollout(
            x0,
            controls,
            bad_a,
            dynamics,
            target,
            np.ones(2),
            np.ones(1),
            -np.ones(1),
            np.ones(1),
            (1, 0.1),
        )


def test_host_gate_mirror_rejects_excessive_iters():
    assert host_params_accepted(4, 10, 2, 1, 1, 0.05)
    assert host_params_accepted(4, 32, 8, 4, 256, 0.05)
    assert not host_params_accepted(4, 10, 2, 1, 0, 0.05)
    assert not host_params_accepted(4, 10, 2, 1, -1, 0.05)
    assert not host_params_accepted(4, 10, 2, 1, 257, 0.05)
    assert not host_params_accepted(4, 10, 2, 1, 10**9, 0.05)
    assert not host_params_accepted(4, 10, 2, 1, 10, float("nan"))
    assert not host_params_accepted(4, 10, 2, 1, 10, 0.0)
    assert not host_params_accepted(4, 10, 2, 1, 10, 0.05, pointers_ok=False)


def test_two_step_analytic_costate_and_clipping():
    """Only the first control reaches the lower bound after one gradient step."""
    one = np.ones((1, 1, 1), np.float32)
    controls, command = mpc_box_projected_rollout(
        np.array([[2]], np.float32), np.zeros((1, 2, 1), np.float32), one, one,
        np.array([[[0], [1]]], np.float32), one.ravel(), one.ravel(),
        np.array([-0.375], np.float32), one.ravel(), (1, 0.25),
    )
    np.testing.assert_array_equal(controls, [[[-0.375], [-0.25]]])
    np.testing.assert_array_equal(command, [[-0.375]])


def test_validate_benchmark_help_without_npu():
    script = ROOT / "tests" / "validate_benchmark.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--build-dir" in proc.stdout

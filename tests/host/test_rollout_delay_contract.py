# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the documented discrete recurrence against real CPU reference functions.

The oracle indexes the complete control history directly; it does not use the
production delay queue. No NPU API or kernel function is created or invoked.
"""

import importlib
import itertools
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

MODELS = {
    "ipdt": ("pid_ipdt_batch_rollout_reference.py", {}),
    "fopdt": ("pid_fopdt_closed_loop_reference.py", {"a": 0.5}),
    "sopdt": ("pid_sopdt_batch_rollout_reference.py", {"a1": 0.9, "a2": -0.2}),
}


def load_reference(model):
    filename, extras = MODELS[model]
    module = importlib.import_module(
        "pid.common." + Path(filename).stem
    )
    if model == "ipdt":
        case_type, scorer = module.IpdtClosedLoopCase, module.ipdt_batch_rollout_score
    elif model == "fopdt":
        case_type, scorer = module.FopdtClosedLoopCase, module.fopdt_closed_loop_score
    elif model == "sopdt":
        case_type, scorer = module.SopdtClosedLoopCase, module.sopdt_batch_rollout_score

    def simulate(**parameters):
        weight_names = (
            "settle_band",
            "overshoot_weight",
            "settling_weight",
            "control_weight",
        )
        weights = {name: parameters.pop(name) for name in weight_names}
        scalar_inputs = {
            name: parameters.pop(name) for name in ("sim_steps", "sample_interval")
        }
        values = {
            name: np.asarray([value], dtype=np.int32 if name == "delay" else np.float64)
            for name, value in parameters.items()
        }
        results, best_idx = scorer(case_type(**values, **scalar_inputs), **weights)
        assert results.shape == (1, 8) and best_idx.tolist() == [0]
        return tuple(results[0, [0, 4, 5, 6, 7]])

    return simulate, extras


class RolloutSettings(NamedTuple):
    """Inputs to the independent history-indexed simulation oracle."""

    initial: float
    target: float
    gains: tuple[float, float, float]
    dt: float
    steps: int


def documented_trajectory(model, delay, settings):
    initial, target, gains, dt, steps = settings
    states, errors, controls = [initial], [], []
    for step in range(steps):
        error = target - states[-1]
        previous_error = errors[-1] if errors else target - initial
        errors.append(error)
        control = gains[0] * error + gains[1] * dt * math.fsum(errors)
        control += gains[2] * (error - previous_error) / max(dt, 1.0e-6)
        controls.append(min(10.0, max(-10.0, control)))
        delayed_control = controls[step - delay] if step >= delay else 0.0
        previous_state = states[-2] if len(states) > 1 else initial
        autonomous = {
            "ipdt": states[-1],
            "fopdt": 0.5 * states[-1],
            "sopdt": 0.9 * states[-1] - 0.2 * previous_state,
        }[model]
        states.append(autonomous + delayed_control)
    return np.asarray(states[1:]), np.asarray(controls)


def documented_metrics(states, controls, target, dt):
    errors = np.abs(target - states)
    iae = float(np.sum(errors)) * dt
    ise = float(np.dot(errors, errors)) * dt
    overshoot = max(0.0, float(np.max(states - target)))
    unsettled = np.flatnonzero(errors > 0.02)
    settling = float(unsettled[-1] + 1) * dt if unsettled.size else 0.0
    energy = float(np.dot(controls, controls)) * dt
    score = iae + 7.0 * overshoot + 0.11 * settling + 0.003 * energy
    return score, iae, ise, overshoot, settling


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("delay", range(32))
def test_all_documented_delay_values_against_history_oracle(model, delay):
    simulate, extras = load_reference(model)
    gains = [(1.0, 0.0, 0.0), (0.6, 0.03, 0.1), (3.0, 0.2, 0.7), (20.0, 2.0, 1.0)]
    differences = []
    for initial_target, pid, dt in itertools.product(
        [(0.0, 1.0), (0.0, -1.0), (0.3, 1.0)], gains, [0.5, 1.0]
    ):
        initial, target = initial_target
        states, controls = documented_trajectory(
            model, delay, RolloutSettings(initial, target, pid, dt, delay + 8)
        )
        # The public scorer returns float32 result records.
        expected = np.asarray(
            documented_metrics(states, controls, target, dt), dtype=np.float32
        )
        actual = simulate(
            b=1.0,
            delay=delay,
            y0=initial,
            sp=target,
            kp=pid[0],
            ki=pid[1],
            kd=pid[2],
            sim_steps=delay + 8,
            sample_interval=dt,
            settle_band=0.02,
            overshoot_weight=7.0,
            settling_weight=0.11,
            control_weight=0.003,
            **extras,
        )
        if not np.allclose(actual, expected, rtol=2.0e-7, atol=1.0e-7):
            differences.append((initial_target, pid, dt, actual, expected))
    assert not differences, differences[:3]


@pytest.mark.parametrize("model", MODELS)
def test_zero_delay_first_updated_state_is_scored(model):
    simulate, extras = load_reference(model)
    actual = simulate(
        b=1.0,
        delay=0,
        y0=0.0,
        sp=1.0,
        kp=1.0,
        ki=0.0,
        kd=0.0,
        sim_steps=1,
        sample_interval=1.0,
        settle_band=0.02,
        overshoot_weight=0.0,
        settling_weight=0.0,
        control_weight=0.0,
        **extras,
    )
    # e0=1,u0=1,y1=1. IAE/ISE and settling are evaluated after this update.
    assert actual == (0.0, 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("model", MODELS)
def test_public_benchmark_keeps_measurement_contract(model):
    filename, _ = MODELS[model]
    module = importlib.import_module(
        "pid.common." + Path(filename).stem
    )
    result = module.benchmark_reference(2, 3, 8, iters=2)
    assert result.keys() == {
        "batch",
        "candidates",
        "sim_steps",
        "cpu_loop_ms_avg",
        "simulated_steps",
    }
    assert (result["batch"], result["candidates"], result["sim_steps"]) == (2, 3, 8)
    assert result["simulated_steps"] == 48.0
    assert np.isfinite(result["cpu_loop_ms_avg"]) and result["cpu_loop_ms_avg"] > 0

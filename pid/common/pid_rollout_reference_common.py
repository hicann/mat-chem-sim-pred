# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Shared scalar PID rollout and selection for all three plant models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

RESULT_NAMES = (
    "best_score",
    "best_kp",
    "best_ki",
    "best_kd",
    "best_iae",
    "best_ise",
    "best_overshoot",
    "best_settling_time",
)


class RolloutInputs(NamedTuple):
    delay: np.ndarray
    initial_output: np.ndarray
    setpoint: np.ndarray
    gains: tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Plant:
    gain: float
    delay: int
    initial_output: float
    setpoint: float
    first_pole: float | None = None
    second_pole: float | None = None


@dataclass(frozen=True)
class ScoreWeights:
    settle_band: float
    overshoot: float
    settling: float
    control: float


def make_rollout_inputs(rng, batch, candidates):
    """Generate common fixtures after the caller has selected its plant coefficients."""
    delay = rng.integers(1, 16, size=batch, dtype=np.int32)
    initial_output = rng.uniform(-0.2, 0.2, size=batch).astype(np.float32)
    setpoint = np.ones(batch, dtype=np.float32)
    gains = (
        np.linspace(0.05, 3.0, candidates, dtype=np.float32),
        np.linspace(0.0, 0.35, candidates, dtype=np.float32),
        np.linspace(0.0, 0.25, candidates, dtype=np.float32),
    )
    return RolloutInputs(delay, initial_output, setpoint, gains)


def simulate_candidate(plant, gains, sim_steps, sample_interval, weights):
    """Run a single controller while keeping each plant's arithmetic order."""
    kp, ki, kd = gains
    a1, a2, b = plant.first_pole, plant.second_pole, plant.gain
    delay = min(max(0, plant.delay), 31)
    u_hist = [0.0] * delay
    head = 0
    y = plant.initial_output
    y_prev = y
    sp = plant.setpoint
    integral = 0.0
    prev_error = sp - y
    iae = 0.0
    ise = 0.0
    max_overshoot = 0.0
    last_unsettled = 0.0
    control_energy = 0.0
    for step in range(sim_steps):
        error = sp - y
        integral += error * sample_interval
        derivative = (error - prev_error) / max(sample_interval, 1.0e-6)
        u = kp * error + ki * integral + kd * derivative
        u = min(max(u, -10.0), 10.0)
        if delay == 0:
            delayed_u = u
        else:
            delayed_u = u_hist[head]
            u_hist[head] = u
            head = (head + 1) % delay
        if a2 is not None:
            y, y_prev = a1 * y + a2 * y_prev + b * delayed_u, y
        elif a1 is None:
            y = y + b * delayed_u
        else:
            y = a1 * y + b * delayed_u
        abs_error = abs(sp - y)
        iae += abs_error * sample_interval
        ise += abs_error * abs_error * sample_interval
        max_overshoot = max(max_overshoot, y - sp)
        control_energy += u * u * sample_interval
        if abs_error > weights.settle_band:
            last_unsettled = (step + 1) * sample_interval
        prev_error = error
    overshoot = max(max_overshoot, 0.0)
    score = iae + weights.overshoot * overshoot + weights.settling * last_unsettled + weights.control * control_energy
    return score, iae, ise, overshoot, last_unsettled


def best_rollout(case, make_plant, weights, batch):
    """Score all candidate gains and keep the earliest candidate on a tie."""
    candidates = case.kp.shape[0]
    results = np.zeros((batch, len(RESULT_NAMES)), dtype=np.float32)
    best_idx = np.zeros(batch, dtype=np.int32)
    if candidates == 0:
        results.fill(np.nan)
        return results, best_idx
    for batch_index in range(batch):
        best_score = float("inf")
        best_values = None
        plant = make_plant(case, batch_index)
        for candidate in range(candidates):
            gains = (case.kp[candidate], case.ki[candidate], case.kd[candidate])
            score, iae, ise, overshoot, settling = simulate_candidate(
                plant, tuple(map(float, gains)), case.sim_steps, case.sample_interval, weights
            )
            if score < best_score:
                best_score = score
                best_idx[batch_index] = candidate
                best_values = (score, *gains, iae, ise, overshoot, settling)
        results[batch_index] = np.asarray(best_values, dtype=np.float32)
    return results, best_idx


def benchmark_rollout(make_case, score, batch, candidates, sim_steps, iters):
    case = make_case(batch=batch, candidates=candidates, sim_steps=sim_steps)
    score(case)
    start = time.perf_counter()
    for _ in range(iters):
        score(case)
    cpu_ms = (time.perf_counter() - start) * 1000.0 / iters
    return {
        "batch": batch,
        "candidates": candidates,
        "sim_steps": sim_steps,
        "cpu_loop_ms_avg": cpu_ms,
        "simulated_steps": float(batch * candidates * sim_steps),
    }

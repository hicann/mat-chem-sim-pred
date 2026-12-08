#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

import numpy as np

common = import_module(f"{__package__ + '.' if __package__ else ''}pid_rollout_reference_common")
RESULT_NAMES = common.RESULT_NAMES


@dataclass
class SopdtClosedLoopCase:
    a1: np.ndarray
    a2: np.ndarray
    b: np.ndarray
    delay: np.ndarray
    y0: np.ndarray
    sp: np.ndarray
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray
    sample_interval: float
    sim_steps: int


def make_sopdt_batch_rollout_case(
    batch: int = 128,
    candidates: int = 1024,
    sim_steps: int = 2048,
    seed: int = 2031,
) -> SopdtClosedLoopCase:
    rng = np.random.default_rng(seed)
    tau1 = rng.uniform(8.0, 40.0, size=batch).astype(np.float32)
    tau2 = rng.uniform(2.0, 10.0, size=batch).astype(np.float32)
    gain = rng.uniform(0.6, 1.8, size=batch).astype(np.float32)
    dt = 1.0
    # The discrete SOPDT recurrence uses the sum and negative product of the two stable poles.
    p1 = np.exp(-dt / tau1)
    p2 = np.exp(-dt / tau2)
    a1 = (p1 + p2).astype(np.float32)
    a2 = (-p1 * p2).astype(np.float32)
    b = (gain * (1.0 - p1) * (1.0 - p2)).astype(np.float32)
    data = common.make_rollout_inputs(rng, batch, candidates)
    return SopdtClosedLoopCase(a1, a2, b, data.delay, data.initial_output, data.setpoint, *data.gains, dt, sim_steps)


def _plant_parameters(case: SopdtClosedLoopCase, index: int) -> common.Plant:
    return common.Plant(
        gain=float(case.b[index]),
        delay=int(case.delay[index]),
        initial_output=float(case.y0[index]),
        setpoint=float(case.sp[index]),
        first_pole=float(case.a1[index]),
        second_pole=float(case.a2[index]),
    )


def sopdt_batch_rollout_score(
    case: SopdtClosedLoopCase,
    settle_band: float = 0.02,
    overshoot_weight: float = 50.0,
    settling_weight: float = 0.02,
    control_weight: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    weights = common.ScoreWeights(settle_band, overshoot_weight, settling_weight, control_weight)
    return common.best_rollout(case, _plant_parameters, weights, case.b.shape[0])


def benchmark_reference(batch: int, candidates: int, sim_steps: int, iters: int = 3) -> dict[str, float]:
    return common.benchmark_rollout(
        make_sopdt_batch_rollout_case, sopdt_batch_rollout_score, batch, candidates, sim_steps, iters
    )

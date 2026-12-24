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

import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


METRIC_NAMES = (
    "mean_pv",
    "std_pv_sample",
    "std_pv_population",
    "cp",
    "cpk",
    "pp",
    "ppk",
    "harris_index",
    "iae",
    "ise",
    "itae",
    "mae",
    "rmse",
    "max_abs_error",
    "out_of_spec_ratio",
    "out_of_spec_count",
    "overshoot_ratio",
    "undershoot_ratio",
    "settling_time",
    "final_abs_error",
)


@dataclass
class ControlPerformanceCase:
    pv: np.ndarray
    sp: np.ndarray
    lsl: np.ndarray
    usl: np.ndarray
    mv_variance: np.ndarray


def make_control_performance_case(batch: int = 128, n: int = 4096, seed: int = 2027) -> ControlPerformanceCase:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[None, :]
    loop = np.arange(batch, dtype=np.float32)[:, None]
    sp = 50.0 + 0.35 * np.sin(2.0 * np.pi * (t * (1.0 + (loop % 5.0) * 0.05)))
    drift = -0.25 + 0.5 * loop / max(1, batch - 1)
    oscillation = 0.6 * np.sin(2.0 * np.pi * (t * (2.0 + (loop % 7.0) * 0.03) + loop * 0.013))
    noise = rng.normal(loc=0.0, scale=0.08, size=(batch, n)).astype(np.float32)
    pv = sp + drift + oscillation + noise
    if batch > 0 and n >= 16:
        pv[0, 0] = 53.8
        pv[0, 1] = 46.2
        pv[-1, -1] = 54.0
    lsl = np.full(batch, 47.0, dtype=np.float32)
    usl = np.full(batch, 53.0, dtype=np.float32)
    mv_variance = np.full(batch, 0.08, dtype=np.float32)
    return ControlPerformanceCase(pv.astype(np.float32), sp.astype(np.float32), lsl, usl, mv_variance)


def _process_series(pv, sp):
    return np.asarray(pv, dtype=np.float32), np.asarray(sp, dtype=np.float32)


def _fill_capability_metrics(metrics, pv, lsl, usl, mv_variance):
    n = pv.shape[1]
    eps = np.float32(1.0e-6)
    mean = pv.mean(axis=1)
    centered = pv - mean[:, None]
    m2 = np.sum(centered * centered, axis=1)
    var_population = np.maximum(m2 / float(n), 0.0)
    var_sample = m2 / float(max(1, n - 1))
    std_population = np.sqrt(var_population)
    std_sample = np.sqrt(np.maximum(var_sample, 0.0))
    denom_sample = 3.0 * np.maximum(std_sample, eps)
    denom_population = 3.0 * np.maximum(std_population, eps)
    spec_width = np.maximum(usl - lsl, eps)
    cpu = (usl - mean) / denom_sample
    cpl = (mean - lsl) / denom_sample
    ppu = (usl - mean) / denom_population
    ppl = (mean - lsl) / denom_population
    harris = np.clip(mv_variance / np.maximum(var_population, eps), 0.0, 1.0)

    metrics[:, 0] = mean
    metrics[:, 1] = std_sample
    metrics[:, 2] = std_population
    metrics[:, 3] = spec_width / (2.0 * denom_sample)
    metrics[:, 4] = np.minimum(cpu, cpl)
    metrics[:, 5] = spec_width / (2.0 * denom_population)
    metrics[:, 6] = np.minimum(ppu, ppl)
    metrics[:, 7] = harris
    return spec_width


def _fill_response_metrics(metrics, pv, sp, lsl, usl, spec_width, sample_interval, settle_band):
    n = pv.shape[1]
    error = sp - pv
    abs_error = np.abs(error)
    err_sq = error * error
    time_axis = (np.arange(n, dtype=np.float32) * np.float32(sample_interval))[None, :]
    out = (pv < lsl[:, None]) | (pv > usl[:, None])
    out_count = out.sum(axis=1).astype(np.float32)
    positive_deviation = np.maximum(pv - sp, 0.0)
    negative_deviation = np.maximum(sp - pv, 0.0)
    unsettled = abs_error > np.float32(settle_band)
    any_unsettled = unsettled.any(axis=1)
    last_unsettled = np.where(any_unsettled, n - 1 - np.argmax(unsettled[:, ::-1], axis=1), -1)
    settling_time = np.where(any_unsettled, (last_unsettled + 1).astype(np.float32) * sample_interval, 0.0)
    metrics[:, 8] = abs_error.sum(axis=1) * sample_interval
    metrics[:, 9] = err_sq.sum(axis=1) * sample_interval
    metrics[:, 10] = (time_axis * abs_error).sum(axis=1) * sample_interval
    metrics[:, 11] = abs_error.mean(axis=1)
    metrics[:, 12] = np.sqrt(err_sq.mean(axis=1))
    metrics[:, 13] = abs_error.max(axis=1)
    metrics[:, 14] = out_count / float(n)
    metrics[:, 15] = out_count
    metrics[:, 16] = positive_deviation.max(axis=1) / spec_width
    metrics[:, 17] = negative_deviation.max(axis=1) / spec_width
    metrics[:, 18] = settling_time
    metrics[:, 19] = abs_error[:, -1]


def control_performance_metrics(
    pv: np.ndarray,
    sp: np.ndarray,
    lsl: np.ndarray,
    usl: np.ndarray,
    mv_variance: np.ndarray,
    sample_interval: float = 1.0,
    settle_band: float = 0.1,
) -> np.ndarray:
    pv, sp = _process_series(pv, sp)
    lsl = np.asarray(lsl, dtype=np.float32)
    usl = np.asarray(usl, dtype=np.float32)
    mv_variance = np.asarray(mv_variance, dtype=np.float32)
    if pv.ndim != 2 or sp.shape != pv.shape:
        raise ValueError("pv and sp must have shape [batch, n]")
    if lsl.shape != (pv.shape[0],) or usl.shape != (pv.shape[0],) or mv_variance.shape != (pv.shape[0],):
        raise ValueError("lsl/usl/mv_variance must have shape [batch]")

    batch, n = pv.shape
    metrics = np.zeros((batch, len(METRIC_NAMES)), dtype=np.float32)
    if n <= 0:
        return metrics

    spec_width = _fill_capability_metrics(metrics, pv, lsl, usl, mv_variance)
    _fill_response_metrics(metrics, pv, sp, lsl, usl, spec_width, sample_interval, settle_band)
    return metrics


class _LoopMetrics(NamedTuple):
    mean: float
    m2: float
    count: float
    out_count: float
    abs_error_sum: float
    ise: float
    itae: float
    max_abs_error: float
    max_positive: float
    max_negative: float
    last_unsettled_time: float


def _collect_loop_metrics(pv, sp, lsl, usl, sample_interval, settle_band):
    mean = 0.0
    m2 = 0.0
    count = 0.0
    out_count = 0.0
    abs_error_sum = 0.0
    ise = 0.0
    itae = 0.0
    max_abs_error = 0.0
    max_positive = 0.0
    max_negative = 0.0
    last_unsettled_time = 0.0
    for i, pv_value in enumerate(pv):
        value = float(pv_value)
        target = float(sp[i])
        count += 1.0
        delta = value - mean
        mean += delta / count
        m2 += delta * (value - mean)
        error = target - value
        abs_error = abs(error)
        abs_error_sum += abs_error
        ise += error * error * sample_interval
        itae += (i * sample_interval) * abs_error * sample_interval
        max_abs_error = max(max_abs_error, abs_error)
        max_positive = max(max_positive, value - target)
        max_negative = max(max_negative, target - value)
        if abs_error > settle_band:
            last_unsettled_time = (i + 1) * sample_interval
        if value < float(lsl) or value > float(usl):
            out_count += 1.0
    return _LoopMetrics(
        mean, m2, count, out_count, abs_error_sum, ise, itae,
        max_abs_error, max_positive, max_negative, last_unsettled_time,
    )


def _format_loop_metrics(s, pv, sp, lsl, usl, mv_variance, sample_interval):
    eps = 1.0e-6
    var_population = max(0.0, s.m2 / max(s.count, 1.0))
    var_sample = s.m2 / max(s.count - 1.0, 1.0)
    std_population = float(np.sqrt(var_population))
    std_sample = float(np.sqrt(max(var_sample, 0.0)))
    denom_sample = 3.0 * max(std_sample, eps)
    denom_population = 3.0 * max(std_population, eps)
    width = max(float(usl) - float(lsl), eps)
    cpu = (float(usl) - s.mean) / denom_sample
    cpl = (s.mean - float(lsl)) / denom_sample
    ppu = (float(usl) - s.mean) / denom_population
    ppl = (s.mean - float(lsl)) / denom_population
    harris = min(max(float(mv_variance) / max(var_population, eps), 0.0), 1.0)
    return np.array(
        [
            s.mean,
            std_sample,
            std_population,
            width / (2.0 * denom_sample),
            min(cpu, cpl),
            width / (2.0 * denom_population),
            min(ppu, ppl),
            harris,
            s.abs_error_sum * sample_interval,
            s.ise,
            s.itae,
            s.abs_error_sum / max(s.count, 1.0),
            float(np.sqrt(s.ise / max(s.count * sample_interval, eps))),
            s.max_abs_error,
            s.out_count / max(s.count, 1.0),
            s.out_count,
            max(s.max_positive, 0.0) / width,
            max(s.max_negative, 0.0) / width,
            s.last_unsettled_time,
            abs(float(sp[-1]) - float(pv[-1])),
        ],
        dtype=np.float32,
    )


def control_performance_metrics_cpu_loop(
    pv: np.ndarray,
    sp: np.ndarray,
    lsl: np.ndarray,
    usl: np.ndarray,
    mv_variance: np.ndarray,
    sample_interval: float = 1.0,
    settle_band: float = 0.1,
) -> np.ndarray:
    pv, sp = _process_series(pv, sp)
    batch, _ = pv.shape
    metrics = np.zeros((batch, len(METRIC_NAMES)), dtype=np.float32)
    for index in range(batch):
        lower, upper = lsl[index], usl[index]
        process, setpoint = pv[index], sp[index]
        row = _collect_loop_metrics(process, setpoint, lower, upper, sample_interval, settle_band)
        metrics[index] = _format_loop_metrics(
            row, process, setpoint, lower, upper, mv_variance[index], sample_interval
        )
    return metrics


def benchmark_reference(batch: int, n: int, iters: int = 20) -> dict[str, float]:
    case = make_control_performance_case(batch=batch, n=n)
    control_performance_metrics(case.pv, case.sp, case.lsl, case.usl, case.mv_variance)
    start = time.perf_counter()
    for _ in range(iters):
        control_performance_metrics(case.pv, case.sp, case.lsl, case.usl, case.mv_variance)
    numpy_ms = (time.perf_counter() - start) * 1000.0 / iters

    loop_iters = max(1, min(3, iters))
    start = time.perf_counter()
    for _ in range(loop_iters):
        control_performance_metrics_cpu_loop(case.pv, case.sp, case.lsl, case.usl, case.mv_variance)
    cpu_loop_ms = (time.perf_counter() - start) * 1000.0 / loop_iters
    return {
        "batch": batch,
        "n": n,
        "numpy_vectorized_ms_avg": numpy_ms,
        "cpu_loop_ms_avg": cpu_loop_ms,
        "speedup_numpy_vs_cpu_loop": cpu_loop_ms / numpy_ms,
    }

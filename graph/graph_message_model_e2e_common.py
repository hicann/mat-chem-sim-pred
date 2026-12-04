#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared runtime helpers for graph message fusion model benchmarks."""

from __future__ import annotations

import ctypes
import importlib
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_profiler = importlib.import_module("common.benchmark_profiler")
_runtime = importlib.import_module("common.benchmark_runtime")


LOGGER = logging.getLogger("graph_message_benchmark")


@dataclass
class TimedResult:
    median_ms: float
    output: object
    samples_ms: list[float]


@dataclass
class PairedResult:
    first: TimedResult
    second: TimedResult


def configure_logging() -> None:
    _runtime.configure_benchmark_logger(LOGGER)


def log_json(value, *, indent=None) -> None:
    _runtime.log_benchmark_json(LOGGER, value, indent=indent)


model_benchmark_parser = _runtime.model_benchmark_parser
write_benchmark_json = _runtime.write_benchmark_json


sha256 = _runtime.sha256_file


def load_host_library(build: Path, name: str):
    for directory in (build / "lib", build):
        for path in directory.glob("lib*_kernel_lib.so"):
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    candidates = (build / f"lib{name}_host.so", build / "lib" / f"lib{name}_host.so")
    host = next((path for path in candidates if path.exists()), None)
    if host is None:
        raise FileNotFoundError(f"cannot find host library for {name} under {build}")
    return ctypes.CDLL(str(host), mode=ctypes.RTLD_GLOBAL)


def timed(function, warmup_runs: int, repeat: int) -> TimedResult:
    result = None
    for _ in range(warmup_runs):
        result = function()
    torch_npu.npu.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = function()
        torch_npu.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1_000.0)
    return TimedResult(float(np.median(samples)), result, samples)


def timed_pair(first, second, warmup_runs: int, repeat: int) -> PairedResult:
    samples = ([], [])
    outputs = [None, None]
    with torch.inference_mode():
        for index in range(warmup_runs):
            ordered = (first, second) if index % 2 == 0 else (second, first)
            for function in ordered:
                function()
                torch_npu.npu.synchronize()
        for index in range(repeat):
            order = (0, 1) if index % 2 == 0 else (1, 0)
            for position in order:
                torch_npu.npu.synchronize()
                start = time.perf_counter()
                outputs[position] = (first, second)[position]()
                torch_npu.npu.synchronize()
                samples[position].append((time.perf_counter() - start) * 1_000.0)
    first_result = TimedResult(float(np.median(samples[0])), outputs[0], samples[0])
    second_result = TimedResult(float(np.median(samples[1])), outputs[1], samples[1])
    return PairedResult(first_result, second_result)


def profile_once(function, trace_dir: Path) -> None:
    _profiler.profile_once(function, trace_dir, torch_npu.npu.synchronize)


_profile_rows = _profiler.read_profile_rows


def parse_profile(trace_dir: Path, stage_types=None) -> dict:
    return _profiler.summarize_kernel_profile(
        trace_dir, stage_types, stage_types_key="stage_kernel_types"
    )


def parse_operator_details(trace_dir: Path) -> list[dict]:
    return _profile_rows(trace_dir, "operator_details.csv")


def warmup(function, count: int = 3) -> None:
    with torch.inference_mode():
        for _ in range(count):
            function()
        torch_npu.npu.synchronize()

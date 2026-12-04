#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared runtime helpers for PointNet++ geometry model benchmarks."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_runtime = importlib.import_module("common.benchmark_runtime")


LOGGER = logging.getLogger("pointnet2_geometry_benchmark")


@dataclass
class TimedResult:
    median_ms: float
    samples_ms: list[float]
    output: object


def configure_logging() -> None:
    _runtime.configure_benchmark_logger(LOGGER)


def log_json(value, *, indent=None) -> None:
    _runtime.log_benchmark_json(LOGGER, value, indent=indent)


model_benchmark_parser = _runtime.model_benchmark_parser
write_benchmark_json = _runtime.write_benchmark_json


def timed(callable_, warmup: int, repeat: int) -> TimedResult:
    result = None
    for _ in range(warmup):
        result = callable_()
        torch.npu.synchronize()
    samples = []
    for _ in range(repeat):
        torch.npu.synchronize()
        begin = time.perf_counter()
        result = callable_()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - begin) * 1000.0)
    return TimedResult(float(np.median(samples)), samples, result)


def compare_outputs(expected, actual) -> dict[str, float]:
    difference = (expected - actual).abs()
    return {
        "max_abs_error": float(difference.max().cpu()),
        "mean_abs_error": float(difference.mean().cpu()),
        "top1_agreement": float(
            (expected.argmax(-1) == actual.argmax(-1)).to(torch.float32).mean().cpu()
        ),
    }


sha256 = _runtime.sha256_file


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def load_host_library(build_dir: Path, name: str):
    directories = (build_dir / "lib", build_dir)
    kernels = []
    for directory in directories:
        kernels.extend(directory.glob("lib*_kernel_lib.so"))
    for path in sorted(set(kernels)):
        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    candidates = [directory / f"lib{name}_host.so" for directory in directories]
    host_path = None
    for path in candidates:
        if path.exists():
            host_path = path
            break
    if host_path is None:
        raise FileNotFoundError(f"host library for {name} not found below {build_dir}")
    return ctypes.CDLL(str(host_path), mode=ctypes.RTLD_GLOBAL)

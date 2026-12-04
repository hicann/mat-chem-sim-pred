#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared Level1 torch_npu profiler utilities for candidate qualification."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
_profiler = importlib.import_module("common.benchmark_profiler")


def profile_once(function, trace_dir: Path) -> None:
    _profiler.profile_once(function, trace_dir, torch_npu.npu.synchronize)


def parse_profile(trace_dir: Path, stage_types: set[str]) -> dict:
    result = _profiler.summarize_kernel_profile(
        trace_dir, stage_types, expected_name="kernel CSV",
        include_missing_stage_types=True, stage_types_key="stage_kernel_types",
    )
    by_type = result.pop("by_type")
    result["by_type"] = by_type
    return result


def warmup(function, count: int = 3) -> None:
    with torch.inference_mode():
        for _ in range(count):
            function()
        torch_npu.npu.synchronize()

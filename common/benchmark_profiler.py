# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared TorchNPU profiler setup and kernel trace summaries for benchmarks."""

import csv
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path


def _level_one_config(profiler):
    # TorchNPU exposes this constructor under the documented name, including its
    # leading underscore.
    try:
        from torch_npu.profiler import _ExperimentalConfig
    except ImportError as error:
        raise RuntimeError("This torch_npu version does not support Level1 profiling") from error

    return _ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        l2_cache=False,
        data_simplification=True,
    )


def profile_once(
    function: Callable,
    trace_dir: Path,
    synchronize: Callable[[], None],
    *,
    level_one: bool = True,
) -> None:
    import torch
    from torch_npu import profiler as npu_profiler

    options = {}
    if level_one:
        options["experimental_config"] = _level_one_config(npu_profiler)
    handler = npu_profiler.tensorboard_trace_handler(
        str(trace_dir), analyse_flag=True, async_mode=False
    )
    with (
        torch.inference_mode(),
        npu_profiler.profile(
            activities=[npu_profiler.ProfilerActivity.CPU, npu_profiler.ProfilerActivity.NPU],
            schedule=npu_profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
            on_trace_ready=handler,
            record_shapes=True,
            profile_memory=False,
            with_stack=False,
            with_modules=True,
            **options,
        ) as profiler,
    ):
        function()
        synchronize()
        profiler.step()


def read_profile_rows(trace_dir: Path, filename: str, *, expected_name: str | None = None):
    paths = sorted(trace_dir.glob(f"*/ASCEND_PROFILER_OUTPUT/{filename}"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one {expected_name or filename}, got {paths}")
    with paths[0].open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def summarize_kernel_profile(
    trace_dir: Path,
    stage_types=None,
    *,
    stage_prefix: str = "conservative_stage",
    zero_safe: bool = False,
    expected_name: str | None = None,
    include_missing_stage_types: bool = False,
    stage_types_key: str | None = None,
):
    rows = read_profile_rows(trace_dir, "kernel_details.csv", expected_name=expected_name)
    durations, counts = defaultdict(float), defaultdict(int)
    for row in rows:
        kind = row["Type"].strip()
        durations[kind] += float(row["Duration(us)"].strip())
        counts[kind] += 1
    total = sum(durations.values())
    if include_missing_stage_types and stage_types is not None:
        for kind in stage_types:
            durations.setdefault(kind, 0.0)
    result = {
        "kernel_count": sum(counts.values()),
        "full_model_kernel_us": total,
        "by_type": [
            {
                "type": kind,
                "count": counts[kind],
                "duration_us": duration,
                "full_model_ratio": duration / total if total or not zero_safe else 0.0,
            }
            for kind, duration in sorted(durations.items(), key=lambda item: item[1], reverse=True)
        ],
    }
    if stage_types is not None:
        stage_us = sum(durations[kind] for kind in stage_types)
        result.update({
            f"{stage_prefix}_kernel_us": stage_us,
            f"{stage_prefix}_hotspot_pct": 100.0 * stage_us / total if total or not zero_safe else 0.0,
            (stage_types_key or f"{stage_prefix}_kernel_types"): sorted(stage_types),
        })
    return result

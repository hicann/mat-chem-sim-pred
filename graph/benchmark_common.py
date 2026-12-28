# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared helpers for model-level CSR operator benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_runtime = importlib.import_module("common.benchmark_runtime")


@dataclass
class TimingRecord:
    nodes: int
    edges: int
    channels: int
    resident_ms: float
    custom_ms: float
    expected: torch.Tensor
    actual: torch.Tensor
    extra: dict


def timed(function, warmup, repeat):
    samples, output = _runtime.measure_npu_samples(
        function, warmup, repeat, torch.npu.synchronize
    )
    return float(np.median(samples)), output


def hash_file(path: Path):
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def repeat_layout(layout, copies, nodes):
    if copies == 1:
        return layout
    edges = layout.source.numel()
    fields = {
        "source": torch.cat([layout.source + index * nodes for index in range(copies)]),
        "source_i32": torch.cat(
            [layout.source_i32 + index * nodes for index in range(copies)]
        ),
        "target": torch.cat([layout.target + index * nodes for index in range(copies)]),
        "row_ptr": torch.cat(
            [layout.row_ptr[:-1] + index * edges for index in range(copies)]
            + [layout.row_ptr[-1:] + (copies - 1) * edges]
        ),
    }
    if hasattr(layout, "edge_weight"):
        fields["edge_weight"] = layout.edge_weight.repeat(copies)
    return type(layout)(**fields)


def timing_result(record: TimingRecord):
    result = {
        "nodes": record.nodes,
        "edges": record.edges,
        "channels": record.channels,
        "resident_ms": record.resident_ms,
        "custom_ms": record.custom_ms,
        "speedup": record.resident_ms / record.custom_ms,
        "reduction_pct": (record.resident_ms - record.custom_ms)
        / record.resident_ms
        * 100.0,
        "max_error": float((record.expected - record.actual).abs().max().cpu()),
    }
    result.update(record.extra)
    return result


def relative_metrics(prefix, baseline_ms, custom_ms):
    return {
        f"{prefix}_speedup": baseline_ms / custom_ms,
        f"{prefix}_reduction_pct": (baseline_ms - custom_ms) / baseline_ms * 100.0,
    }


def output_metrics(prefix, expected, actual):
    return {f"{prefix}_max_error": float((expected - actual).abs().max().cpu())}


def setup_runtime(module, build):
    import torch_npu

    _ = torch_npu
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    operator = getattr(module, "CustomOperator", module)
    return device, operator(build.resolve(), device)


def parse_model_arguments(include_bootstrap=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    if include_bootstrap:
        parser.add_argument("--bootstrap-checkpoint", type=Path)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 4, 16, 32, 64])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    return parser.parse_args()


def _model_helpers():
    return {
        "hash_file": hash_file,
        "output_metrics": output_metrics,
        "parse_model_arguments": parse_model_arguments,
        "relative_metrics": relative_metrics,
        "repeat_layout": repeat_layout,
        "setup_runtime": setup_runtime,
        "timed": timed,
    }


def appnp_helpers():
    return _model_helpers()


def sage_helpers():
    return _model_helpers()


def appnp_shape_helpers():
    return TimingRecord, load_module, setup_runtime, timing_result


def sage_shape_helpers():
    return TimingRecord, load_module, setup_runtime, timing_result

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared torch-npu profiler handling for spectral graph benchmarks."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch_npu as torch_npu  # Registers torch.npu before the benchmark runs.
from spectral_benchmark_common import disjoint_copies, write_payload
from torch_geometric.datasets import Planetoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_profiler = importlib.import_module("common.benchmark_profiler")

LOGGER = logging.getLogger(__name__)


def profile_once(function, trace_dir: Path) -> None:
    _profiler.profile_once(function, trace_dir, torch.npu.synchronize)


@dataclass(frozen=True)
class HotspotSpec:
    label: str
    kernel_types: set[str]


def parse_profile(trace_dir: Path, spec: HotspotSpec) -> dict:
    return _profiler.summarize_kernel_profile(
        trace_dir, spec.kernel_types, stage_prefix=spec.label, zero_safe=True,
        expected_name="kernel CSV", include_missing_stage_types=True,
    )


def profile_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4])
    return parser


@dataclass
class ProfileCase:
    function: object
    nodes: int
    edges: int
    details: dict


@dataclass
class ProfileSpec:
    case_builder: object
    model_label: str
    trace_prefix: str
    hotspot: HotspotSpec
    warmup: int = 5


def run_profiles(args, spec: ProfileSpec) -> None:
    results = []
    for copies in args.copies:
        case = spec.case_builder(copies)
        with torch.inference_mode():
            for _ in range(spec.warmup):
                case.function()
            torch.npu.synchronize()
        trace_dir = args.trace_root / f"{spec.trace_prefix}_{copies}"
        profile_once(case.function, trace_dir)
        result = {
            "copies": copies,
            "nodes": case.nodes,
            "edges": case.edges,
            **case.details,
            **parse_profile(trace_dir, spec.hotspot),
        }
        results.append(result)
        LOGGER.info("%s", json.dumps(result, sort_keys=True))
    write_payload(
        args.output,
        {
            "model": spec.model_label,
            "dataset": "Cora",
            "profiler": "torch_npu Level1 complete-model NPU kernel profile",
            "results": results,
        },
    )


@dataclass
class BasisProfileContext:
    data: object
    model: torch.nn.Module
    layout: object
    native: object
    staged_forward: object
    device: torch.device


@dataclass
class BasisProfileSetup:
    model_type: object
    hidden: int
    layout: object
    native: object
    staged_forward: object
    transform: object
    model_label: str
    trace_prefix: str
    kernel_types: set[str]


def basis_profile_case(context: BasisProfileContext, copies: int) -> ProfileCase:
    features, edge_index = disjoint_copies(
        context.data.x, context.data.edge_index, copies
    )
    _, _, source, target, norm = context.layout(edge_index, features.size(0))
    features = features.to(context.device)
    source = source.to(context.device)
    target = target.to(context.device)
    norm = norm.to(context.device)
    basis = partial(context.native, source=source, target=target, norm=norm)
    complete_model = partial(context.staged_forward, context.model, features, basis)
    return ProfileCase(complete_model, int(features.size(0)), int(source.numel()), {})


def load_model(model, checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    return model.eval().to(device)


def run_basis_profile(args, setup: BasisProfileSetup) -> None:
    dataset = Planetoid(str(args.data_root), name="Cora", transform=setup.transform)
    device = torch.device("npu:0")
    model = load_model(
        setup.model_type(dataset.num_features, setup.hidden, dataset.num_classes),
        args.checkpoint,
        device,
    )
    context = BasisProfileContext(
        dataset[0],
        model,
        setup.layout,
        setup.native,
        setup.staged_forward,
        device,
    )
    run_profiles(
        args,
        ProfileSpec(
            partial(basis_profile_case, context),
            setup.model_label,
            setup.trace_prefix,
            HotspotSpec("basis", setup.kernel_types),
        ),
    )

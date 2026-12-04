#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Profile the replaceable propagation stage in complete PyG ARMA."""

import argparse
import importlib
import json
import logging
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch_geometric.transforms as T
import torch_npu as torch_npu  # Registers torch.npu before the benchmark runs.
from benchmark_arma_cora_e2e import (
    ArmaNet,
    disjoint_graph,
    native_stage,
)
from torch_geometric.datasets import Planetoid
from torch_geometric.nn.conv.gcn_conv import gcn_norm

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
_profiler = importlib.import_module("common.benchmark_profiler")

LOGGER = logging.getLogger(__name__)

STAGE_KERNEL_TYPES = {
    "Add",
    "Index",
    "InplaceIndexAdd",
    "Mul",
    "ZerosLike",
}


def profile_once(function, trace_dir: Path) -> None:
    _profiler.profile_once(function, trace_dir, torch.npu.synchronize, level_one=False)


def parse_profile(trace_dir: Path) -> dict:
    result = _profiler.summarize_kernel_profile(
        trace_dir, STAGE_KERNEL_TYPES, stage_prefix="stage",
        expected_name="kernel CSV", include_missing_stage_types=True,
    )
    by_type = result.pop("by_type")
    result["relu_excluded_from_attribution"] = True
    result["by_type"] = by_type
    return result


@dataclass
class ProfileContext:
    data: object
    normalized_index: torch.Tensor
    normalized_weight: torch.Tensor
    model: ArmaNet
    device: torch.device


@dataclass
class ProfileCase:
    function: object
    nodes: int
    edges: int


def _load_context(args) -> ProfileContext:
    dataset = Planetoid(
        str(args.data_root), name="Cora", transform=T.NormalizeFeatures()
    )
    data = dataset[0]
    normalized_index, normalized_weight = gcn_norm(
        data.edge_index,
        None,
        data.num_nodes,
        add_self_loops=False,
        dtype=torch.float32,
    )
    model = ArmaNet(dataset.num_features, dataset.num_classes)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("npu:0")
    return ProfileContext(
        data, normalized_index, normalized_weight, model.eval().to(device), device
    )


def _profile_case(context: ProfileContext, copies: int) -> ProfileCase:
    graph = disjoint_graph(
        context.normalized_index,
        context.normalized_weight,
        context.data.num_nodes,
        copies,
    ).to(context.device)
    features = context.data.x.repeat(copies, 1).to(context.device)
    function = partial(context.model, features, graph, native_stage)
    return ProfileCase(function, int(features.size(0)), int(graph.source.numel()))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4])
    return parser


def main() -> None:
    args = _parser().parse_args()
    context = _load_context(args)
    results = []
    for copies in args.copies:
        case = _profile_case(context, copies)
        with torch.inference_mode():
            for _ in range(3):
                case.function()
            torch.npu.synchronize()
        trace_dir = args.trace_root / f"cora_arma_copies_{copies}"
        profile_once(case.function, trace_dir)
        result = {
            "copies": copies,
            "nodes": case.nodes,
            "edges": case.edges,
            "replaceable_calls": 4,
            **parse_profile(trace_dir),
        }
        results.append(result)
        LOGGER.info("%s", json.dumps(result, sort_keys=True))
    payload = {
        "model": "maintained PyG examples/arma.py",
        "dataset": "Cora",
        "profiler": "torch_npu Level1 complete-model NPU kernel profile",
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()

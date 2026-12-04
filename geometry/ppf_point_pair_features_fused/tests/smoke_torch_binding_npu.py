#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Correctness, stream, stress, and stage benchmark for fused PPF geometry."""

from __future__ import annotations

import argparse
import functools
import json
import logging
import sys
from pathlib import Path

import torch
from reference.reference import ppf_point_pair_features_reference

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "support"))

from matchem_binding_test_support import load_operator_module, timed_synchronized

LOGGER = logging.getLogger(__name__)


def reference(position, normal, source, target):
    return ppf_point_pair_features_reference(position, normal, source, target)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-dir", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def benchmark_sizes(binding):
    results = []
    last_inputs = None
    for nodes, edges in ((1024, 16384), (4096, 65536), (16384, 262144)):
        position = torch.randn(nodes, 3, device="npu")
        normal = torch.nn.functional.normalize(
            torch.randn(nodes, 3, device="npu"), dim=-1
        )
        source = torch.randint(nodes, (edges,), dtype=torch.int32, device="npu")
        target = torch.randint(nodes, (edges,), dtype=torch.int32, device="npu")
        expected = reference(position, normal, source, target)
        actual = binding.ppf_point_pair_features_fused(position, normal, source, target)
        torch.npu.synchronize()
        resident_call = functools.partial(reference, position, normal, source, target)
        custom_call = functools.partial(
            binding.ppf_point_pair_features_fused, position, normal, source, target
        )
        resident_ms = timed_synchronized(resident_call, torch.npu.synchronize)
        custom_ms = timed_synchronized(custom_call, torch.npu.synchronize)
        results.append(
            {
                "nodes": nodes,
                "edges": edges,
                "resident_ms": resident_ms,
                "custom_ms": custom_ms,
                "speedup": resident_ms / custom_ms,
                "max_abs_diff": float((actual - expected).abs().max().cpu()),
            }
        )
        last_inputs = (position, normal, source, target)
    return results, last_inputs


def validate_streams_and_stress(binding, tensors):
    position, normal, source, target = tensors
    stream_a = torch.npu.Stream()
    stream_b = torch.npu.Stream()
    with torch.npu.stream(stream_a):
        output_a = binding.ppf_point_pair_features_fused(
            position, normal, source, target
        )
    with torch.npu.stream(stream_b):
        output_b = binding.ppf_point_pair_features_fused(
            position, normal, source, target
        )
    stream_a.synchronize()
    stream_b.synchronize()
    stream_diff = float((output_a - output_b).abs().max().cpu())
    torch.npu.synchronize()
    before = torch.npu.memory_allocated()
    for _ in range(1000):
        binding.ppf_point_pair_features_fused(position, normal, source, target)
    torch.npu.synchronize()
    return stream_diff, int(torch.npu.memory_allocated() - before)


def main():
    args = parse_args()
    torch.manual_seed(20260817)
    torch.npu.set_device(0)
    binding = load_operator_module(
        args.operator_dir, "ppf_geometry_binding", "torch_binding.py"
    )
    binding.configure(args.build_dir)
    with torch.no_grad():
        results, last_inputs = benchmark_sizes(binding)
        stream_diff, allocator_growth = validate_streams_and_stress(
            binding, last_inputs
        )
    payload = {
        "device": torch.npu.get_device_name(0),
        "workspace_bytes": 0,
        "dual_stream_max_abs_diff": stream_diff,
        "stress_iterations": 1000,
        "allocator_growth_bytes": allocator_growth,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("%s", json.dumps(payload, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NPU regression for the original exact-shape reorder_symmetric_edges_fused schema."""

import argparse
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.dont_write_bytecode = True
LOGGER = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "reorder_golden", HERE / "tests" / "golden.py"
)
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
OP = None


def lists(t):
    return t.cpu().tolist()


def exact(actual, args):
    expected = G.reorder_golden(*(lists(x) for x in args))
    assert lists(actual[0]) == expected[0] and lists(actual[2]) == expected[2]
    for got, want in (
        (actual[1], expected[1]),
        (actual[3], expected[3]),
        (actual[4], expected[4]),
    ):
        reference = torch.tensor(want, dtype=got.dtype).reshape(got.shape)
        assert torch.equal(got.cpu().view(torch.int32), reference.view(torch.int32)), (
            "float output is not bit-exact"
        )


def make_graph(e, b, seed):
    g = torch.Generator().manual_seed(seed)
    edge = torch.randint(0, 11, (2, e), generator=g)
    cell = torch.randint(-1, 2, (e, 3), generator=g).float()
    dist = torch.randn(e, generator=g)
    vector = torch.randn(e, 3, generator=g)
    neighbors = [0] * b
    for i in range(e):
        neighbors[i % b] += 1
    return tuple(
        x.npu()
        for x in (edge, cell, torch.tensor(neighbors, dtype=torch.int64), dist, vector)
    )


def run_perf(warmup, iterations):
    e_count, images, seed = 4096, 64, 7077
    inputs = make_graph(e_count, images, seed)
    exact(OP(*inputs), inputs)

    for _ in range(warmup):
        OP(*inputs)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        OP(*inputs)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    names = ("edge_index", "cell_offsets", "neighbors", "edge_dist", "edge_vector")
    LOGGER.info(
        "%s",
        json.dumps(
            {
                "op": "torch.ops.npu.reorder_symmetric_edges_fused",
                "shapes": {
                    name: list(value.shape) for name, value in zip(names, inputs)
                },
                "config": {"edges": e_count, "images": images, "seed": seed},
                "dtype": {name: str(value.dtype) for name, value in zip(names, inputs)},
                "warmup": warmup,
                "iterations": iterations,
                "timing": "resident_e2e",
                "ms_per_call": elapsed * 1000.0 / iterations,
            },
            sort_keys=True,
        ),
    )


def expect_error(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError("invalid input was accepted")


def _check_invalid_inputs(base):
    bad = list(base)
    bad[0] = bad[0].int()
    expect_error(lambda: OP(*bad))
    bad = list(base)
    bad[3] = bad[3][:-1]
    expect_error(lambda: OP(*bad))
    bad = list(base)
    bad[2] = torch.tensor([1, 1, 1], device="npu")
    expect_error(lambda: OP(*bad))
    expect_error(lambda: OP(*(x.cpu() for x in base)))


def _run_correctness(repeats):
    small = (
        torch.tensor([[0, 1, 2, 2, 3, 1], [1, 0, 2, 2, 1, 3]]).npu(),
        torch.tensor(
            [[1, 2, 3], [4, 5, 6], [-1, 0, 2], [1, 0, 0], [7, 8, 9], [0, 0, -2]],
            dtype=torch.float32,
        ).npu(),
        torch.tensor([4, 2]).npu(),
        torch.tensor([0.25, 0.5, 0.75, 1, 1.25, 1.5]).npu(),
        torch.randn(6, 3).npu(),
    )
    exact(OP(*small), small)
    empty = (
        torch.empty(2, 0, dtype=torch.int64).npu(),
        torch.empty(0, 3).npu(),
        torch.tensor([0]).npu(),
        torch.empty(0).npu(),
        torch.empty(0, 3).npu(),
    )
    exact(OP(*empty), empty)
    for seed in range(30):
        case = make_graph(seed % 43, 1 + seed % 4, 1000 + seed)
        exact(OP(*case), case)
    base = make_graph(17, 3, 77)
    padded = torch.zeros(2, 18, dtype=torch.int64, device="npu")
    padded[:, :17] = base[0]
    nc = (
        padded[:, :17],
        base[1].t().contiguous().t(),
        base[2],
        torch.stack([base[3], base[3]], 1).reshape(-1)[::2],
        torch.stack([base[4], base[4]], 2).reshape(17, 6)[:, ::2],
    )
    assert (
        not nc[0].is_contiguous()
        and not nc[1].is_contiguous()
        and not nc[3].is_contiguous()
        and not nc[4].is_contiguous()
    )
    exact(OP(*nc), nc)
    first = OP(*base)
    for _ in range(repeats - 1):
        exact(OP(*base), base)
    exact(first, base)
    _check_invalid_inputs(base)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lib",
        default=str(HERE / "build" / "libmattergen_reorder_symmetric_edges_ops.so"),
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--perf", action="store_true", help="run resident-input timing")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be nonnegative and --iterations must be positive")
    global OP
    torch.ops.load_library(args.lib)
    OP = torch.ops.npu.reorder_symmetric_edges_fused
    assert torch.npu.is_available()
    if args.perf:
        run_perf(args.warmup, args.iterations)
        return
    _run_correctness(args.repeats)
    LOGGER.info(
        f"PASS: reorder bit-exact deterministic/random/empty/noncontiguous/errors/repeats={args.repeats}"
    )


if __name__ == "__main__":
    main()

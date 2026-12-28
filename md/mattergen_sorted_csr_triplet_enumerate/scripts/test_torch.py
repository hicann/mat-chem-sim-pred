#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NPU exact-order regression for the original sorted_triplets_fused schema."""

import argparse
import importlib.util
import logging
import random
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

sys.dont_write_bytecode = True
LOGGER = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parents[1]
_PERF = SimpleNamespace(
    **runpy.run_path(str(HERE.parent / "common" / "mattergen_perf_utils.py"))
)
SPEC = importlib.util.spec_from_file_location(
    "sorted_golden", HERE / "tests" / "golden.py"
)
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
OP = None


def exact(value, ptr, query):
    actual = OP(value, ptr, query)
    expected = G.sorted_triplets_golden(
        value.cpu().tolist(), ptr.cpu().tolist(), query.cpu().tolist()
    )
    assert tuple(x.cpu().tolist() for x in actual) == expected
    return actual


def case(q_count, rows, seed):
    rng = random.Random(seed)
    shuffled, ptr, query = G.make_sorted_case(q_count, rows, rng)
    return tuple(
        torch.tensor(x, dtype=torch.int64).npu() for x in (shuffled, ptr, query)
    )


def run_perf(warmup, iterations):
    q_count, rows, seed = 2048, 64, 9200
    inputs = case(q_count, rows, seed)
    exact(*inputs)

    for _ in range(warmup):
        OP(*inputs)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        OP(*inputs)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    result = _PERF.PerfResult(
        op="torch.ops.npu.sorted_triplets_fused",
        shapes={
            "value": list(inputs[0].shape),
            "ptr": list(inputs[1].shape),
            "query": list(inputs[2].shape),
        },
        config={"q_count": q_count, "rows": rows, "seed": seed},
        dtype=str(inputs[0].dtype),
        warmup=warmup,
        iterations=iterations,
        timing="resident_e2e",
        ms_per_call=elapsed * 1000.0 / iterations,
    )
    _PERF.log_perf(result)


def expect_error(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError("invalid input was accepted")


def _run_correctness(repeats):
    small = tuple(
        torch.tensor(x, dtype=torch.int64).npu()
        for x in ([2, 0, 1, 3], [0, 3, 4], [0, 0, 0, 1])
    )
    out = exact(*small)
    assert out[0].cpu().tolist()[:2] == [2, 1], "stored order must not be normalized"
    exact(
        torch.empty(0, dtype=torch.int64).npu(),
        torch.tensor([0]).npu(),
        torch.empty(0, dtype=torch.int64).npu(),
    )
    base = None
    for trial in range(40):
        base = case(trial % 33, 1 + trial % 5, 9000 + trial)
        exact(*base)
    nc = tuple(torch.stack([x, x], 1).reshape(-1)[::2] for x in base)
    assert all(not x.is_contiguous() for x in nc)
    exact(*nc)
    first = OP(*base)
    for _ in range(repeats - 1):
        current = OP(*base)
        assert all(torch.equal(a, b) for a, b in zip(first, current))
    expect_error(lambda: OP(base[0].int(), base[1], base[2]))
    expect_error(lambda: OP(base[0].reshape(1, -1), base[1], base[2]))
    expect_error(lambda: OP(base[0].cpu(), base[1].cpu(), base[2].cpu()))
    expect_error(
        lambda: OP(
            torch.tensor([1], device="npu"),
            torch.tensor([0, 1], device="npu"),
            torch.tensor([0], device="npu"),
        )
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser()
    p.add_argument(
        "--lib",
        default=str(
            HERE / "build" / "libmattergen_sorted_csr_triplet_enumerate_ops.so"
        ),
    )
    p.add_argument("--repeats", type=int, default=20)
    _PERF.add_perf_options(p)
    args = _PERF.parse_perf_args(p)
    torch.ops.load_library(args.lib)
    global OP
    OP = torch.ops.npu.sorted_triplets_fused
    assert torch.npu.is_available()
    if args.perf:
        run_perf(args.warmup, args.iterations)
        return
    _run_correctness(args.repeats)
    LOGGER.info(
        f"PASS: sorted-csr-triplet-enumerate exact-order/random/empty/noncontiguous/errors/repeats={args.repeats}"
    )


if __name__ == "__main__":
    main()

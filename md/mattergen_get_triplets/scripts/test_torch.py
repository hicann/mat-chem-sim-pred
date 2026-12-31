#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NPU regression for get_triplets_fused; group order is original edge order.
The operator is integer-exact against stable CSR golden.  It does not promise bit-exact
floating reductions versus torch_sparse paths whose unstable tie order may differ.
"""

import argparse
import importlib.util
import logging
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
    "get_golden", HERE / "tests" / "golden.py"
)
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
OP = None


def exact(edge, atoms):
    actual = OP(edge, atoms)
    expected = G.triplets_golden(edge.cpu().tolist(), atoms)
    assert tuple(x.cpu().tolist() for x in actual) == expected
    return actual


def run_perf(warmup, iterations):
    e_count, atoms, seed = 2048, 64, 8282
    generator = torch.Generator().manual_seed(seed)
    edge = torch.randint(0, atoms, (2, e_count), generator=generator).npu()
    exact(edge, atoms)

    for _ in range(warmup):
        OP(edge, atoms)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        OP(edge, atoms)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    result = _PERF.PerfResult(
        op="torch.ops.npu.get_triplets_fused",
        shapes={"edge_index": list(edge.shape)},
        config={"edges": e_count, "num_atoms": atoms, "seed": seed},
        dtype=str(edge.dtype),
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


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    p = argparse.ArgumentParser()
    p.add_argument(
        "--lib", default=str(HERE / "build" / "libmattergen_get_triplets_ops.so")
    )
    p.add_argument("--repeats", type=int, default=20)
    _PERF.add_perf_options(p)
    args = _PERF.parse_perf_args(p)
    torch.ops.load_library(args.lib)
    global OP
    OP = torch.ops.npu.get_triplets_fused
    assert torch.npu.is_available()
    if args.perf:
        run_perf(args.warmup, args.iterations)
        return
    small = torch.tensor([[0, 1, 0, 1], [0, 0, 0, 1]]).npu()
    out = exact(small, 2)
    assert out[0].cpu().tolist()[:2] == [1, 2]
    exact(torch.empty(2, 0, dtype=torch.int64).npu(), 1)
    g = torch.Generator().manual_seed(8181)
    base = None
    for trial in range(40):
        n, e = 1 + trial % 9, trial % 37
        edge = torch.randint(0, n, (2, e), generator=g).npu()
        base = (edge, n)
        exact(edge, n)
    edge, n = base
    padded = torch.zeros(2, edge.shape[1] + 1, dtype=torch.int64, device="npu")
    padded[:, : edge.shape[1]] = edge
    nc = padded[:, : edge.shape[1]]
    assert not nc.is_contiguous()
    exact(nc, n)
    first = OP(edge, n)
    for _ in range(args.repeats - 1):
        current = OP(edge, n)
        assert all(torch.equal(a, b) for a, b in zip(first, current))
    expect_error(lambda: OP(edge.int(), n))
    expect_error(lambda: OP(edge[0], n))
    expect_error(lambda: OP(edge, 0))
    expect_error(lambda: OP(edge.cpu(), n))
    bad = torch.tensor([[0], [n]], device="npu")
    expect_error(lambda: OP(bad, n))
    LOGGER.info(
        "PASS: get-triplets stable-order/random/empty/noncontiguous/errors/repeats=%s; reduction order not guaranteed",
        args.repeats,
    )


if __name__ == "__main__":
    main()

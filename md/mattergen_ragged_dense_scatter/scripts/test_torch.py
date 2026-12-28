#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stable NPU Torch test entry; forwards to the pytest-adjacent smoke implementation."""

from __future__ import annotations

import argparse
import logging
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from smoke_torch_binding_npu import main as smoke_main, make_case

_PERF = SimpleNamespace(
    **runpy.run_path(str(ROOT.parent / "common" / "mattergen_perf_utils.py"))
)


def _parse_perf_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lib",
        type=Path,
        required=True,
        help="libmattergen_ragged_dense_scatter_ops.so",
    )
    _PERF.add_perf_options(parser)
    return _PERF.parse_perf_args(parser)


def run_perf() -> int:
    import torch
    import torch_npu  # noqa: F401
    from golden_torch import bit_equal, ragged_dense_scatter_golden

    args = _parse_perf_args()
    torch.ops.load_library(str(args.lib.resolve()))
    assert torch.npu.is_available()
    op = torch.ops.npu.ragged_dense_scatter

    num_edges, kmax, rows, columns, seed = 64, 32, 2048, 64, 20261222
    generator = torch.Generator().manual_seed(seed)
    src_cpu, edge_cpu, slot_cpu = make_case(
        num_edges, kmax, rows, columns, generator, "random"
    )
    expected = ragged_dense_scatter_golden(src_cpu, edge_cpu, slot_cpu, num_edges, kmax)
    src, edge, slot = (value.npu() for value in (src_cpu, edge_cpu, slot_cpu))
    actual = op(src, edge, slot, num_edges, kmax)
    if not bit_equal(actual, expected):
        raise AssertionError("perf case: NPU output differs from golden")

    for _ in range(args.warmup):
        op(src, edge, slot, num_edges, kmax)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(args.iterations):
        op(src, edge, slot, num_edges, kmax)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    result = _PERF.PerfResult(
        op="torch.ops.npu.ragged_dense_scatter",
        shapes={
            "src": list(src.shape),
            "id_edge": list(edge.shape),
            "id_slot": list(slot.shape),
            "output": [num_edges, kmax, columns],
        },
        config=_PERF.make_ragged_config(num_edges, kmax, rows, "random", seed),
        dtype=str(src.dtype),
        warmup=args.warmup,
        iterations=args.iterations,
        timing="resident_e2e",
        ms_per_call=elapsed * 1000.0 / args.iterations,
    )
    _PERF.log_perf(result)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    if "--perf" in sys.argv:
        return run_perf()
    return smoke_main()


if __name__ == "__main__":
    raise SystemExit(main())

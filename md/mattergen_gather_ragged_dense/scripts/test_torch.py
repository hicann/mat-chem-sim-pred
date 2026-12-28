#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the gather Torch golden and NPU parity tests with one extension."""

from __future__ import annotations

import argparse
import logging
import os
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

LOGGER = logging.getLogger(__name__)
_PERF = SimpleNamespace(
    **runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "common" / "mattergen_perf_utils.py")
    )
)


def run_perf(library: Path, warmup: int, iterations: int) -> int:
    import torch
    import torch_npu  # noqa: F401

    tests = Path(__file__).resolve().parents[1] / "tests"
    if str(tests) not in sys.path:
        sys.path.insert(0, str(tests))
    from golden_torch import bit_equal, gather_ragged_dense_golden
    from test_mattergen_gather_ragged_dense import make_case

    torch.ops.load_library(str(library))
    assert torch.npu.is_available()
    op = torch.ops.npu.gather_ragged_dense

    num_edges, kmax, rows, columns, seed = 64, 32, 2048, 64, 20261222
    case = make_case(num_edges, kmax, rows, columns, seed=seed, order="random")
    expected = gather_ragged_dense_golden(*case, num_edges, kmax)
    src, id_src, id_edge, id_slot = (value.npu() for value in case)
    actual = op(src, id_src, id_edge, id_slot, num_edges, kmax)
    if not bit_equal(actual, expected):
        raise AssertionError("perf case: NPU output differs from golden")

    for _ in range(warmup):
        op(src, id_src, id_edge, id_slot, num_edges, kmax)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        op(src, id_src, id_edge, id_slot, num_edges, kmax)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    result = _PERF.PerfResult(
        op="torch.ops.npu.gather_ragged_dense",
        shapes={
            "src": list(src.shape),
            "id_src": list(id_src.shape),
            "id_edge": list(id_edge.shape),
            "id_slot": list(id_slot.shape),
            "output": [num_edges, kmax, columns],
        },
        config=_PERF.make_ragged_config(num_edges, kmax, rows, "random", seed),
        dtype=str(src.dtype),
        warmup=warmup,
        iterations=iterations,
        timing="resident_e2e",
        ms_per_call=elapsed * 1000.0 / iterations,
    )
    _PERF.log_perf(result)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lib",
        type=Path,
        required=True,
        help="libmattergen_gather_ragged_dense_ops.so",
    )
    _PERF.add_perf_options(parser)
    args = _PERF.parse_perf_args(parser)
    library = args.lib.resolve()
    if not library.is_file():
        parser.error(f"Torch extension does not exist: {library}")
    os.environ["MATTERGEN_NPU_LIBRARY"] = str(library)
    if args.perf:
        return run_perf(library, args.warmup, args.iterations)
    tests = Path(__file__).resolve().parents[1] / "tests"
    return pytest.main(["-p", "no:cacheprovider", "-q", str(tests)])


if __name__ == "__main__":
    raise SystemExit(main())

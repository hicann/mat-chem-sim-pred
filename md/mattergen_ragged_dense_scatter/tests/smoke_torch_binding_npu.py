# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""NPU smoke for torch.ops.npu.ragged_dense_scatter; no captured tensors are required."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from golden_torch import bit_equal, ragged_dense_scatter_golden

LOGGER = logging.getLogger(__name__)
DEVICE = torch.device("npu")


def make_case(edges, kmax, rows, columns, generator, order):
    flat = torch.randperm(edges * kmax, generator=generator)[:rows]
    if order == "sorted":
        flat = flat.sort().values
    edge, slot = flat // kmax, flat % kmax
    src = torch.randn(rows, columns, generator=generator, dtype=torch.float32)
    return src, edge, slot


def invoke(src, edge, slot, num_edges, kmax):
    return torch.ops.npu.ragged_dense_scatter(
        src.to(DEVICE), edge.to(DEVICE), slot.to(DEVICE), num_edges, kmax
    )


def check_case(name, src, edge, slot, num_edges, kmax):
    expected = ragged_dense_scatter_golden(src, edge, slot, num_edges, kmax)
    actual = invoke(src, edge, slot, num_edges, kmax)
    if not bit_equal(actual, expected):
        raise AssertionError(f"{name}: NPU output differs from golden")


def expect_error(name, fn):
    try:
        fn()
    except (RuntimeError, TypeError, ValueError):
        return
    raise AssertionError(f"{name}: invalid argument was not rejected")


def _run_correctness_cases():
    generator = torch.Generator().manual_seed(20261222)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for order in ("sorted", "random"):
            edges, kmax, rows, columns = 17, 7, 73, 65
            src, edge, slot = make_case(edges, kmax, rows, columns, generator, order)
            check_case(f"{dtype}-{order}", src.to(dtype), edge, slot, edges, kmax)

    ids = torch.empty(0, dtype=torch.int64)
    check_case("empty-T", torch.empty(0, 7), ids, ids, 8, 4)
    check_case("empty-E", torch.empty(0, 7), ids, ids, 0, 4)
    check_case("empty-K", torch.empty(0, 7), ids, ids, 8, 0)
    check_case("empty-C", torch.empty(0, 0), ids, ids, 8, 4)

    flat = torch.arange(16 * 8, dtype=torch.int64)
    check_case("full-density-run", torch.randn(16 * 8, 7), flat // 8, flat % 8, 16, 8)
    check_case(
        "kmax-1",
        torch.randn(5, 3),
        torch.arange(5, dtype=torch.int64),
        torch.zeros(5, dtype=torch.int64),
        5,
        1,
    )

    src_nc = torch.randn(23, 14, device=DEVICE)[:, ::2]
    ids = torch.randperm(8 * 6, generator=generator)[:23]
    edge_nc = torch.stack((ids // 6, ids // 6), dim=1).reshape(-1)[::2].to(DEVICE)
    slot_nc = torch.stack((ids % 6, ids % 6), dim=1).reshape(-1)[::2].to(DEVICE)
    actual = torch.ops.npu.ragged_dense_scatter(src_nc, edge_nc, slot_nc, 8, 6)
    expected = ragged_dense_scatter_golden(
        src_nc.cpu(), edge_nc.cpu(), slot_nc.cpu(), 8, 6
    )
    if not bit_equal(actual, expected):
        raise AssertionError("non-contiguous inputs were not materialized correctly")


def _run_invalid_and_repeat_cases():
    src = torch.randn(4, 3, device=DEVICE)
    edge = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=DEVICE)
    slot = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=DEVICE)
    expect_error(
        "negative-E", lambda: torch.ops.npu.ragged_dense_scatter(src, edge, slot, -1, 1)
    )
    expect_error(
        "negative-K", lambda: torch.ops.npu.ragged_dense_scatter(src, edge, slot, 4, -1)
    )
    expect_error(
        "src-rank", lambda: torch.ops.npu.ragged_dense_scatter(src[0], edge, slot, 4, 1)
    )
    expect_error(
        "id-dtype",
        lambda: torch.ops.npu.ragged_dense_scatter(src, edge.int(), slot, 4, 1),
    )
    expect_error(
        "id-length",
        lambda: torch.ops.npu.ragged_dense_scatter(src, edge[:3], slot, 4, 1),
    )
    expect_error(
        "src-dtype",
        lambda: torch.ops.npu.ragged_dense_scatter(src.int(), edge, slot, 4, 1),
    )
    expect_error(
        "nonempty-empty-domain",
        lambda: torch.ops.npu.ragged_dense_scatter(src, edge, slot, 0, 1),
    )

    first = torch.ops.npu.ragged_dense_scatter(src, edge, slot, 4, 1)
    for _ in range(20):
        if not torch.equal(
            torch.ops.npu.ragged_dense_scatter(src, edge, slot, 4, 1), first
        ):
            raise AssertionError(
                "same-stream repeated calls are not deterministic for unique indices"
            )
    torch.npu.synchronize()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lib",
        type=Path,
        required=True,
        help="libmattergen_ragged_dense_scatter_ops.so",
    )
    args = parser.parse_args()
    torch.ops.load_library(str(args.lib.resolve()))

    _run_correctness_cases()
    _run_invalid_and_repeat_cases()
    LOGGER.info("MattergenRaggedDenseScatter Torch NPU smoke PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

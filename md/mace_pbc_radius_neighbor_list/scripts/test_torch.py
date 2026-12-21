#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import itertools
import logging
import os
import sys
import time

import torch
import torch_npu  # noqa: F401

OP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(OP_ROOT, "tests"))
from golden_torch import golden_pbc_radius_neighbor_list  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _edge_capacity(graph_sizes, shift_count):
    return sum(n * (n - 1) * shift_count + n * (shift_count - 1) for n in graph_sizes)


def _validate_edge_plane(actual, expected, row_count, name, total):
    for edge, row in itertools.product(range(total), range(row_count)):
        if int(actual[row, edge]) != int(expected[row, edge]):
            raise RuntimeError(f"{name} mismatch at edge {edge}")


def _validate_smoke_outputs(first, second, expected, total):
    for actual, repeat in zip(first, second):
        if not torch.equal(actual, repeat):
            raise RuntimeError("PBC direct output is not deterministic")

    actual = tuple(item.cpu() for item in first)
    for actual_tensor, expected_tensor, row_count, name in (
        (actual[0], expected[0], 2, "edge_index"),
        (actual[1], expected[1], 3, "unit_shifts"),
    ):
        _validate_edge_plane(actual_tensor, expected_tensor, row_count, name, total)
    if actual[2].to(torch.int64).tolist() != expected[2].tolist():
        raise RuntimeError("num_edges_per_graph mismatch")
    if int(actual[3][0]) != total:
        raise RuntimeError("num_edges_total mismatch")


def run_perf():
    torch.manual_seed(1234)
    graph_nodes = 256
    graph_count = 2
    positions = torch.rand((graph_nodes * graph_count, 3), dtype=torch.float32)
    ptr = torch.tensor([0, graph_nodes, 2 * graph_nodes], dtype=torch.int32)
    cell = (torch.eye(3) * 6.0).repeat(graph_count, 1, 1).to(torch.float32)
    shifts = torch.tensor(
        list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.int32
    )
    cutoff = 0.75
    e_max = _edge_capacity((graph_nodes, graph_nodes), shifts.shape[0])
    args = (
        positions.npu(),
        ptr.npu(),
        cell.npu(),
        shifts.npu(),
        cutoff,
        e_max,
        graph_nodes,
    )
    for _ in range(3):
        torch.ops.npu.mace_pbc_radius_neighbor_list(*args)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        torch.ops.npu.mace_pbc_radius_neighbor_list(*args)
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1e3
    LOGGER.info(
        f"[perf] N={graph_nodes * graph_count} graphs={graph_count} shifts={shifts.shape[0]} "
        f"e_max={e_max}: {dt:.3f} ms/call (warmup=3, iters={iters}; resident inputs, "
        "includes output allocation, excludes H2D/D2H)"
    )


def main(perf=False):
    torch.ops.load_library(
        os.path.join(OP_ROOT, "build", "libmace_radius_neighbor_list_ops.so")
    )
    positions = torch.tensor(
        [[0.25, 0.25, 0.25], [1.75, 0.25, 0.25], [0.50, 0.50, 0.50]],
        dtype=torch.float32,
    )
    ptr = torch.tensor([0, 2, 3], dtype=torch.int32)
    cell = torch.stack((torch.eye(3) * 2.0, torch.eye(3))).to(torch.float32)
    shifts = torch.tensor([[-1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=torch.int32)
    cutoff = 1.25
    e_max = _edge_capacity((2, 1), shifts.shape[0])
    expected = golden_pbc_radius_neighbor_list(
        positions, ptr=ptr, cells=cell, cutoff=cutoff, shifts=shifts
    )
    total = int(expected[3])
    if total != 4 or expected[2].tolist() != [2, 2]:
        raise RuntimeError("unexpected independent PBC reference")

    args = (
        positions.npu(),
        ptr.npu(),
        cell.npu(),
        shifts.npu(),
        cutoff,
        e_max,
        2,
    )
    first = torch.ops.npu.mace_pbc_radius_neighbor_list(*args)
    second = torch.ops.npu.mace_pbc_radius_neighbor_list(*args)
    _validate_smoke_outputs(first, second, expected, total)
    LOGGER.info(
        "MacePbcRadiusNeighborList Torch smoke PASSED (two graphs, four edges, two calls)"
    )
    if perf:
        run_perf()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--perf", action="store_true", help="run the resident-input microbenchmark"
    )
    main(perf=parser.parse_args().perf)

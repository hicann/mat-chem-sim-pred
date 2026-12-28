# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from __future__ import annotations

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

try:
    from .golden_torch import bit_equal, gather_ragged_dense_golden
except ImportError:
    from golden_torch import bit_equal, gather_ragged_dense_golden


def make_case(edges, kmax, rows, columns, seed=0, order="random"):
    generator = torch.Generator().manual_seed(seed)
    assert 0 <= rows <= edges * kmax
    flat = torch.randperm(max(edges * kmax, 1), generator=generator)[:rows]
    if order == "sorted":
        flat = torch.sort(flat).values
    id_edge = flat // kmax if kmax else torch.empty(rows, dtype=torch.int64)
    id_slot = flat % kmax if kmax else torch.empty(rows, dtype=torch.int64)
    id_src = torch.randint(0, max(edges, 1), (rows,), generator=generator)
    src = torch.randn((edges, columns), generator=generator, dtype=torch.float32)
    return src, id_src, id_edge, id_slot


def test_cpu_golden_against_serial_loop():
    src, id_src, id_edge, id_slot = make_case(5, 4, 13, 16, seed=11)
    actual = gather_ragged_dense_golden(src, id_src, id_edge, id_slot, 5, 4)
    expected = torch.zeros((5, 4, 16), dtype=torch.float32)
    for row in range(id_src.numel()):
        expected[id_edge[row], id_slot[row]] = src[id_src[row]]
    assert bit_equal(actual, expected)


def test_cpu_golden_noncontiguous_and_empty():
    src, id_src, id_edge, id_slot = make_case(4, 3, 9, 8, seed=12, order="sorted")
    src_nc = torch.stack((src, -src), dim=-1).reshape(4, 16)[:, ::2]
    id_src_nc = torch.stack((id_src, id_src), dim=1).reshape(-1)[::2]
    actual = gather_ragged_dense_golden(src_nc, id_src_nc, id_edge, id_slot, 4, 3)
    assert bit_equal(
        actual, gather_ragged_dense_golden(src, id_src, id_edge, id_slot, 4, 3)
    )
    empty = torch.empty(0, dtype=torch.int64)
    zeros = gather_ragged_dense_golden(src, empty, empty, empty, 4, 3)
    assert torch.count_nonzero(zeros) == 0
    assert gather_ragged_dense_golden(
        torch.empty(0, 8), empty, empty, empty, 0, 3
    ).shape == (0, 3, 8)
    assert gather_ragged_dense_golden(src, empty, empty, empty, 4, 0).shape == (4, 0, 8)


@pytest.mark.parametrize(
    "bad",
    (
        "source_range",
        "edge_range",
        "slot_range",
        "negative_index",
        "duplicate_target",
        "bad_columns",
        "bad_dtype",
        "length_mismatch",
    ),
)
def test_cpu_golden_rejects_bad_arguments(bad):
    src, id_src, id_edge, id_slot = make_case(3, 2, 3, 8, seed=13)
    if bad == "source_range":
        id_src[0] = 3
    elif bad == "edge_range":
        id_edge[0] = 3
    elif bad == "slot_range":
        id_slot[0] = 2
    elif bad == "negative_index":
        id_src[0] = -1
    elif bad == "duplicate_target":
        id_edge[1:] = id_edge[0]
        id_slot[1:] = id_slot[0]
    elif bad == "bad_columns":
        src = torch.empty(3, 7)
    elif bad == "bad_dtype":
        src = src.half()
    elif bad == "length_mismatch":
        id_edge = id_edge[:1]
    with pytest.raises(ValueError):
        gather_ragged_dense_golden(src, id_src, id_edge, id_slot, 3, 2)


@pytest.fixture(scope="session")
def npu_library():
    library = os.environ.get("MATTERGEN_NPU_LIBRARY")
    if not library:
        pytest.skip("set MATTERGEN_NPU_LIBRARY to run NPU parity tests")
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU is not available")
    path = Path(library).resolve()
    if not path.is_file():
        pytest.skip(f"Torch extension does not exist: {path}")
    torch.ops.load_library(str(path))
    return path


def run_npu(case, num_edges, kmax):
    src, id_src, id_edge, id_slot = case
    actual = torch.ops.npu.gather_ragged_dense(
        src.to("npu"),
        id_src.to("npu"),
        id_edge.to("npu"),
        id_slot.to("npu"),
        num_edges,
        kmax,
    )
    expected = gather_ragged_dense_golden(
        src, id_src, id_edge, id_slot, num_edges, kmax
    )
    assert bit_equal(actual, expected)
    return actual


@pytest.mark.npu
@pytest.mark.parametrize(
    "edges,kmax,rows,columns,order",
    (
        (7, 5, 20, 64, "random"),
        (16, 8, 128, 8, "sorted"),
        (16, 64, 1024, 8, "sorted"),
        (4, 3, 0, 64, "sorted"),
        (0, 3, 0, 8, "sorted"),
        (4, 0, 0, 8, "sorted"),
        (9, 1, 9, 16, "sorted"),
        (2, 2, 4, 4096, "sorted"),
    ),
)
def test_npu_golden_boundaries(npu_library, edges, kmax, rows, columns, order):
    case = make_case(edges, kmax, rows, columns, seed=rows + columns, order=order)
    run_npu(case, edges, kmax)


@pytest.mark.npu
def test_npu_noncontiguous_stream_and_repeat(npu_library):
    case = make_case(8, 8, 64, 32, seed=101, order="sorted")
    src, id_src, id_edge, id_slot = case
    src_base_cpu = torch.stack((src, -src), dim=-1).reshape(8, 64)
    src_nc_cpu = src_base_cpu[:, ::2]

    def doubled_nc(value):
        return torch.stack((value, value), dim=1).reshape(-1)[::2]

    id_src_nc_cpu = doubled_nc(id_src)
    id_edge_nc_cpu = doubled_nc(id_edge)
    id_slot_nc_cpu = doubled_nc(id_slot)
    src_base_npu = src_base_cpu.to("npu")
    src_nc_npu = src_base_npu[:, ::2]
    id_src_nc_npu = doubled_nc(id_src.to("npu"))
    id_edge_nc_npu = doubled_nc(id_edge.to("npu"))
    id_slot_nc_npu = doubled_nc(id_slot.to("npu"))
    assert not src_nc_npu.is_contiguous()
    assert not id_src_nc_npu.is_contiguous()

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        reference = torch.ops.npu.gather_ragged_dense(
            src_nc_npu, id_src_nc_npu, id_edge_nc_npu, id_slot_nc_npu, 8, 8
        )
    stream.synchronize()
    expected = gather_ragged_dense_golden(
        src_nc_cpu, id_src_nc_cpu, id_edge_nc_cpu, id_slot_nc_cpu, 8, 8
    )
    assert bit_equal(reference, expected)
    for _ in range(20):
        assert bit_equal(
            torch.ops.npu.gather_ragged_dense(
                src_nc_npu, id_src_nc_npu, id_edge_nc_npu, id_slot_nc_npu, 8, 8
            ),
            expected,
        )


@pytest.mark.npu
def test_npu_rejects_bad_arguments(npu_library):
    src, id_src, id_edge, id_slot = (
        value.to("npu") for value in make_case(3, 2, 3, 8, seed=102)
    )

    def call(
        source=src, source_id=id_src, edge=id_edge, slot=id_slot, edges=3, slots=2
    ):
        return torch.ops.npu.gather_ragged_dense(
            source, source_id, edge, slot, edges, slots
        )

    with pytest.raises(RuntimeError):
        call(source=src.half())
    with pytest.raises(RuntimeError):
        call(source_id=id_src.int())
    with pytest.raises(RuntimeError):
        call(edge=id_edge.reshape(1, -1))
    with pytest.raises(RuntimeError):
        call(edge=id_edge[:1])
    with pytest.raises(RuntimeError):
        call(edges=-1)
    with pytest.raises(RuntimeError):
        call(slots=-1)
    with pytest.raises(RuntimeError):
        call(edges=4)
    for columns in (0, 7, 4104):
        with pytest.raises(RuntimeError):
            call(source=torch.empty(3, columns, device="npu"))
    with pytest.raises(RuntimeError):
        call(source=torch.empty(0, 8, device="npu"), edges=0)
    with pytest.raises(RuntimeError):
        call(slots=0)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

REFERENCE_PATH = Path(__file__).parents[1] / "reference" / "reference.py"
SPEC = importlib.util.spec_from_file_location(
    "mace_conv_tp_fused_reference", REFERENCE_PATH
)
REFERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(REFERENCE)

MUL = REFERENCE.MUL
S2 = 2.0**0.5
CG_PATH = Path(__file__).parent / "cg_values.py"
CG_SPEC = importlib.util.spec_from_file_location(
    "mace_conv_tp_fused_cg_values", CG_PATH
)
CG_VALUES = importlib.util.module_from_spec(CG_SPEC)
assert CG_SPEC.loader is not None
CG_SPEC.loader.exec_module(CG_VALUES)
CG = CG_VALUES.CG


def plan_two_blocks():
    """128x0 + 128x1 (x) 1x0 -> 128x0 + 128x1: a scalar path and a vector path."""
    return REFERENCE.build_plan(
        [(MUL, 0), (MUL, 1)],
        [(1, 0)],
        [(MUL, 0), (MUL, 1)],
        [(0, 0, 0, CG[(0, 0, 0)]), (1, 0, 1, CG[(1, 0, 1)])],
    )


def plan_vector_fan():
    """128x1 (x) 1x1 -> 128x0 + 128x1 + 128x2: one input block feeding three output blocks."""
    return REFERENCE.build_plan(
        [(MUL, 1)],
        [(1, 1)],
        [(MUL, 0), (MUL, 1), (MUL, 2)],
        [(0, 0, 0, CG[(1, 1, 0)]), (0, 0, 1, CG[(1, 1, 1)]), (0, 0, 2, CG[(1, 1, 2)])],
    )


def random_inputs(plan, edges, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(edges, plan.dim_in1))
    yt = rng.normal(size=(edges, plan.yt_len))
    w = rng.normal(size=(edges, plan.n_paths, MUL))
    return x, yt, w


def scalar_forward(x, yt, w, plan):
    """The definition, one output element at a time."""
    out = np.zeros((x.shape[0], plan.dim_out))
    for block in plan.blocks:
        a0 = plan.in_blocks[block.in_blk][0]
        positions = itertools.product(range(x.shape[0]), range(MUL), range(block.d_out))
        for e, u, m in positions:
            total = sum(
                x[e, a0 + u * block.d_in + j] * yt[e, block.yt_off + m * block.d_in + j]
                for j in range(block.d_in)
            )
            out[e, block.out_off + u * block.d_out + m] = w[e, block.path, u] * total
    return out


def test_plan_header_and_index_layout():
    plan = plan_two_blocks()
    assert plan.dim_in1 == 512 and plan.dim_out == 512 and plan.yt_len == 1 + 9
    assert (
        plan.n_paths == 2
        and len(plan.blocks) == 2
        and plan.in_blocks == ((0, 1), (128, 3))
    )
    assert plan.plan.dtype == np.uint32 and plan.plan.shape == (128,)
    assert list(plan.plan[0:10]) == [2, 2, 2, 512, 512, 10, MUL, plan.idx.size, 80, 16]
    assert plan.plan[10:14].tolist() == [0, 1, 128, 3]
    assert plan.plan[14:21].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert plan.plan[21:28].tolist() == [3, 128, 1, 128, 1, 1, 8]
    assert plan.idx.dtype == np.uint32 and plan.idx.size % 8 == 0

    # A is indexed by the interleaved position (u, m) and B by the planar position (m, u)
    assert plan.idx[128 + 3 * 5 + 2] == (2 * MUL + 5) * 4
    assert plan.idx[2048 + 128 + 2 * MUL + 5] == (3 * 5 + 2) * 4
    broadcast = 2 * (1 + 3 + 5 + 7) * MUL + (2 + 3) * MUL
    for e in range(REFERENCE.TILE):
        assert (
            plan.idx[broadcast + 2 * e]
            == plan.idx[broadcast + 2 * e + 1]
            == e * plan.yt_len * 4
        )


def test_forward_matches_scalar_definition():
    plan = plan_vector_fan()
    x, yt, w = random_inputs(plan, edges=3, seed=7)
    assert np.allclose(
        plan.forward(x, yt, w), scalar_forward(x, yt, w, plan), atol=1e-12, rtol=0
    )


def test_two_input_blocks_use_their_own_offsets():
    plan = plan_two_blocks()
    x, yt, w = random_inputs(plan, edges=2, seed=11)
    x[:, :MUL] = 0.0  # only the l = 1 input block is non-zero
    out = plan.forward(x, yt, w)
    assert np.all(out[:, :MUL] == 0.0)
    assert np.allclose(
        out[:, MUL:], scalar_forward(x, yt, w, plan)[:, MUL:], atol=1e-12, rtol=0
    )


def test_scalar_path_is_elementwise_product():
    plan = REFERENCE.build_plan(
        [(MUL, 0)], [(1, 0)], [(MUL, 0)], [(0, 0, 0, CG[(0, 0, 0)])]
    )
    x, yt, w = random_inputs(plan, edges=5, seed=3)
    assert np.allclose(plan.forward(x, yt, w), w[:, 0, :] * x * yt, atol=1e-12, rtol=0)


def test_vector_path_is_the_cross_product():
    plan = REFERENCE.build_plan(
        [(MUL, 1)], [(1, 1)], [(MUL, 1)], [(0, 0, 0, CG[(1, 1, 1)])]
    )
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, plan.dim_in1))
    y = rng.normal(size=(4, plan.dim_in2))
    w = rng.normal(size=(4, plan.n_paths, MUL))
    yt = REFERENCE.contract_edge_attributes(y, plan.contraction)
    out = plan.forward(x, yt, w).reshape(4, MUL, 3)
    wanted = np.cross(x.reshape(4, MUL, 3), y[:, None, :]) * w[:, 0, :, None] / S2
    assert np.allclose(out, wanted, atol=1e-12, rtol=0)


def test_edge_contraction_matches_clebsch_gordan_sum():
    plan = plan_vector_fan()
    rng = np.random.default_rng(13)
    edges = 3
    x = rng.normal(size=(edges, plan.dim_in1)).reshape(edges, MUL, 3)
    y = rng.normal(size=(edges, plan.dim_in2))
    w = rng.normal(size=(edges, plan.n_paths, MUL))
    yt = REFERENCE.contract_edge_attributes(y, plan.contraction)
    out = plan.forward(x.reshape(edges, -1), yt, w)
    direct = np.zeros((edges, plan.dim_out))
    for path, (l1, l2, l3) in enumerate([(1, 1, 0), (1, 1, 1), (1, 1, 2)]):
        cg = CG[(l1, l2, l3)]
        block = plan.blocks[path]
        start = block.out_off
        stop = start + MUL * (2 * l3 + 1)
        direct[:, start:stop] += (
            np.einsum("mjb,euj,eb->eum", cg, x, y) * w[:, path, :, None]
        ).reshape(edges, stop - start)
    assert np.allclose(out, direct, atol=1e-12, rtol=0)


def test_backward_matches_finite_differences():
    plan = plan_vector_fan()
    edges = 2
    x, yt, w = random_inputs(plan, edges=edges, seed=17)
    rng = np.random.default_rng(19)
    grad_out = rng.normal(size=(edges, plan.dim_out))
    grad_x, grad_w, grad_yt = plan.backward(grad_out, x, yt, w)
    step = 1e-6

    def loss(**bump):
        return float(
            np.sum(
                grad_out
                * plan.forward(
                    x + bump.get("x", 0.0),
                    yt + bump.get("yt", 0.0),
                    w + bump.get("w", 0.0),
                )
            )
        )

    def numeric(name, shape):
        grad = np.zeros(shape)
        flat = grad.reshape(-1)
        for index in range(flat.size):
            bump = np.zeros(shape)
            bump.reshape(-1)[index] = step
            flat[index] = (loss(**{name: bump}) - loss(**{name: -bump})) / (2 * step)
        return grad

    assert np.allclose(grad_x, numeric("x", x.shape), atol=1e-6, rtol=0)
    assert np.allclose(grad_yt, numeric("yt", yt.shape), atol=1e-6, rtol=0)
    assert np.allclose(grad_w, numeric("w", w.shape), atol=1e-6, rtol=0)


def test_backward_of_unused_paths_is_zero():
    plan = plan_two_blocks()
    x, yt, w = random_inputs(plan, edges=2, seed=23)
    grad_out = np.zeros((2, plan.dim_out))
    grad_out[:, MUL:] = 1.0  # only the vector output block receives gradient
    grad_x, grad_w, grad_yt = plan.backward(grad_out, x, yt, w)
    assert np.all(grad_x[:, :MUL] == 0.0)
    assert np.all(grad_w[:, 0, :] == 0.0)
    assert np.all(grad_yt[:, :1] == 0.0)


@pytest.mark.parametrize(
    "irreps_in1, irreps_in2, irreps_out, paths",
    [
        ([(64, 0)], [(1, 0)], [(64, 0)], [(0, 0, 0, CG[(0, 0, 0)])]),  # mul != 128
        (
            [(MUL, 0)],
            [(2, 0)],
            [(MUL, 0)],
            [(0, 0, 0, CG[(0, 0, 0)])],
        ),  # two edge channels
        (
            [(MUL, 0)],
            [(1, 0)],
            [(MUL, 0)],
            [(0, 0, 0, CG[(0, 0, 0)]), (0, 0, 0, CG[(0, 0, 0)])],
        ),
        (
            [(MUL, 0)],
            [(1, 0)],
            [(MUL, 0), (MUL, 1)],
            [(0, 0, 0, CG[(0, 0, 0)])],
        ),  # block without path
        (
            [(MUL, 0)],
            [(1, 0)],
            [(MUL, 1)],
            [(0, 0, 0, CG[(0, 0, 0)])],
        ),  # cg shape mismatch
        ([(MUL, 0)], [(1, 0)], [(MUL, 4)], [(0, 0, 0, CG[(0, 0, 0)])]),  # d_out = 9
        (
            [(MUL, 0)],
            [(1, 0)],
            [(MUL, 0)],
            [(1, 0, 0, CG[(0, 0, 0)])],
        ),  # unknown input block
        (
            [(MUL, 0), (MUL, 1), (MUL, 0)],
            [(1, 0)],
            [(MUL, 0), (MUL, 1), (MUL, 0)],
            [
                (0, 0, 0, CG[(0, 0, 0)]),
                (1, 0, 1, CG[(1, 0, 1)]),
                (2, 0, 2, CG[(0, 0, 0)]),
            ],
        ),  # three input blocks
    ],
)
def test_rejects_unsupported_specs(irreps_in1, irreps_in2, irreps_out, paths):
    with pytest.raises(ValueError):
        REFERENCE.build_plan(irreps_in1, irreps_in2, irreps_out, paths)

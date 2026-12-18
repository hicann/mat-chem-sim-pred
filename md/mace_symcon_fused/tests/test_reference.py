# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REFERENCE_PATH = Path(__file__).parents[1] / "reference" / "reference.py"
SPEC = importlib.util.spec_from_file_location(
    "mace_symcon_fused_reference", REFERENCE_PATH
)
REFERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(REFERENCE)

ELL = REFERENCE.ELL
C = REFERENCE.C
MT = REFERENCE.MT
TILE = REFERENCE.TILE
NUM_FEATURES = 4


def random_u(rng, d_out, legs, element_axis):
    shape = ((3,) if element_axis else ()) + (d_out,) + (ELL,) * legs + (NUM_FEATURES,)
    return rng.normal(size=shape)


def make_inputs(rng, d_out=3, element_axis=False, n_elem=3):
    u = [random_u(rng, d_out, legs, element_axis) for legs in (1, 2, 3)]
    w = [rng.normal(size=(n_elem, NUM_FEATURES, C)) for _ in range(3)]
    return u, w


def direct_forward(xt, eoff, u, w, element_axis):
    """The polynomial in its unsymmetrized form: every ordered leg tuple of each degree."""
    u1, u2, u3 = u
    out = np.zeros((xt.shape[1], u1.shape[-3], C))
    for e, (first, last) in enumerate(zip(eoff, eoff[1:])):
        legs = [v[e] if element_axis else v for v in (u1, u2, u3)]
        a1 = np.einsum("wxk,kc->cwx", legs[0], w[0][e])
        a2 = np.einsum("wxyk,kc->cwxy", legs[1], w[1][e])
        a3 = np.einsum("wxyik,kc->cwxyi", legs[2], w[2][e])
        x = xt[:, first:last, :]
        out[first:last] = (
            np.einsum("cwx,xnc->nwc", a1, x)
            + np.einsum("cwxy,xnc,ync->nwc", a2, x, x)
            + np.einsum("cwxyi,xnc,ync,inc->nwc", a3, x, x, x)
        )
    return out


def test_monomial_counts():
    assert len(REFERENCE.PAIRS) == REFERENCE.M2 == 136
    assert len(REFERENCE.TRIPLES) == REFERENCE.M3 == 816
    assert MT == 968


def test_single_component_u_matrices_drop_the_w_axis():
    rng = np.random.default_rng(8)
    # MACE stores the U matrices of a single-component contraction without the w axis and gives
    # every degree its own feature count k
    features = (2, 5, 7)
    u = [rng.normal(size=(ELL,) * legs + (k,)) for legs, k in zip((1, 2, 3), features)]
    w = [rng.normal(size=(3, k, C)) for k in features]
    plan = REFERENCE.build_plan(*u, *w)
    assert plan.a.shape == (3, 1, MT, TILE, C) and plan.d_out == 1
    # weights that do not match the feature count of their degree are rejected
    with pytest.raises(ValueError):
        REFERENCE.build_plan(*u, *[rng.normal(size=(3, 4, C)) for _ in features])


def test_plan_sums_the_permutations_of_every_monomial():
    rng = np.random.default_rng(1)
    u, w = make_inputs(rng, d_out=1)
    plan = REFERENCE.build_plan(*u, *w)
    a2 = np.einsum("wxyk,ekc->ecwxy", u[1], w[1])
    a3 = np.einsum("wxyik,ekc->ecwxyi", u[2], w[2])
    coeff = plan.a[:, 0, :, 0, :]  # (element, monomial, channel)
    for t, (x, y) in enumerate(REFERENCE.PAIRS, start=REFERENCE.M1):
        wanted = a2[:, :, :, x, y] + (a2[:, :, :, y, x] if x != y else 0.0)
        assert np.allclose(coeff[:, t], wanted[:, :, 0])
    for t, (x, y, i) in enumerate(REFERENCE.TRIPLES, start=REFERENCE.M1 + REFERENCE.M2):
        ordered = {(x, y, i), (x, i, y), (y, x, i), (y, i, x), (i, x, y), (i, y, x)}
        wanted = sum(a3[:, :, :, p, q, r] for p, q, r in ordered)
        assert np.allclose(coeff[:, t], wanted[:, :, 0])


def test_plan_repeats_every_coefficient_for_the_tile_rows():
    rng = np.random.default_rng(2)
    u, w = make_inputs(rng, d_out=3)
    plan = REFERENCE.build_plan(*u, *w)
    assert plan.a.shape == (3, 3, MT, TILE, C)
    for slot in range(1, TILE):
        assert np.array_equal(plan.a[:, :, :, slot, :], plan.a[:, :, :, 0, :])


@pytest.mark.parametrize("element_axis", [False, True])
def test_forward_matches_the_unsymmetrized_polynomial(element_axis):
    rng = np.random.default_rng(3)
    u, w = make_inputs(rng, element_axis=element_axis)
    plan = REFERENCE.build_plan(*u, *w)
    eoff = [0, 5, 9, 12]
    xt = rng.normal(size=(ELL, eoff[-1], C))
    out = REFERENCE.symcon_forward(xt, eoff, plan)
    # the two evaluations sum the monomials in different orders: allow float64 rounding
    assert np.allclose(
        out, direct_forward(xt, eoff, u, w, element_axis), rtol=1e-9, atol=1e-9
    )


def test_rows_use_the_coefficients_of_their_own_element():
    rng = np.random.default_rng(4)
    u, w = make_inputs(rng, d_out=1, n_elem=2)
    plan = REFERENCE.build_plan(*u, *w)
    eoff = [0, 4, 9]
    xt = rng.normal(size=(ELL, eoff[-1], C))
    reference = REFERENCE.symcon_forward(xt, eoff, plan)
    coefficients = plan.a.copy()
    coefficients[0] = 0.0
    without_first = REFERENCE.symcon_forward(
        xt, eoff, REFERENCE.Plan(coefficients, 1, 2)
    )
    assert np.all(without_first[:4] == 0.0)
    assert np.allclose(without_first[4:], reference[4:], atol=0, rtol=0)


def test_backward_matches_directional_derivatives():
    rng = np.random.default_rng(5)
    u, w = make_inputs(rng, d_out=3, n_elem=2)
    plan = REFERENCE.build_plan(*u, *w)
    eoff = [0, 1, 4]
    xt = rng.normal(size=(ELL, eoff[-1], C))
    grad_out = rng.normal(size=(eoff[-1], 3, C))
    grad = REFERENCE.symcon_backward(xt, grad_out, eoff, plan)
    step = 1e-6

    def loss(x):
        return float(np.sum(grad_out * REFERENCE.symcon_forward(x, eoff, plan)))

    for _ in range(5):
        direction = rng.normal(size=xt.shape)
        numeric = (loss(xt + step * direction) - loss(xt - step * direction)) / (
            2 * step
        )
        assert numeric == pytest.approx(
            float(np.sum(grad * direction)), rel=1e-5, abs=1e-6
        )


@pytest.mark.parametrize(
    "change",
    [
        {"d_out": 2},
        {"n_elem": 64},
        {"channels": 64},
        {"u1_legs": 2},
    ],
)
def test_rejects_unsupported_shapes(change):
    rng = np.random.default_rng(6)
    d_out = change.get("d_out", 1)
    n_elem = change.get("n_elem", 2)
    channels = change.get("channels", C)
    legs = (change.get("u1_legs", 1), 2, 3)
    u = [rng.normal(size=(d_out,) + (ELL,) * leg + (NUM_FEATURES,)) for leg in legs]
    w = [rng.normal(size=(n_elem, NUM_FEATURES, channels)) for _ in range(3)]
    with pytest.raises(ValueError):
        REFERENCE.build_plan(*u, *w)


@pytest.mark.parametrize("eoff", [[0, 3], [1, 4], [0, 5, 3], [0]])
def test_rejects_eoff_that_does_not_cover_the_rows(eoff):
    rng = np.random.default_rng(7)
    u, w = make_inputs(rng, d_out=1, n_elem=1)
    plan = REFERENCE.build_plan(*u, *w)
    xt = rng.normal(size=(ELL, 4, C))
    with pytest.raises(ValueError):
        REFERENCE.symcon_forward(xt, eoff, plan)

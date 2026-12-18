# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference for MaceSymconFused: coefficient tensor, forward and backward.

A MACE symmetric contraction (product basis, correlation 3) is a degree-3 polynomial in the node
features. For one contraction, with ``w`` the output component and ``c`` the channel,

    out[r, c, w] = sum_x A1[e, w, x, c] x[r, c, x]
                 + sum_{x<=y} A2s[e, w, (x, y), c] x[r, c, x] x[r, c, y]
                 + sum_{x<=y<=i} A3s[e, w, (x, y, i), c] x[r, c, x] x[r, c, y] x[r, c, i]

where ``e`` is the chemical element of row ``r``. The coefficients come from the contraction's U
matrices and weights; the U matrices are not symmetric in their legs, so the coefficients of a
monomial are the sum over the permutations of its legs. The rows are sorted by element and
``eoff`` gives the row range of every element. Everything is plain NumPy and runs on any CPU.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import List, Tuple

import numpy as np

C = 128
ELL = 16
TILE = 8
M1 = 16
M2 = 136
M3 = 816
MT = M1 + M2 + M3
MAX_ELEM = 63
ALLOWED_D_OUT = (1, 3)
PAIRS = [(a, b) for a in range(ELL) for b in range(a, ELL)]
TRIPLES = list(combinations_with_replacement(range(ELL), 3))


@dataclass(frozen=True)
class Plan:
    """Coefficient tensor of one contraction, in monomial order and repeated for a tile's rows.

    ``a`` has shape ``(n_elem, d_out, MT, TILE, C)``: the last two axes are the lanes of one
    kernel load, so the value of a monomial is stored once per row slot of a tile.
    """

    a: np.ndarray
    d_out: int
    n_elem: int


def _symmetrize(a2: np.ndarray, a3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sum the coefficients of each monomial over the permutations of its legs."""
    pairs = np.asarray(PAIRS)
    a2s = a2[..., pairs[:, 0], pairs[:, 1]].copy()
    off = pairs[:, 0] != pairs[:, 1]
    a2s[..., off] += a2[..., pairs[off, 1], pairs[off, 0]]
    a3s = np.zeros(a3.shape[:3] + (M3,), dtype=np.float64)
    for t, (x, y, i) in enumerate(TRIPLES):
        for perm in sorted(
            {(x, y, i), (x, i, y), (y, x, i), (y, i, x), (i, x, y), (i, y, x)}
        ):
            a3s[..., t] += a3[..., perm[0], perm[1], perm[2]]
    return a2s, a3s


def _check_u(
    name: str, u: np.ndarray, legs: int, d_out: int, n_elem: int
) -> np.ndarray:
    """The U matrices are ``(w, 16, ..., 16, k)`` with an optional leading element axis."""
    u = np.asarray(u, dtype=np.float64)
    expected = (d_out,) + (ELL,) * legs + (u.shape[-1],)
    if u.ndim == legs + 3:
        if u.shape[1:] != expected or u.shape[0] != n_elem:
            raise ValueError(
                f"{name} shape {u.shape} does not match ({n_elem},) + {expected}"
            )
    elif u.ndim == legs + 2:
        if u.shape != expected:
            raise ValueError(f"{name} shape {u.shape} does not match {expected}")
    else:
        raise ValueError(f"{name} has {u.ndim} dimensions")
    return u


def _check_weights(
    name: str, w: np.ndarray, n_elem: int, num_features: int
) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (n_elem, num_features, C):
        raise ValueError(
            f"{name} shape {w.shape} does not match ({n_elem}, {num_features}, {C})"
        )
    return w


def _normalize_u(name: str, value, legs: int) -> np.ndarray:
    """U matrices are ``(w, 16, ..., 16, k)`` with an optional leading element axis.

    A contraction with a single output component stores them without the ``w`` axis.
    """
    u = np.asarray(value, dtype=np.float64)
    if u.ndim == legs + 1:
        u = u[None]
    return u


def build_plan(u1, u2, u3, w1, w2, w3) -> Plan:
    """Coefficients of one contraction from its U matrices and weights.

    ``u1``, ``u2``, ``u3`` are the U matrices of degree 1, 2 and 3, each with a trailing feature
    axis ``k`` of its own (and an optional leading element axis); ``w1``, ``w2``, ``w3`` are the
    weights ``(n_elem, k, C)`` matching those feature axes. The result is computed in float64.
    """
    u1, u2, u3 = (
        _normalize_u(name, value, legs)
        for name, value, legs in (("u1", u1, 1), ("u2", u2, 2), ("u3", u3, 3))
    )
    w1 = np.asarray(w1, dtype=np.float64)
    if u1.ndim not in (3, 4):
        raise ValueError(f"u1 has {u1.ndim} dimensions")
    d_out = u1.shape[-3]
    n_elem = w1.shape[0] if w1.ndim == 3 else 0
    if d_out not in ALLOWED_D_OUT:
        raise ValueError(f"d_out={d_out} is not supported")
    if not 0 < n_elem <= MAX_ELEM:
        raise ValueError(f"n_elem={n_elem} is not supported")
    u1 = _check_u("u1", u1, 1, d_out, n_elem)
    u2 = _check_u("u2", u2, 2, d_out, n_elem)
    u3 = _check_u("u3", u3, 3, d_out, n_elem)
    w1 = _check_weights("w1", w1, n_elem, u1.shape[-1])
    w2 = _check_weights("w2", w2, n_elem, u2.shape[-1])
    w3 = _check_weights("w3", w3, n_elem, u3.shape[-1])
    # an element axis on the U matrices is contracted against the element of the weights
    prefix = "e" if u1.ndim == 4 else ""
    a1 = np.einsum(prefix + "wxk,ekc->ecwx", u1, w1, optimize=True)
    a2 = np.einsum(prefix + "wxyk,ekc->ecwxy", u2, w2, optimize=True)
    a3 = np.einsum(prefix + "wxyik,ekc->ecwxyi", u3, w3, optimize=True)
    a2s, a3s = _symmetrize(a2, a3)
    mono = np.concatenate([a1, a2s, a3s], axis=3).transpose(0, 2, 3, 1)
    expanded = np.repeat(mono[:, :, :, None, :], TILE, axis=3)
    return Plan(a=np.ascontiguousarray(expanded), d_out=d_out, n_elem=n_elem)


def _tile_ranges(eoff, num_rows: int) -> List[Tuple[int, int]]:
    """Row ranges of the elements, validated against the row count."""
    eoff = [int(v) for v in eoff]
    if len(eoff) < 2 or len(eoff) - 1 > MAX_ELEM:
        raise ValueError("eoff must hold the offsets of 1 to 63 elements")
    if (
        eoff[0] != 0
        or eoff[-1] != num_rows
        or any(b < a for a, b in zip(eoff, eoff[1:]))
    ):
        raise ValueError("eoff must be increasing from 0 to the row count")
    return list(zip(eoff, eoff[1:]))


def _monomials(x: np.ndarray) -> np.ndarray:
    """The 968 monomials of a tile: ``x`` is ``(ELL, rows, C)``, the result ``(MT, rows, C)``."""
    mono = np.empty((MT,) + x.shape[1:], dtype=np.float64)
    mono[:M1] = x
    t = M1
    for a, b in PAIRS:
        mono[t] = x[a] * x[b]
        t += 1
    for a, b, k in TRIPLES:
        mono[t] = x[a] * x[b] * x[k]
        t += 1
    return mono


def symcon_forward(xt: np.ndarray, eoff, plan: Plan) -> np.ndarray:
    """``out[r, w, c]`` for the rows sorted by element; ``xt`` is ``(ELL, rows, C)``."""
    xt = np.asarray(xt, dtype=np.float64)
    out = np.zeros((xt.shape[1], plan.d_out, C), dtype=np.float64)
    for e, (first, last) in enumerate(_tile_ranges(eoff, xt.shape[1])):
        for r0 in range(first, last, TILE):
            r1 = min(r0 + TILE, last)
            x = xt[:, r0:r1, :]
            mono = _monomials(x)
            rows = r1 - r0
            # the tile axis of the coefficients is the row slot: it pairs with n, it is not summed
            out[r0:r1] = np.einsum("wtnc,tnc->nwc", plan.a[e, :, :, :rows, :], mono)
    return out


def symcon_backward(
    xt: np.ndarray, grad_out: np.ndarray, eoff, plan: Plan
) -> np.ndarray:
    """Gradient with respect to ``xt``, shaped like ``xt``; ``grad_out`` is ``(rows, d_out, C)``."""
    xt = np.asarray(xt, dtype=np.float64)
    grad_out = np.asarray(grad_out, dtype=np.float64)
    grad = np.zeros_like(xt)
    for e, (first, last) in enumerate(_tile_ranges(eoff, xt.shape[1])):
        for r0 in range(first, last, TILE):
            r1 = min(r0 + TILE, last)
            x = xt[:, r0:r1, :]
            rows = r1 - r0
            coeff = np.einsum(
                "nwc,wtnc->tnc", grad_out[r0:r1], plan.a[e, :, :, :rows, :]
            )
            grad[:, r0:r1, :] += _scatter(x, coeff)
    return grad


def _scatter(x: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    """``d/dx`` of the monomials weighted by ``coeff``: ``(ELL, rows, C)`` from ``(MT, rows, C)``."""
    grad = np.zeros_like(x)
    grad += coeff[:M1]
    t = M1
    for a, b in PAIRS:
        grad[a] += coeff[t] * x[b]
        grad[b] += coeff[t] * x[a]
        t += 1
    for a, b, k in TRIPLES:
        grad[a] += coeff[t] * x[b] * x[k]
        grad[b] += coeff[t] * x[a] * x[k]
        grad[k] += coeff[t] * x[a] * x[b]
        t += 1
    return grad

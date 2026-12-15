# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference for MaceConvTpFused: plan tables, forward and backward.

The operator is an e3nn-style tensor product with connection ``uvu`` and external weights. For an
output block produced by path ``p``, every output element is the path weight ``W`` times the sum
over the input component ``j`` of the node feature ``X`` times ``Yt``, the edge attribute ``y``
contracted with the real Clebsch-Gordan coefficients of the path.

The coefficients are indexed ``[m, j, b]`` (output component, input component, edge component) and
follow the real spherical harmonics convention of e3nn: ``e3nn.o3.wigner_3j`` times the square root
of ``2*l3 + 1``, transposed from ``[m1, m2, m3]``. They are an input of :func:`build_plan`
(``integration/e3nn_adapter.py`` fetches them from e3nn); nothing here depends on e3nn. The kernels
take ``Yt`` rather than the edge attributes ``y``, so contracting ``y`` with the coefficient
matrix, and the same contraction on the gradient, stay in the caller. Everything is plain NumPy
and runs on any CPU.
"""

from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Tuple

import numpy as np

MUL = 128
TILE = 4
ALLOWED_D_IN = (1, 3)
ALLOWED_D_EDGE = (1, 3, 5, 7)
ALLOWED_D_OUT = (1, 3, 5, 7)
MAX_IN1 = 2
MAX_BLOCKS = 16
PLAN_WORDS = 128


@dataclass(frozen=True)
class Block:
    """One output irrep block and the single path that produces it."""

    d_out: int
    d_in: int
    out_off: int
    in_blk: int
    w_off: int
    yt_off: int
    path: int
    bcast_off: int


@dataclass(frozen=True)
class Plan:
    """Device tables of one tensor product: ``plan`` words, ``idx`` byte offsets, ``contraction``."""

    plan: np.ndarray
    idx: np.ndarray
    contraction: np.ndarray
    dim_in1: int
    dim_in2: int
    dim_out: int
    n_paths: int
    yt_len: int
    blocks: Tuple[Block, ...]
    in_blocks: Tuple[Tuple[int, int], ...]
    n_bcast: int
    k_pad: int

    def forward(self, x: np.ndarray, yt: np.ndarray, w: np.ndarray) -> np.ndarray:
        return conv_tp_forward(x, yt, w, self)

    def backward(
        self, grad_out: np.ndarray, x: np.ndarray, yt: np.ndarray, w: np.ndarray
    ):
        return conv_tp_backward(grad_out, x, yt, w, self)


def _irrep_slices(irreps) -> Tuple[Dict[int, Tuple[int, int, int]], int]:
    slices: Dict[int, Tuple[int, int, int]] = {}
    start = 0
    for index, (mul, l) in enumerate(irreps):
        dim = 2 * l + 1
        slices[index] = (start, mul, dim)
        start += mul * dim
    return slices, start


def _layout_tables() -> List[np.ndarray]:
    """Fixed byte-offset tables: A (planar to interleaved), B (its inverse), X (per component j)."""
    idx: List[np.ndarray] = []
    for d in (1, 3, 5, 7):
        i = np.arange(d * MUL, dtype=np.int64)
        idx.append(((i % d) * MUL + i // d) * 4)
    for d in (1, 3, 5, 7):
        p = np.arange(d * MUL, dtype=np.int64)
        idx.append(((p % MUL) * d + p // MUL) * 4)
    for d in (2, 3):
        for j in range(d):
            idx.append((np.arange(MUL, dtype=np.int64) * d + j) * 4)
    return idx


def _broadcast_table(block: Block, yt_len: int) -> np.ndarray:
    """Offsets of one block's coefficients: every (coefficient, edge) scalar twice.

    Two Brcb rounds turn each pair into 128 copies, one per lane of the edge.
    """
    n = block.d_out * block.d_in
    broadcast = np.array(
        [
            [(e * yt_len + block.yt_off + c) * 4] * 2
            for c in range(n)
            for e in range(TILE)
        ],
        dtype=np.int64,
    )
    return broadcast.reshape(-1)


def _grad_yt_rows(blocks, offsets, yt_len: int, k_pad: int, slot: int) -> np.ndarray:
    """Row table gathering the 64-channel partial sums ``2e + slot`` of edge ``e``."""
    rows: List[int] = []
    for e in range(TILE):
        for block, offset in zip(blocks, offsets):
            for c in range(block.d_out * block.d_in):
                rows.append((offset + c * 8 + 2 * e + slot) * 4)
        rows.extend([0] * (k_pad - yt_len))
    return np.array(rows, dtype=np.int64)


def build_index_table(blocks, yt_len: int) -> Tuple[np.ndarray, int, int]:
    """Byte-offset tables the kernels gather with; see mace_conv_tp_fused_tiling.h."""
    idx = _layout_tables()
    # each block owns 8*n entries for the broadcast table and 8*n partial sums for the grad_Yt rows
    entries = [8 * block.d_out * block.d_in for block in blocks]
    offsets = [0] + list(np.cumsum(entries)[:-1])
    for block, offset in zip(blocks, offsets):
        if block.bcast_off != offset:
            raise ValueError("block broadcast offsets are inconsistent")
        idx.append(_broadcast_table(block, yt_len))
    k_pad = (yt_len + 7) // 8 * 8
    for slot in (0, 1):
        idx.append(_grad_yt_rows(blocks, offsets, yt_len, k_pad, slot))
    return np.concatenate(idx).astype(np.uint32), int(sum(entries)), k_pad


class ParsedPath(NamedTuple):
    """One validated path: block indices, the input offset, the input dimension and its coefficients."""

    i_in1: int
    i_in2: int
    i_out: int
    x_off: int
    d_in: int
    cg: np.ndarray


def _check_path(p, path, counts, slices_in1, slices_in2, slices_out):
    """Validate one ``(i_in1, i_in2, i_out, cg)`` path; returns its parsed fields."""
    if len(path) != 4:
        raise ValueError(f"path {p} must be (i_in1, i_in2, i_out, cg)")
    i_in1, i_in2, i_out = (int(v) for v in path[:3])
    n_in1, n_in2, n_out = counts
    if not (0 <= i_in1 < n_in1 and 0 <= i_in2 < n_in2 and 0 <= i_out < n_out):
        raise ValueError(f"path {p} references an unknown block")
    a0, mul1, d_in = slices_in1[i_in1]
    _, mul2, d_edge = slices_in2[i_in2]
    _, mul_out, d_out = slices_out[i_out]
    if mul1 != MUL or mul2 != 1 or mul_out != MUL:
        raise ValueError(
            f"path {p}: only mul={MUL} inputs and outputs with one edge channel are supported"
        )
    # SO(3) irreps have odd dimensions 2l+1; the kernel tables cover d_in <= 3 and d_out <= 7
    if (
        d_in not in ALLOWED_D_IN
        or d_edge not in ALLOWED_D_EDGE
        or d_out not in ALLOWED_D_OUT
    ):
        raise ValueError(
            f"path {p}: d_in={d_in} d_edge={d_edge} d_out={d_out} not supported"
        )
    cg = np.asarray(path[3], dtype=np.float64)
    if cg.shape != (d_out, d_in, d_edge):
        raise ValueError(
            f"path {p}: cg shape {cg.shape} does not match ({d_out}, {d_in}, {d_edge})"
        )
    return ParsedPath(i_in1, i_in2, i_out, a0, d_in, cg)


def _check_paths(
    paths, irreps_in1, irreps_in2, irreps_out, slices_in1, slices_in2, slices_out
):
    """Validate the path list; returns ``(by_out, in_blocks, path_cg)``."""
    if not 0 < len(paths) <= MAX_BLOCKS:
        raise ValueError(f"path count must be in [1, {MAX_BLOCKS}]")
    counts = (len(irreps_in1), len(irreps_in2), len(irreps_out))
    by_out: Dict[int, int] = {}
    in_blocks: Dict[int, Tuple[int, int]] = {}
    path_cg: Dict[int, np.ndarray] = {}
    for p, path in enumerate(paths):
        parsed = _check_path(p, path, counts, slices_in1, slices_in2, slices_out)
        if parsed.i_out in by_out:
            raise ValueError(f"output block {parsed.i_out} has more than one path")
        by_out[parsed.i_out] = p
        in_blocks[parsed.i_in1] = (parsed.x_off, parsed.d_in)
        path_cg[p] = parsed.cg
    if len(by_out) != len(irreps_out):
        raise ValueError("every output block needs exactly one path")
    if len(in_blocks) > MAX_IN1:
        raise ValueError(f"at most {MAX_IN1} input blocks are supported")
    return by_out, in_blocks, path_cg


def _assemble_blocks(
    paths, by_out, in_blocks, path_cg, slices_in1, slices_in2, slices_out, dim_in2
):
    """Blocks in output order and the coefficient matrix; returns ``(blocks, contraction, yt_len)``."""
    in_slot = {i: j for j, i in enumerate(sorted(in_blocks))}
    blocks: List[Block] = []
    columns: List[np.ndarray] = []
    yt_off = 0
    bcast_off = 0
    for i_out, (c0, _, d_out) in slices_out.items():
        p = by_out[i_out]
        i_in1, i_in2, _ = (int(v) for v in paths[p][:3])
        b0, _, d_edge = slices_in2[i_in2]
        b1 = b0 + d_edge
        d_in = slices_in1[i_in1][2]
        column = np.zeros((dim_in2, d_out * d_in), dtype=np.float64)
        column[b0:b1, :] = path_cg[p].transpose(2, 0, 1).reshape(d_edge, d_out * d_in)
        columns.append(column)
        blocks.append(
            Block(
                d_out=d_out,
                d_in=d_in,
                out_off=c0,
                in_blk=in_slot[i_in1],
                w_off=p * MUL,
                yt_off=yt_off,
                path=p,
                bcast_off=bcast_off,
            )
        )
        yt_off += d_out * d_in
        bcast_off += 8 * d_out * d_in
    return blocks, np.concatenate(columns, axis=1), yt_off


def _plan_words(
    n_paths, blocks, in_blocks, dim_in1, dim_out, yt_len, idx, n_bcast, k_pad
):
    """The 128 uint32 words the kernels read once at start-up."""
    words = np.zeros(PLAN_WORDS, dtype=np.uint32)
    words[0:10] = [
        n_paths,
        len(blocks),
        len(in_blocks),
        dim_in1,
        dim_out,
        yt_len,
        MUL,
        idx.size,
        n_bcast,
        k_pad,
    ]
    for j, i_in1 in enumerate(sorted(in_blocks)):
        words[10 + 2 * j] = in_blocks[i_in1][0]
        words[11 + 2 * j] = in_blocks[i_in1][1]
    for k, block in enumerate(blocks):
        o = 14 + 7 * k
        stop = o + 7
        words[o:stop] = [
            block.d_out,
            block.out_off,
            block.in_blk,
            block.w_off,
            block.yt_off,
            block.path,
            block.bcast_off,
        ]
    return words


def build_plan(irreps_in1, irreps_in2, irreps_out, paths) -> Plan:
    """Build the plan, index table and coefficient matrix of one ``uvu`` tensor product.

    ``irreps_*`` are sequences of ``(mul, l)``; ``paths`` is a sequence of
    ``(i_in1, i_in2, i_out, cg)`` with one entry per output block, where ``cg`` has shape
    ``(2*l_out + 1, 2*l_in1 + 1, 2*l_in2 + 1)`` and holds the real Clebsch-Gordan coefficients.
    """
    irreps_in1, irreps_in2, irreps_out = (
        list(irreps_in1),
        list(irreps_in2),
        list(irreps_out),
    )
    paths = [tuple(path) for path in paths]
    slices_in1, dim_in1 = _irrep_slices(irreps_in1)
    slices_in2, dim_in2 = _irrep_slices(irreps_in2)
    slices_out, dim_out = _irrep_slices(irreps_out)
    by_out, in_blocks, path_cg = _check_paths(
        paths, irreps_in1, irreps_in2, irreps_out, slices_in1, slices_in2, slices_out
    )
    blocks, contraction, yt_len = _assemble_blocks(
        paths, by_out, in_blocks, path_cg, slices_in1, slices_in2, slices_out, dim_in2
    )
    idx, n_bcast, k_pad = build_index_table(blocks, yt_len)
    words = _plan_words(
        len(paths), blocks, in_blocks, dim_in1, dim_out, yt_len, idx, n_bcast, k_pad
    )
    return Plan(
        plan=words,
        idx=idx,
        contraction=contraction,
        dim_in1=dim_in1,
        dim_in2=dim_in2,
        dim_out=dim_out,
        n_paths=len(paths),
        yt_len=yt_len,
        blocks=tuple(blocks),
        in_blocks=tuple(in_blocks[i] for i in sorted(in_blocks)),
        n_bcast=n_bcast,
        k_pad=k_pad,
    )


def contract_edge_attributes(y: np.ndarray, contraction: np.ndarray) -> np.ndarray:
    """Contract the edge attributes with the coefficient matrix, giving ``Yt``."""
    return np.asarray(y, dtype=np.float64) @ np.asarray(contraction, dtype=np.float64)


def conv_tp_forward(
    x: np.ndarray, yt: np.ndarray, w: np.ndarray, plan: Plan
) -> np.ndarray:
    """Forward pass: per output block, the path weight times the sum over ``j`` of ``X`` times ``Yt``."""
    x = np.asarray(x, dtype=np.float64)
    yt = np.asarray(yt, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).reshape(x.shape[0], plan.n_paths, MUL)
    edges = x.shape[0]
    out = np.zeros((edges, plan.dim_out), dtype=np.float64)
    for block in plan.blocks:
        a0 = plan.in_blocks[block.in_blk][0]
        a1 = a0 + MUL * block.d_in
        y0 = block.yt_off
        y1 = y0 + block.d_out * block.d_in
        c0 = block.out_off
        c1 = c0 + MUL * block.d_out
        xb = x[:, a0:a1].reshape(edges, MUL, block.d_in)
        y3 = yt[:, y0:y1].reshape(edges, block.d_out, block.d_in)
        t = np.einsum("emj,euj->eum", y3, xb) * w[:, block.path, :, None]
        out[:, c0:c1] = t.reshape(edges, MUL * block.d_out)
    return out


def conv_tp_backward(
    grad_out: np.ndarray, x: np.ndarray, yt: np.ndarray, w: np.ndarray, plan: Plan
):
    """Gradients with respect to ``x``, ``w`` and ``yt`` of :func:`conv_tp_forward`."""
    grad_out = np.asarray(grad_out, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    yt = np.asarray(yt, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).reshape(x.shape[0], plan.n_paths, MUL)
    edges = x.shape[0]
    grad_x = np.zeros((edges, plan.dim_in1), dtype=np.float64)
    grad_w = np.zeros((edges, plan.n_paths, MUL), dtype=np.float64)
    grad_yt = np.zeros((edges, plan.yt_len), dtype=np.float64)
    for block in plan.blocks:
        a0 = plan.in_blocks[block.in_blk][0]
        a1 = a0 + MUL * block.d_in
        y0 = block.yt_off
        y1 = y0 + block.d_out * block.d_in
        c0 = block.out_off
        c1 = c0 + MUL * block.d_out
        xb = x[:, a0:a1].reshape(edges, MUL, block.d_in)
        y3 = yt[:, y0:y1].reshape(edges, block.d_out, block.d_in)
        g = grad_out[:, c0:c1].reshape(edges, MUL, block.d_out)
        t = np.einsum("emj,euj->eum", y3, xb)
        grad_w[:, block.path, :] = np.einsum("eum,eum->eu", g, t)
        wg = w[:, block.path, :, None] * g
        grad_x[:, a0:a1] += np.einsum("eum,emj->euj", wg, y3).reshape(
            edges, MUL * block.d_in
        )
        grad_yt[:, y0:y1] = np.einsum("eum,euj->emj", wg, xb).reshape(
            edges, block.d_out * block.d_in
        )
    return grad_x, grad_w, grad_yt

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure NumPy golden reference for Kairos patch metadata expansion."""

from __future__ import annotations

import numpy as np


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_metadata_shapes(
    parent_mapping: np.ndarray,
    position_mapping: np.ndarray,
    routing_levels: np.ndarray,
    to_divide: np.ndarray,
) -> tuple[int, int]:
    _require(
        parent_mapping.ndim == 2 and routing_levels.shape == parent_mapping.shape,
        "parent_mapping and routing_levels must have matching 2D shape (B, P_in)",
    )
    batch, in_p = parent_mapping.shape
    dims_ok = (1 <= batch <= 4096) and (1 <= in_p <= 256)
    _require(dims_ok, "batch must be in [1, 4096] and input_patches in [1, 256]")
    shapes_ok = position_mapping.shape == (batch, in_p, 2) and to_divide.shape == (batch, in_p)
    _require(shapes_ok, "position_mapping must be (B, P_in, 2) and to_divide (B, P_in)")
    return batch, in_p


def _prepare_metadata_inputs(
    parent_mapping: np.ndarray,
    position_mapping: np.ndarray,
    routing_levels: np.ndarray,
    to_divide: np.ndarray,
    output_patches: int | None,
):
    par_a, pos_a = np.asarray(parent_mapping), np.asarray(position_mapping)
    rout_a, div_a = np.asarray(routing_levels), np.asarray(to_divide)
    batch, in_p = _validate_metadata_shapes(par_a, pos_a, rout_a, div_a)
    for arr in (par_a, pos_a, rout_a):
        _require(np.issubdtype(arr.dtype, np.integer), "metadata tensors must be integer")
    div_ok = np.issubdtype(div_a.dtype, np.bool_) or np.issubdtype(div_a.dtype, np.integer)
    _require(div_ok, "to_divide must have boolean or integer dtype")
    min_needed = in_p + int(np.max(np.sum(div_a != 0, axis=1)))
    out_p = min_needed if output_patches is None else int(output_patches)
    _require(min_needed <= out_p <= min(2 * in_p, 512), "output_patches out of valid range")
    tensors = (
        np.ascontiguousarray(par_a, dtype=np.int64),
        np.ascontiguousarray(pos_a, dtype=np.int64),
        np.ascontiguousarray(rout_a, dtype=np.int64),
        np.ascontiguousarray(div_a != 0, dtype=np.uint8),
    )
    return tensors, (batch, in_p, out_p)


def _expand_batch_row(
    b: int, par_c, pos_c, rout_c, div_c, out_par, out_pos, out_rout
) -> None:
    dst = 0
    for p in range(par_c.shape[1]):
        par_v, rout_v = int(par_c[b, p]), int(rout_c[b, p])
        s_v, e_v = int(pos_c[b, p, 0]), int(pos_c[b, p, 1])
        if div_c[b, p] != 0:
            m_v = (s_v + e_v) // 2
            out_par[b, dst], out_rout[b, dst], out_pos[b, dst] = par_v, rout_v, (s_v, m_v)
            out_par[b, dst + 1], out_rout[b, dst + 1] = par_v, rout_v
            out_pos[b, dst + 1] = (m_v, e_v)
            dst += 2
        else:
            out_par[b, dst], out_rout[b, dst], out_pos[b, dst] = par_v, rout_v, (s_v, e_v)
            dst += 1


def kairos_patch_metadata_expand_fused_reference(
    parent_mapping: np.ndarray,
    position_mapping: np.ndarray,
    routing_levels: np.ndarray,
    to_divide: np.ndarray,
    output_patches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-by-row golden reference matching Kairos adaptive metadata expansion."""
    (par_c, pos_c, rout_c, div_c), (batch, _, out_p) = _prepare_metadata_inputs(
        parent_mapping, position_mapping, routing_levels, to_divide, output_patches
    )
    out_par = np.full((batch, out_p), -1, dtype=np.int64)
    out_pos = np.zeros((batch, out_p, 2), dtype=np.int64)
    out_rout = np.full((batch, out_p), -1, dtype=np.int64)
    for b in range(batch):
        _expand_batch_row(b, par_c, pos_c, rout_c, div_c, out_par, out_pos, out_rout)
    return out_par, out_pos, out_rout


def kairos_patch_metadata_expand_fused_strong(
    parent_mapping: np.ndarray,
    position_mapping: np.ndarray,
    routing_levels: np.ndarray,
    to_divide: np.ndarray,
    output_patches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy strong baseline using prefix-sum destination scatter."""
    (par_c, pos_c, rout_c, div_u8), (batch, in_p, out_p) = _prepare_metadata_inputs(
        parent_mapping, position_mapping, routing_levels, to_divide, output_patches
    )
    div = div_u8.astype(bool)
    reps = 1 + div.astype(np.int64)
    dst0 = np.cumsum(reps, axis=1) - reps
    b_idx = np.broadcast_to(np.arange(batch, dtype=np.int64)[:, None], (batch, in_p))
    out_par = np.full((batch, out_p), -1, dtype=np.int64)
    out_pos = np.zeros((batch, out_p, 2), dtype=np.int64)
    out_rout = np.full((batch, out_p), -1, dtype=np.int64)
    out_par[b_idx, dst0], out_pos[b_idx, dst0], out_rout[b_idx, dst0] = par_c, pos_c, rout_c
    if np.any(div):
        _scatter_split_metadata(par_c, pos_c, rout_c, div, b_idx, dst0, out_par, out_pos, out_rout)
    return out_par, out_pos, out_rout


def _scatter_split_metadata(
    par_c, pos_c, rout_c, div, b_idx, dst0, out_par, out_pos, out_rout
) -> None:
    starts, ends = pos_c[:, :, 0], pos_c[:, :, 1]
    mids = (starts >> 1) + (ends >> 1) + (starts & ends & 1)
    b_div, d0_div, d1_div = b_idx[div], dst0[div], dst0[div] + 1
    out_pos[b_div, d0_div, 1] = mids[div]
    out_par[b_div, d1_div] = par_c[div]
    out_pos[b_div, d1_div, 0] = mids[div]
    out_pos[b_div, d1_div, 1] = ends[div]
    out_rout[b_div, d1_div] = rout_c[div]

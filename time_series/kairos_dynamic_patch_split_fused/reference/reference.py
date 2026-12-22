# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure NumPy golden reference for Kairos multi-granularity dynamic patch splitting."""

from __future__ import annotations

import numpy as np


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_patch_shapes(
    x: np.ndarray,
    mask: np.ndarray,
    size: np.ndarray,
    weights: np.ndarray,
    indices: np.ndarray,
    to_divide: np.ndarray,
) -> tuple[int, int, int, int]:
    _require(x.ndim == 3 and mask.shape == x.shape, "x and mask must be (B, P_in, S)")
    batch, in_p, patch_s = x.shape
    dims_ok = (1 <= batch <= 4096) and (1 <= in_p <= 512)
    _require(dims_ok, "batch must be in [1, 4096] and input_patches in [1, 512]")
    align_ok = (8 <= patch_s <= 256) and (patch_s % 8 == 0)
    _require(align_ok, "patch_size must be in [8, 256] and divisible by 8")
    meta_ok = size.shape == (batch, in_p) and to_divide.shape == (batch, in_p)
    _require(meta_ok, "size and to_divide must have shape (B, P_in)")
    router_ok = weights.ndim == 3 and indices.shape == weights.shape
    _require(router_ok, "weights and indices must have matching 3D shape")
    exp_ok = weights.shape[:2] == (batch, in_p) and (1 <= weights.shape[2] <= 8)
    _require(exp_ok, "weights/indices must be (B, P_in, E) with E in [1, 8]")
    return batch, in_p, patch_s, weights.shape[2]


def _resolve_output_patches(
    size: np.ndarray,
    indices: np.ndarray,
    to_divide: np.ndarray,
    in_patches: int,
    patch_size: int,
    output_patches: int | None,
) -> int:
    int_ok = np.issubdtype(size.dtype, np.integer) and np.issubdtype(indices.dtype, np.integer)
    _require(int_ok, "size and indices must have integer dtypes")
    div_ok = np.issubdtype(to_divide.dtype, np.bool_) or np.issubdtype(to_divide.dtype, np.integer)
    _require(div_ok, "to_divide must have boolean or integer dtype")
    size_ok = bool(np.all(size >= 0)) and bool(np.all(size <= patch_size))
    _require(size_ok, "size entries must lie in [0, patch_size]")
    min_needed = in_patches + int(np.max(np.sum(to_divide != 0, axis=1)))
    out_p = min_needed if output_patches is None else int(output_patches)
    _require(min_needed <= out_p <= 2 * in_patches, "output_patches out of valid range")
    return out_p


def _prepare_split_inputs(
    x: np.ndarray,
    mask: np.ndarray,
    size: np.ndarray,
    weights: np.ndarray,
    indices: np.ndarray,
    to_divide: np.ndarray,
    output_patches: int | None,
):
    arrs = [np.asarray(t) for t in (x, mask, size, weights, indices, to_divide)]
    _, in_p, patch_s, _ = _validate_patch_shapes(*arrs)
    out_p = _resolve_output_patches(arrs[2], arrs[4], arrs[5], in_p, patch_s, output_patches)
    tensors = (
        np.ascontiguousarray(arrs[0], dtype=np.float32),
        np.ascontiguousarray(arrs[1], dtype=np.float32),
        np.ascontiguousarray(arrs[2], dtype=np.int64),
        np.ascontiguousarray(arrs[3], dtype=np.float32),
        np.ascontiguousarray(arrs[4], dtype=np.int64),
        np.ascontiguousarray(arrs[5] != 0, dtype=np.uint8),
    )
    return tensors, out_p


def _allocate_split_outputs(batch: int, out_p: int, patch_s: int, experts: int):
    return (
        np.zeros((batch, out_p, patch_s), dtype=np.float32),
        np.zeros((batch, out_p, patch_s), dtype=np.float32),
        np.zeros((batch, out_p), dtype=np.int64),
        np.zeros((batch, out_p, experts), dtype=np.float32),
        np.zeros((batch, out_p, experts), dtype=np.int64),
    )


def _write_batch_reference(b: int, inputs, outputs) -> None:
    x_c, m_c, s_c, w_c, i_c, d_c = inputs
    x_out, m_out, s_out, w_out, i_out = outputs
    dst = 0
    for p in range(x_c.shape[1]):
        cur_s = int(s_c[b, p])
        if d_c[b, p] != 0:
            s0 = cur_s // 2
            s1 = cur_s - s0
            x_out[b, dst, :s0], m_out[b, dst, :s0] = x_c[b, p, :s0], m_c[b, p, :s0]
            s_out[b, dst], w_out[b, dst], i_out[b, dst] = s0, w_c[b, p], i_c[b, p]
            x_out[b, dst + 1, :s1] = x_c[b, p, s0:cur_s]
            m_out[b, dst + 1, :s1] = m_c[b, p, s0:cur_s]
            s_out[b, dst + 1], w_out[b, dst + 1], i_out[b, dst + 1] = s1, w_c[b, p], i_c[b, p]
            dst += 2
        else:
            x_out[b, dst], m_out[b, dst] = x_c[b, p], m_c[b, p]
            s_out[b, dst], w_out[b, dst], i_out[b, dst] = cur_s, w_c[b, p], i_c[b, p]
            dst += 1


def kairos_dynamic_patch_split_fused_reference(
    x: np.ndarray,
    mask: np.ndarray,
    size: np.ndarray,
    weights: np.ndarray,
    indices: np.ndarray,
    to_divide: np.ndarray,
    output_patches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row-by-row golden reference matching Kairos adaptive patch division."""
    inputs, out_p = _prepare_split_inputs(
        x, mask, size, weights, indices, to_divide, output_patches
    )
    batch, _, patch_s = inputs[0].shape
    outputs = _allocate_split_outputs(batch, out_p, patch_s, inputs[3].shape[2])
    for b in range(batch):
        _write_batch_reference(b, inputs, outputs)
    return outputs


def kairos_dynamic_patch_split_fused_strong(
    x: np.ndarray,
    mask: np.ndarray,
    size: np.ndarray,
    weights: np.ndarray,
    indices: np.ndarray,
    to_divide: np.ndarray,
    output_patches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy strong baseline using prefix-sum destination scatter."""
    (x_c, m_c, s_c, w_c, i_c, d_u8), out_p = _prepare_split_inputs(
        x, mask, size, weights, indices, to_divide, output_patches
    )
    batch, in_p, patch_s = x_c.shape
    div = d_u8.astype(bool)
    reps = 1 + div.astype(np.int64)
    dst0 = np.cumsum(reps, axis=1) - reps
    b_idx = np.broadcast_to(np.arange(batch, dtype=np.int64)[:, None], (batch, in_p))
    outputs = _allocate_split_outputs(batch, out_p, patch_s, w_c.shape[2])
    undiv = ~div
    for out_arr, in_arr in zip(outputs, (x_c, m_c, s_c, w_c, i_c)):
        out_arr[b_idx[undiv], dst0[undiv]] = in_arr[undiv]
    if np.any(div):
        _scatter_divided_halves((x_c, m_c, s_c, w_c, i_c), div, b_idx, dst0, outputs)
    return outputs


def _scatter_divided_halves(inputs, div: np.ndarray, b_idx: np.ndarray, dst0: np.ndarray, outputs):
    x_c, m_c, s_c, w_c, i_c = inputs
    x_out, m_out, s_out, w_out, i_out = outputs
    patch_s = x_c.shape[2]
    b_div, d0 = b_idx[div], dst0[div]
    d1 = d0 + 1
    s_div = s_c[div]
    s0 = s_div // 2
    s1 = s_div - s0
    grid = np.arange(patch_s, dtype=np.int64)[None, :]
    x_div, m_div = x_c[div], m_c[div]

    x_out[b_div, d0] = np.where(grid < s0[:, None], x_div, np.float32(0.0))
    m_out[b_div, d0] = np.where(grid < s0[:, None], m_div, np.float32(0.0))
    s_out[b_div, d0], w_out[b_div, d0], i_out[b_div, d0] = s0, w_c[div], i_c[div]

    g_idx = np.minimum(grid + s0[:, None], patch_s - 1)
    keep1 = grid < s1[:, None]
    x_out[b_div, d1] = np.where(keep1, np.take_along_axis(x_div, g_idx, axis=1), np.float32(0.0))
    m_out[b_div, d1] = np.where(keep1, np.take_along_axis(m_div, g_idx, axis=1), np.float32(0.0))
    s_out[b_div, d1], w_out[b_div, d1], i_out[b_div, d1] = s1, w_c[div], i_c[div]

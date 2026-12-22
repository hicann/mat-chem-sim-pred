# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure NumPy golden reference for Moirai 2.0 partial rotary Q/K projection."""

from __future__ import annotations

import numpy as np


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_qk_shapes(query: np.ndarray, key: np.ndarray) -> tuple[int, int, int, int]:
    _require(
        query.ndim == 4 and key.shape == query.shape,
        "query and key must have matching 4D shape (B, H, L, D)",
    )
    batch, heads, seq_len, head_dim = query.shape
    _require(min(batch, heads, seq_len) > 0, "batch, heads, and sequence_length must be positive")
    aligned = 8 <= head_dim <= 256 and (head_dim % 8) == 0
    _require(aligned, "head_dim must be in [8, 256] and divisible by 8")
    return batch, heads, seq_len, head_dim


def _validate_trig_tables(cosine: np.ndarray, sine: np.ndarray, head_dim: int) -> tuple[int, int]:
    _require(
        cosine.ndim == 2 and sine.shape == cosine.shape,
        "cosine and sine must have matching 2D shape (T, R)",
    )
    table_len, rotary_dim = cosine.shape
    _require(1 <= table_len <= 65536, "table_length must be in [1, 65536]")
    rotary_ok = 8 <= rotary_dim <= head_dim and (rotary_dim % 8) == 0
    _require(rotary_ok, "rotary_dim must be in [8, head_dim] and divisible by 8")
    return table_len, rotary_dim


def _validate_sequence_id(
    sequence_id: np.ndarray, batch: int, seq_len: int, table_len: int
) -> None:
    _require(sequence_id.shape == (batch, seq_len), "sequence_id must have shape (B, L)")
    _require(
        np.issubdtype(sequence_id.dtype, np.integer),
        "sequence_id must have an integer dtype",
    )
    in_range = bool(np.all(sequence_id >= 0)) and bool(np.all(sequence_id < table_len))
    _require(in_range, "sequence_id entries must lie in [0, table_length)")


def _prepare_validated_inputs(
    query: np.ndarray,
    key: np.ndarray,
    cosine: np.ndarray,
    sine: np.ndarray,
    sequence_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    q_arr, k_arr = np.asarray(query), np.asarray(key)
    cos_arr, sin_arr = np.asarray(cosine), np.asarray(sine)
    seq_arr = np.asarray(sequence_id)
    batch, _, seq_len, head_dim = _validate_qk_shapes(q_arr, k_arr)
    table_len, rotary_dim = _validate_trig_tables(cos_arr, sin_arr, head_dim)
    _validate_sequence_id(seq_arr, batch, seq_len, table_len)
    tensors = (
        np.ascontiguousarray(q_arr, dtype=np.float32),
        np.ascontiguousarray(k_arr, dtype=np.float32),
        np.ascontiguousarray(cos_arr, dtype=np.float32),
        np.ascontiguousarray(sin_arr, dtype=np.float32),
        np.ascontiguousarray(seq_arr, dtype=np.int64),
    )
    return tensors, rotary_dim


def _rotate_row_pairs(
    row: np.ndarray, cos_row: np.ndarray, sin_row: np.ndarray, rotary_dim: int
) -> np.ndarray:
    out = row.copy()
    for idx in range(0, rotary_dim, 2):
        even, odd = np.float32(row[idx]), np.float32(row[idx + 1])
        c0, s0 = np.float32(cos_row[idx]), np.float32(sin_row[idx])
        c1, s1 = np.float32(cos_row[idx + 1]), np.float32(sin_row[idx + 1])
        out[idx] = np.float32(c0 * even - s0 * odd)
        out[idx + 1] = np.float32(c1 * odd + s1 * even)
    return out


def moirai2_partial_rotary_qk_fused_reference(
    query: np.ndarray,
    key: np.ndarray,
    cosine: np.ndarray,
    sine: np.ndarray,
    sequence_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalar-pair golden reference matching official Moirai 2.0-R-small RoPE."""
    (q_f32, k_f32, cos_f32, sin_f32, seq_i64), rotary_dim = _prepare_validated_inputs(
        query, key, cosine, sine, sequence_id
    )
    batch, heads, seq_len, _ = q_f32.shape
    q_out = np.empty_like(q_f32)
    k_out = np.empty_like(k_f32)
    for b in range(batch):
        for s in range(seq_len):
            pos = int(seq_i64[b, s])
            c_row, s_row = cos_f32[pos], sin_f32[pos]
            for h in range(heads):
                q_out[b, h, s] = _rotate_row_pairs(q_f32[b, h, s], c_row, s_row, rotary_dim)
                k_out[b, h, s] = _rotate_row_pairs(k_f32[b, h, s], c_row, s_row, rotary_dim)
    return q_out, k_out


def _project_vectorized(
    tensor: np.ndarray, cos_sel: np.ndarray, sin_sel: np.ndarray, rotary_dim: int
) -> np.ndarray:
    rotary = tensor[..., :rotary_dim]
    pairs = rotary.reshape(*rotary.shape[:-1], rotary_dim // 2, 2)
    rotated = np.stack((-pairs[..., 1], pairs[..., 0]), axis=-1).reshape(rotary.shape)
    projected = (cos_sel * rotary + sin_sel * rotated).astype(np.float32)
    if rotary_dim == tensor.shape[-1]:
        return projected
    return np.concatenate((projected, tensor[..., rotary_dim:]), axis=-1)


def moirai2_partial_rotary_qk_fused_strong(
    query: np.ndarray,
    key: np.ndarray,
    cosine: np.ndarray,
    sine: np.ndarray,
    sequence_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy strong baseline without Python token/head loops."""
    (q_f32, k_f32, cos_f32, sin_f32, seq_i64), rotary_dim = _prepare_validated_inputs(
        query, key, cosine, sine, sequence_id
    )
    cos_sel = cos_f32[seq_i64][:, None, :, :]
    sin_sel = sin_f32[seq_i64][:, None, :, :]
    return (
        _project_vectorized(q_f32, cos_sel, sin_sel, rotary_dim),
        _project_vectorized(k_f32, cos_sel, sin_sel, rotary_dim),
    )

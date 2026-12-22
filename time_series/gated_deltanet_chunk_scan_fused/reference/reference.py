# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Golden NumPy reference for Gated DeltaNet matrix-memory recurrence scan."""

from __future__ import annotations

import numpy as np


def _check_bound(name: str, val: int, low: int, high: int) -> None:
    if val < low or val > high:
        raise ValueError(f"{name}={val} out of supported bounds [{low}, {high}]")


def _all_finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.all(np.isfinite(arr))) for arr in arrays)


def _validate_qkv(
    q: np.ndarray, k: np.ndarray, v: np.ndarray
) -> tuple[int, int, int, int]:
    if q.ndim != 4 or (k.shape, v.shape) != (q.shape, q.shape):
        raise ValueError("q, k, v must all have matching 4D shape (B, H, L, D)")
    batch_size, num_heads, seq_len, head_dim = q.shape
    _check_bound("B", batch_size, 1, 256)
    _check_bound("H", num_heads, 1, 32)
    _check_bound("L", seq_len, 1, 4096)
    _check_bound("D", head_dim, 8, 64)
    if head_dim % 8 != 0 or not _all_finite(q, k, v):
        raise ValueError("D must be divisible by 8 and q, k, v must be finite")
    return batch_size, num_heads, seq_len, head_dim


def _validate_gates_and_state(
    alpha: np.ndarray,
    beta: np.ndarray,
    init_state: np.ndarray,
    dims: tuple[int, int, int, int],
) -> None:
    batch_size, num_heads, seq_len, head_dim = dims
    bhl = (batch_size, num_heads, seq_len)
    if (alpha.shape, beta.shape) != (bhl, bhl):
        raise ValueError("alpha and beta must have shape (B, H, L)")
    if init_state.shape != (batch_size, num_heads, head_dim, head_dim):
        raise ValueError("init_state must have shape (B, H, D, D)")
    if not _all_finite(alpha, beta, init_state):
        raise ValueError("alpha, beta, init_state must contain only finite values")
    if float(np.min(alpha)) <= 0.0 or float(np.max(alpha)) > 1.0:
        raise ValueError("alpha forget gate must lie in (0, 1]")
    if float(np.min(beta)) < 0.0 or float(np.max(beta)) > 2.0:
        raise ValueError("beta Delta writing rate must lie in [0, 2]")


def _scan_single_head(
    q_h: np.ndarray,
    k_h: np.ndarray,
    v_h: np.ndarray,
    alpha_h: np.ndarray,
    beta_h: np.ndarray,
    init_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    seq_len, head_dim = q_h.shape
    state = init_s.astype(np.float32, copy=True)
    out_h = np.empty((seq_len, head_dim), dtype=np.float32)
    for t in range(seq_len):
        k_t = k_h[t]
        pred_v = state @ k_t
        u_t = np.float32(beta_h[t]) * (v_h[t] - pred_v)
        state = np.float32(alpha_h[t]) * state + np.outer(u_t, k_t).astype(np.float32)
        out_h[t] = (state @ q_h[t]).astype(np.float32)
    return out_h, state


def _prepare_deltanet_inputs(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    alpha: np.ndarray, beta: np.ndarray, init_state: np.ndarray,
):
    tensors = tuple(np.asarray(t, dtype=np.float32) for t in (q, k, v, alpha, beta, init_state))
    dims = _validate_qkv(tensors[0], tensors[1], tensors[2])
    _validate_gates_and_state(tensors[3], tensors[4], tensors[5], dims)
    return tensors, dims


def gated_deltanet_chunk_scan_reference(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    alpha: np.ndarray, beta: np.ndarray, init_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Canonical step-by-step Gated DeltaNet matrix-memory recurrence reference."""
    (q_f, k_f, v_f, a_f, b_f, s_f), dims = _prepare_deltanet_inputs(q, k, v, alpha, beta, init_state)
    batch_size, num_heads, _, _ = dims

    out = np.empty_like(q_f, dtype=np.float32)
    final_state = np.empty_like(s_f, dtype=np.float32)
    for b in range(batch_size):
        for h in range(num_heads):
            out[b, h], final_state[b, h] = _scan_single_head(
                q_f[b, h], k_f[b, h], v_f[b, h], a_f[b, h], b_f[b, h], s_f[b, h]
            )
    return out, final_state


def gated_deltanet_chunk_scan_strong_numpy(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    alpha: np.ndarray, beta: np.ndarray, init_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batched (B, H) Householder-Delta recurrence in key-transposed layout."""
    (q_f, k_f, v_f, a_f, b_f, s_f), dims = _prepare_deltanet_inputs(q, k, v, alpha, beta, init_state)
    seq_len = dims[2]

    s_by_k = np.swapaxes(s_f, -1, -2).copy()
    out = np.empty_like(q_f, dtype=np.float32)
    for t in range(seq_len):
        k_t = k_f[:, :, t, :]
        q_t = q_f[:, :, t, :]
        pred_v = np.einsum("bhji,bhj->bhi", s_by_k, k_t, optimize=True)
        u_t = b_f[:, :, t, None] * (v_f[:, :, t, :] - pred_v)
        s_by_k = a_f[:, :, t, None, None] * s_by_k + k_t[:, :, :, None] * u_t[:, :, None, :]
        out[:, :, t, :] = np.einsum("bhji,bhj->bhi", s_by_k, q_t, optimize=True)
    return out, np.swapaxes(s_by_k, -1, -2).astype(np.float32, copy=True)

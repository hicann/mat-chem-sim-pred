# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for NeighborListPbcFixedK."""

from __future__ import annotations

import numpy as np


def _validate_nl_inputs(pos: np.ndarray, box: np.ndarray, r_cut: float, k: int) -> tuple[int, int]:
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError(f"pos must be [B,N,3] float32, got {pos.shape} {pos.dtype}")
    if box.ndim != 3 or box.shape[1:] != (3, 3) or box.dtype != np.float32:
        raise ValueError(f"box must be [B,3,3] float32, got {box.shape} {box.dtype}")
    if box.shape[0] != pos.shape[0]:
        raise ValueError("pos and box batch dims must match")
    if r_cut < 3.0 or r_cut > 8.0:
        raise ValueError(f"r_cut must be in [3.0, 8.0], got {r_cut}")
    if k < 1 or k > 128:
        raise ValueError(f"k must be in [1, 128], got {k}")
    return int(pos.shape[0]), int(pos.shape[1])


def _solve_batch(
    f: np.ndarray,
    box_l: np.ndarray,
    r_cut: float,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = f.shape[0]
    idx = np.full((n, k), -1, dtype=np.int32)
    dist = np.full((n, k), np.inf, dtype=np.float32)
    num = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        df = f[i] - f
        df -= np.round(df)
        d = np.linalg.norm(df @ box_l, axis=-1)
        mask = (d < r_cut) & (np.arange(n) != i)
        js = np.nonzero(mask)[0]
        if js.size == 0:
            continue
        ds = d[js]
        order = np.lexsort((js, ds))
        take = min(k, js.size)
        picked = order[:take]
        idx[i, :take] = js[picked].astype(np.int32)
        dist[i, :take] = ds[picked].astype(np.float32)
        num[i] = take
    return idx, dist, num


def neighbor_list_pbc_fixed_k_ref(
    pos: np.ndarray,
    box: np.ndarray,
    r_cut: float = 5.0,
    k: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build fixed-K PBC minimum-image neighbor lists ordered by (dist, j)."""
    batch, atoms = _validate_nl_inputs(pos, box, r_cut, k)
    pos64 = pos.astype(np.float64)
    box64 = box.astype(np.float64)
    inv = np.linalg.inv(box64)
    frac = pos64 @ inv
    idx = np.full((batch, atoms, k), -1, dtype=np.int32)
    dist = np.full((batch, atoms, k), np.inf, dtype=np.float32)
    num = np.zeros((batch, atoms), dtype=np.int32)
    for b in range(batch):
        idx[b], dist[b], num[b] = _solve_batch(frac[b], box64[b], float(r_cut), k)
    return idx, dist, num

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for RadialBasisBatch."""

from __future__ import annotations

import numpy as np


def _validate_rbf_inputs(
    d: np.ndarray,
    idx: np.ndarray,
    r_c: float,
    r_min: float,
    n_b: int,
    p: int,
) -> None:
    if d.ndim != 3 or d.dtype not in (np.float32, np.float16):
        raise ValueError(f"d must be 3D float32/float16, got {d.shape} {d.dtype}")
    if idx.shape != d.shape or idx.dtype != np.int32:
        raise ValueError(f"idx must match d shape with int32, got {idx.shape} {idx.dtype}")
    if n_b < 1 or n_b > 16:
        raise ValueError(f"n_b must be in [1, 16], got {n_b}")
    if p not in (4, 5):
        raise ValueError(f"p must be 4 or 5, got {p}")
    if r_c < 3.0 or r_c > 8.0 or r_min < 0.5:
        raise ValueError(f"invalid cutoff bounds r_c={r_c}, r_min={r_min}")
    if r_min > 2.0 or (r_c - r_min) < 1.0:
        raise ValueError(f"invalid r_min={r_min} for r_c={r_c}")


def radial_basis_batch_ref(
    d: np.ndarray,
    idx: np.ndarray,
    r_c: float = 5.0,
    r_min: float = 0.5,
    n_b: int = 8,
    p: int = 5,
) -> np.ndarray:
    """Compute Bessel radial basis functions multiplied by polynomial cutoff envelope."""
    _validate_rbf_inputs(d, idx, r_c, r_min, n_b, p)
    d64 = d.astype(np.float64)
    r = np.maximum(d64, float(r_min))
    span = float(r_c) - float(r_min)
    n = np.arange(1, n_b + 1, dtype=np.float64).reshape(1, 1, 1, n_b)
    delta = r[..., None] - float(r_min)
    arg = n * np.pi * delta / span
    den = np.where(delta > 0.0, delta, 1.0)
    c0 = np.sqrt(2.0 / span)
    phi = np.where(delta > 0.0, c0 * np.sin(arg) / den, c0 * n * np.pi / span)
    env = np.clip(1.0 - r / float(r_c), 0.0, None) ** p
    out = (phi * env[..., None]).astype(d.dtype)
    out[idx == -1] = 0.0
    out[d64 >= float(r_c)] = 0.0
    return out

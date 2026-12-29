# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for SphericalHarmonicsYlm."""

from __future__ import annotations

import numpy as np


def _factln(n: int) -> float:
    out = 0.0
    for k in range(1, n + 1):
        out += float(np.log(float(k)))
    return out


def _legendre_no_cs(l_deg: int, m_ord: int, z: np.ndarray) -> np.ndarray:
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    pmm = np.ones_like(z, dtype=np.float64)
    for i in range(1, m_ord + 1):
        pmm = pmm * float(2 * i - 1) * somx2
    if l_deg == m_ord:
        return pmm
    pm1m = z * float(2 * m_ord + 1) * pmm
    if l_deg == m_ord + 1:
        return pm1m
    pll = pm1m
    for ll in range(m_ord + 2, l_deg + 1):
        pll = (float(2 * ll - 1) * z * pm1m - float(ll + m_ord - 1) * pmm) / float(ll - m_ord)
        pmm, pm1m = pm1m, pll
    return pll


def spherical_harmonics_ylm_ref(direction: np.ndarray, lmax: int = 3) -> np.ndarray:
    """Compute real spherical harmonics Y_lm without Condon-Shortley phase."""
    if direction.ndim != 4 or direction.shape[-1] != 3 or direction.dtype != np.float32:
        raise ValueError(f"direction must be [B,N,K,3] float32, got {direction.shape} {direction.dtype}")
    if lmax < 0 or lmax > 4:
        raise ValueError(f"lmax must be in [0, 4], got {lmax}")
    d64 = direction.astype(np.float64)
    x, y, z0 = d64[..., 0], d64[..., 1], d64[..., 2]
    r = np.sqrt(x * x + y * y + z0 * z0)
    z = np.where(r > 0.0, z0 / np.where(r > 0.0, r, 1.0), 0.0)
    phi = np.where((x == 0.0) & (y == 0.0), 0.0, np.arctan2(y, x))
    out = [np.full_like(z, 0.5 / np.sqrt(np.pi))]
    for l_deg in range(1, lmax + 1):
        for m_val in range(-l_deg, l_deg + 1):
            am = abs(m_val)
            p_val = _legendre_no_cs(l_deg, am, z)
            norm = np.sqrt(
                (2 * l_deg + 1) / (4.0 * np.pi) * np.exp(_factln(l_deg - am) - _factln(l_deg + am))
            )
            if m_val == 0:
                out.append(norm * p_val)
            elif m_val > 0:
                out.append(np.sqrt(2.0) * norm * p_val * np.cos(am * phi))
            else:
                out.append(np.sqrt(2.0) * norm * p_val * np.sin(am * phi))
    return np.stack(out, axis=-1).astype(np.float32)

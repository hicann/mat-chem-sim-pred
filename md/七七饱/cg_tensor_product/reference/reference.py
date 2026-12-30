# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent NumPy reference implementation for CgTensorProduct."""

from __future__ import annotations

import numpy as np


def _validate_cg_inputs(
    a: np.ndarray,
    b: np.ndarray,
    w: np.ndarray,
    path: np.ndarray,
    l_1: int,
    l_2: int,
) -> tuple[tuple[int, ...], int, int]:
    if a.ndim < 2 or b.ndim != a.ndim or a.shape[:-1] != b.shape[:-1]:
        raise ValueError(f"a and b must match leading dims with ndim>=2, got {a.shape} and {b.shape}")
    if a.dtype != np.float32 or b.dtype != np.float32 or w.dtype != np.float32:
        raise ValueError("a, b, w must be float32")
    if l_1 < 0 or l_1 > 3:
        raise ValueError(f"invalid l_1={l_1}")
    if l_2 < 0 or l_2 > 3:
        raise ValueError(f"invalid l_2={l_2}")
    d1, d2 = 2 * l_1 + 1, 2 * l_2 + 1
    if a.shape[-1] < d1 or b.shape[-1] < d2:
        raise ValueError(f"a/b trailing dims too small for l_1={l_1}, l_2={l_2}")
    if path.dtype != np.int32:
        raise ValueError(f"path must be int32, got {path.dtype}")
    return a.shape[:-1], d1, d2


def cg_tensor_product_ref(
    a: np.ndarray,
    b: np.ndarray,
    w: np.ndarray,
    path: np.ndarray,
    l_1: int = 1,
    l_2: int = 1,
) -> np.ndarray:
    """Contract two angular momentum feature tensors along fused Clebsch-Gordan paths."""
    lead_shape, d1, d2 = _validate_cg_inputs(a, b, w, path, l_1, l_2)
    p_num = 0 if path.size == 0 else int(path.shape[0])
    if p_num > 128:
        raise ValueError(f"path count {p_num} exceeds 128")
    if p_num == 0:
        return np.empty((*lead_shape, 0), dtype=np.float32)

    a_flat = a.reshape(-1, a.shape[-1])
    b_flat = b.reshape(-1, b.shape[-1])
    groups = {}
    for row in path:
        groups.setdefault(int(row[0]), int(row[3]))
    width = sum(2 * lo + 1 for lo in sorted(groups))
    out = np.zeros((a_flat.shape[0], width), dtype=np.float32)
    for p_idx in range(p_num):
        lo, oa, ob, oo = [int(v) for v in path[p_idx]]
        m_out = 2 * lo + 1
        a_stop = oa + d1
        b_stop = ob + d2
        o_stop = oo + m_out
        wp = w[p_idx, :m_out]
        tmp = np.einsum("omk,nk->nom", wp, b_flat[:, ob:b_stop])
        out[:, oo:o_stop] += np.einsum("nom,nm->no", tmp, a_flat[:, oa:a_stop])
    return out.reshape(*lead_shape, width)

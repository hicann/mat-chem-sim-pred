# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""NumPy reference and edge-case tests for CgTensorProduct."""

import numpy as np
import pytest


def cg_tensor_product_ref(
    a: np.ndarray,
    b: np.ndarray,
    weights: np.ndarray,
    path: np.ndarray,
    l_1: int,
    l_2: int,
) -> np.ndarray:
    bn = a.shape[0]
    groups: dict[int, int] = {}
    for row in path:
        lo, _, _, oo = (int(v) for v in row)
        groups.setdefault(lo, oo)
    width = sum(2 * lo + 1 for lo in sorted(groups))
    out = np.zeros((bn, width), dtype=np.float32)
    for p_idx, row in enumerate(path):
        lo, oa, ob, oo = (int(v) for v in row)
        wo = 2 * lo + 1
        oa_end = oa + 2 * l_1 + 1
        ob_end = ob + 2 * l_2 + 1
        oo_end = oo + wo
        wp = weights[p_idx][:wo]
        ap = a[:, oa:oa_end]
        bp = b[:, ob:ob_end]
        tmp = np.einsum("omk,nk->nom", wp, bp)
        out[:, oo:oo_end] += np.einsum("nom,nm->no", tmp, ap)
    return out


def test_scalar_and_empty_path():
    a = np.array([[3.0]], dtype=np.float32)
    b = np.array([[4.0]], dtype=np.float32)
    w = np.array([[[[2.0]]]], dtype=np.float32)
    path = np.array([[0, 0, 0, 0]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, l_1=0, l_2=0)
    assert out.shape == (1, 1)
    assert np.allclose(out, [[24.0]], atol=1e-6)

    empty_out = cg_tensor_product_ref(
        np.ones((4, 3), dtype=np.float32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((0, 3, 3, 1), dtype=np.float32),
        np.zeros((0, 4), dtype=np.int32),
        l_1=1,
        l_2=0,
    )
    assert empty_out.shape == (4, 0)


def test_same_lout_accumulation_and_discontinuous_lout():
    a = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    b = np.array([[0.5]], dtype=np.float32)
    w_single = np.zeros((1, 3, 3, 1), dtype=np.float32)
    for m in range(3):
        w_single[0, m, m, 0] = float(m + 1)
    p_single = np.array([[1, 0, 0, 0]], dtype=np.int32)
    out1 = cg_tensor_product_ref(a, b, w_single, p_single, l_1=1, l_2=0)
    assert np.allclose(out1, [[0.5, 2.0, 4.5]], atol=1e-6)

    w_double = np.concatenate([w_single, w_single], axis=0)
    p_double = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.int32)
    out2 = cg_tensor_product_ref(a, b, w_double, p_double, l_1=1, l_2=0)
    assert out2.shape == (1, 3)
    assert np.allclose(out2, 2.0 * out1, atol=1e-6)

    # Discontinuous l_out values (0 and 2) yield width 6
    a_d = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    b_d = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    w_d = np.zeros((2, 5, 3, 3), dtype=np.float32)
    w_d[0, 0, 0, 0] = 2.0
    w_d[1, 2, 1, 2] = 1.0
    p_d = np.array([[0, 0, 0, 0], [2, 0, 0, 1]], dtype=np.int32)
    out_d = cg_tensor_product_ref(a_d, b_d, w_d, p_d, l_1=1, l_2=1)
    assert out_d.shape == (1, 6)
    assert np.allclose(out_d, [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], atol=1e-6)


@pytest.mark.parametrize(
    "rows,num_paths,l1,l2", [(177, 13, 1, 1), (32, 6, 2, 1), (16, 5, 3, 2)]
)
def test_random_multiroute_vs_fp64(rows: int, num_paths: int, l1: int, l2: int):
    rng = np.random.default_rng(rows + num_paths)
    w1, w2 = 2 * l1 + 1, 2 * l2 + 1
    los = [p % min(l1 + l2 + 1, 5) for p in range(num_paths)]
    offsets: dict[int, int] = {}
    col = 0
    for lo in sorted(set(los)):
        offsets[lo] = col
        col += 2 * lo + 1
    path = np.array([[lo, 0, 0, offsets[lo]] for lo in los], dtype=np.int32)
    lo_max = max(los)
    a = rng.uniform(-10.0, 10.0, size=(rows, w1)).astype(np.float32)
    b = rng.uniform(-10.0, 10.0, size=(rows, w2)).astype(np.float32)
    w = rng.uniform(-1.0, 1.0, size=(num_paths, 2 * lo_max + 1, w1, w2)).astype(
        np.float32
    )

    out32 = cg_tensor_product_ref(a, b, w, path, l_1=l1, l_2=l2)
    # Independent float64 check
    out64 = np.zeros((rows, col), dtype=np.float64)
    for p_idx, (lo, oa, ob, oo) in enumerate(path):
        wo = 2 * lo + 1
        oa_end = oa + w1
        ob_end = ob + w2
        oo_end = oo + wo
        wp = w[p_idx, :wo].astype(np.float64)
        ap = a[:, oa:oa_end].astype(np.float64)
        bp = b[:, ob:ob_end].astype(np.float64)
        outer = ap[:, :, None] * bp[:, None, :]
        out64[:, oo:oo_end] += np.tensordot(outer, wp, axes=([1, 2], [1, 2]))
    rel = np.linalg.norm(out32.astype(np.float64) - out64) / max(
        np.linalg.norm(out64), 1e-12
    )
    assert rel < 1e-5

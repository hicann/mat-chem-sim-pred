# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reference correctness tests for CgTensorProduct."""

import numpy as np
import pytest


def cg_tensor_product_ref(
    a: np.ndarray, b: np.ndarray, w: np.ndarray, path: np.ndarray, l_1: int, l_2: int
) -> np.ndarray:
    if a.ndim != 2 or b.ndim != 2 or w.ndim != 4:
        raise ValueError("invalid input tensor ranks")
    if path.ndim != 2 or path.shape[1] != 4:
        raise ValueError("invalid path tensor shape")
    if a.shape[0] != b.shape[0] or a.shape[1] != 2 * l_1 + 1 or b.shape[1] != 2 * l_2 + 1:
        raise ValueError("mismatched irrep widths")
    bn = a.shape[0]
    groups = {}
    for row in path:
        groups.setdefault(int(row[0]), int(row[3]))
    width = sum(2 * lo + 1 for lo in sorted(groups))
    out = np.zeros((bn, width), dtype=np.float32)
    for pi, (lo, oa, ob, oo) in enumerate(path):
        lo, oa, ob, oo = int(lo), int(oa), int(ob), int(oo)
        wp = w[pi, :2 * lo + 1].astype(np.float64)
        ap = a[:, oa:oa + 2 * l_1 + 1].astype(np.float64)
        bp = b[:, ob:ob + 2 * l_2 + 1].astype(np.float64)
        tmp = np.einsum("omk,nk->nom", wp, bp)
        out[:, oo:oo + 2 * lo + 1] += np.einsum("nom,nm->no", tmp, ap).astype(np.float32)
    return out


def test_scalar_and_empty_paths():
    a = np.array([[3.0]], dtype=np.float32)
    b = np.array([[4.0]], dtype=np.float32)
    w = np.array([[[[2.0]]]], dtype=np.float32)
    path = np.array([[0, 0, 0, 0]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, l_1=0, l_2=0)
    np.testing.assert_allclose(out, [[24.0]], rtol=1e-6, atol=1e-6)

    empty_w = np.zeros((0, 3, 3, 1), dtype=np.float32)
    empty_path = np.zeros((0, 4), dtype=np.int32)
    out_empty = cg_tensor_product_ref(np.ones((2, 3), dtype=np.float32), np.ones((2, 1), dtype=np.float32),
                                      empty_w, empty_path, l_1=1, l_2=0)
    assert out_empty.shape == (2, 0)


@pytest.mark.parametrize(
    ("bn", "l_1", "l_2", "max_lo", "paths", "width"),
    [
        (64, 1, 1, 2, [[0, 0, 0, 0], [1, 0, 0, 1], [2, 0, 0, 4], [2, 0, 0, 4]], 9),
        (17, 2, 1, 2, [[0, 0, 0, 0], [2, 0, 0, 1]], 6),
        (8, 0, 1, 1, [[1, 0, 0, 0]], 3),
    ],
)
def test_multi_path_contraction(bn, l_1, l_2, max_lo, paths, width):
    rng = np.random.default_rng(bn * 17 + l_1 * 7 + l_2)
    a = rng.standard_normal((bn, 2 * l_1 + 1)).astype(np.float32)
    b = rng.standard_normal((bn, 2 * l_2 + 1)).astype(np.float32)
    w = rng.standard_normal((len(paths), 2 * max_lo + 1, 2 * l_1 + 1, 2 * l_2 + 1)).astype(np.float32)
    path = np.asarray(paths, dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, l_1=l_1, l_2=l_2)
    assert out.shape == (bn, width)
    assert np.isfinite(out).all()


def test_invalid_shapes():
    with pytest.raises(ValueError):
        cg_tensor_product_ref(np.ones((2, 3), dtype=np.float32), np.ones((2, 5), dtype=np.float32),
                              np.ones((1, 3, 3, 3), dtype=np.float32), np.zeros((1, 4), dtype=np.int32), 1, 1)

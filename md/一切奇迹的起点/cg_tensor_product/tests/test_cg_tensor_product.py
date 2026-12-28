# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def cg_tensor_product_ref(a, b, w, path, l_1, l_2):
    bn = a.shape[0]
    w1 = 2 * l_1 + 1
    w2 = 2 * l_2 + 1
    groups = {}
    for row in path:
        lo = int(row[0])
        oo = int(row[3])
        groups.setdefault(lo, oo)
    width = sum(2 * lo + 1 for lo in sorted(groups))
    out = np.zeros((bn, width), dtype=np.float32)
    for p_idx, row in enumerate(path):
        lo = int(row[0])
        oa = int(row[1])
        ob = int(row[2])
        oo = int(row[3])
        wo = 2 * lo + 1
        wp = w[p_idx, :wo, :, :]
        ap = a[:, oa:oa + w1]
        bp = b[:, ob:ob + w2]
        tmp = np.einsum("omk,nk->nom", wp, bp)
        out[:, oo:oo + wo] += np.einsum("nom,nm->no", tmp, ap)
    return out


def cg_tensor_product_loop(a, b, w, path, l_1, l_2):
    bn = a.shape[0]
    w1 = 2 * l_1 + 1
    w2 = 2 * l_2 + 1
    unique_lo = sorted({int(row[0]) for row in path})
    width = sum(2 * lo + 1 for lo in unique_lo)
    out = np.zeros((bn, width), dtype=np.float64)
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    w64 = w.astype(np.float64)
    for p_idx, row in enumerate(path):
        lo = int(row[0])
        oa = int(row[1])
        ob = int(row[2])
        oo = int(row[3])
        wo = 2 * lo + 1
        outer_ab = a64[:, oa:oa + w1, None] * b64[:, None, ob:ob + w2]
        w_slice = w64[p_idx, :wo, :, :]
        out[:, oo:oo + wo] += np.sum(outer_ab[:, None, :, :] * w_slice[None, :, :, :], axis=(2, 3))
    return out.astype(np.float32)


def _build_cycle_path(cycle, num_paths):
    offsets = {}
    col = 0
    for lo in sorted(set(cycle)):
        offsets[lo] = col
        col += 2 * lo + 1
    rows = []
    for idx in range(num_paths):
        lo = cycle[idx % len(cycle)]
        rows.append([lo, 0, 0, offsets[lo]])
    return np.asarray(rows, dtype=np.int32)


def test_baseline_multipath():
    rng = np.random.default_rng(0)
    a = rng.uniform(-10.0, 10.0, size=(64, 3)).astype(np.float32)
    b = rng.uniform(-10.0, 10.0, size=(64, 3)).astype(np.float32)
    w = rng.uniform(-1.0, 1.0, size=(4, 5, 3, 3)).astype(np.float32)
    w /= np.float32(max(float(np.linalg.norm(w)), 1e-12))
    path = np.asarray([[0, 0, 0, 0], [1, 0, 0, 1], [2, 0, 0, 4], [2, 0, 0, 4]], dtype=np.int32)
    out_ref = cg_tensor_product_ref(a, b, w, path, 1, 1)
    out_chk = cg_tensor_product_loop(a, b, w, path, 1, 1)
    assert out_ref.shape == (64, 9)
    assert out_ref.dtype == np.float32
    np.testing.assert_allclose(out_ref, out_chk, rtol=1e-5, atol=1e-5)


def test_scalar_path():
    a = np.asarray([[3.0]], dtype=np.float32)
    b = np.asarray([[4.0]], dtype=np.float32)
    w = np.asarray([[[[2.0]]]], dtype=np.float32)
    path = np.asarray([[0, 0, 0, 0]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, 0, 0)
    assert out.shape == (1, 1)
    np.testing.assert_allclose(out, np.asarray([[24.0]], dtype=np.float32), rtol=1e-6, atol=1e-6)


def test_single_side_zero():
    a = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    b = np.asarray([[0.5]], dtype=np.float32)
    w = np.zeros((1, 3, 3, 1), dtype=np.float32)
    for m, val in enumerate([1.0, 2.0, 3.0]):
        w[0, m, m, 0] = np.float32(val)
    path = np.asarray([[1, 0, 0, 0]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, 1, 0)
    assert out.shape == (1, 3)
    np.testing.assert_allclose(out, np.asarray([[0.5, 2.0, 4.5]], dtype=np.float32), rtol=1e-6, atol=1e-6)


def test_empty_path():
    rng = np.random.default_rng(3)
    a = rng.uniform(-1.0, 1.0, size=(4, 3)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(4, 1)).astype(np.float32)
    w = np.zeros((0, 3, 3, 1), dtype=np.float32)
    path = np.zeros((0, 4), dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, 1, 0)
    assert out.shape == (4, 0)
    assert out.dtype == np.float32


def test_merge_same_l_out():
    a = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    b = np.asarray([[0.5]], dtype=np.float32)
    w = np.zeros((2, 3, 3, 1), dtype=np.float32)
    for p_idx in range(2):
        for m, val in enumerate([1.0, 2.0, 3.0]):
            w[p_idx, m, m, 0] = np.float32(val)
    path = np.asarray([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, 1, 0)
    np.testing.assert_allclose(out, np.asarray([[1.0, 4.0, 9.0]], dtype=np.float32), rtol=1e-6, atol=1e-6)


def test_zero_input():
    rng = np.random.default_rng(7)
    a = rng.uniform(-100.0, 100.0, size=(16, 3)).astype(np.float32)
    b = np.zeros((16, 3), dtype=np.float32)
    w = rng.uniform(-1.0, 1.0, size=(2, 5, 3, 3)).astype(np.float32)
    path = np.asarray([[0, 0, 0, 0], [2, 0, 0, 1]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, 1, 1)
    assert out.shape == (16, 6)
    np.testing.assert_array_equal(out, np.zeros((16, 6), dtype=np.float32))


def test_non_contiguous_l_out():
    a = np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32)
    b = np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32)
    w = np.zeros((2, 5, 3, 3), dtype=np.float32)
    w[0, 0, 0, 0] = 2.0
    w[1, 2, 1, 2] = 1.0
    path = np.asarray([[0, 0, 0, 0], [2, 0, 0, 1]], dtype=np.int32)
    out = cg_tensor_product_ref(a, b, w, path, 1, 1)
    expect = np.asarray([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(out, expect, rtol=1e-6, atol=1e-6)


def test_non_power_of_two_shapes():
    rng = np.random.default_rng(12)
    bn = 3 * 59
    a = rng.uniform(-50.0, 50.0, size=(bn, 3)).astype(np.float32)
    b = rng.uniform(-50.0, 50.0, size=(bn, 3)).astype(np.float32)
    w = rng.uniform(-1.0, 1.0, size=(13, 5, 3, 3)).astype(np.float32)
    w /= np.float32(max(float(np.linalg.norm(w)), 1e-12))
    path = _build_cycle_path([0, 1, 2], 13)
    out_ref = cg_tensor_product_ref(a, b, w, path, 1, 1)
    out_chk = cg_tensor_product_loop(a, b, w, path, 1, 1)
    assert out_ref.shape == (bn, 9)
    np.testing.assert_allclose(out_ref, out_chk, rtol=1e-4, atol=1e-4)


def test_varied_orders_and_batches():
    configs = [(8, 0, 1, 1), (32, 1, 1, 2), (17, 2, 2, 5)]
    for bn, l1, l2, p_cnt in configs:
        rng = np.random.default_rng(bn + l1 * 7 + l2 * 13 + p_cnt)
        w1 = 2 * l1 + 1
        w2 = 2 * l2 + 1
        lo_max = max(l1, l2)
        a = rng.uniform(-5.0, 5.0, size=(bn, w1)).astype(np.float32)
        b = rng.uniform(-5.0, 5.0, size=(bn, w2)).astype(np.float32)
        w = rng.uniform(-1.0, 1.0, size=(p_cnt, 2 * lo_max + 1, w1, w2)).astype(np.float32)
        cycle = list(range(lo_max + 1))
        path = _build_cycle_path(cycle, p_cnt)
        out_ref = cg_tensor_product_ref(a, b, w, path, l1, l2)
        out_chk = cg_tensor_product_loop(a, b, w, path, l1, l2)
        np.testing.assert_allclose(out_ref, out_chk, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    test_baseline_multipath()
    test_scalar_path()
    test_single_side_zero()
    test_empty_path()
    test_merge_same_l_out()
    test_zero_input()
    test_non_contiguous_l_out()
    test_non_power_of_two_shapes()
    test_varied_orders_and_batches()

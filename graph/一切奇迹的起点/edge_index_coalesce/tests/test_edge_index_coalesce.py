# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def edge_index_coalesce_ref(src, dst, attr, num_nodes):
    key = src.astype(np.int64) * int(num_nodes) + dst.astype(np.int64)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    uniq_mask = np.ones_like(sorted_key, dtype=bool)
    uniq_mask[1:] = sorted_key[1:] != sorted_key[:-1]
    uniq = sorted_key[uniq_mask]
    out_src = (uniq // int(num_nodes)).astype(np.int32)
    out_dst = (uniq % int(num_nodes)).astype(np.int32)
    inverse = np.searchsorted(uniq, key).astype(np.int32)
    if attr is None:
        return out_src, out_dst, None, inverse
    out_attr = np.zeros((uniq.shape[0],) + attr.shape[1:], dtype=np.float32)
    np.add.at(out_attr, inverse, attr)
    return out_src, out_dst, out_attr, inverse


def test_basic_hand_case():
    src = np.array([0, 0, 3], dtype=np.int32)
    dst = np.array([1, 1, 2], dtype=np.int32)
    attr = np.array([[1.0], [2.0], [5.0]], dtype=np.float32)
    out_src, out_dst, out_attr, inv = edge_index_coalesce_ref(src, dst, attr, 4)
    np.testing.assert_array_equal(out_src, [0, 3])
    np.testing.assert_array_equal(out_dst, [1, 2])
    np.testing.assert_allclose(out_attr, [[3.0], [5.0]], atol=1e-6)
    np.testing.assert_array_equal(inv, [0, 0, 1])


def test_empty_and_all_same_edges():
    src0 = np.zeros(0, dtype=np.int32)
    dst0 = np.zeros(0, dtype=np.int32)
    attr0 = np.zeros((0, 4), dtype=np.float32)
    os0, od0, oa0, inv0 = edge_index_coalesce_ref(src0, dst0, attr0, 4)
    assert os0.shape == (0,)
    assert od0.shape == (0,)
    assert oa0.shape == (0, 4)
    assert inv0.shape == (0,)

    rng = np.random.default_rng(6)
    src1 = np.full(1024, 7, dtype=np.int32)
    dst1 = np.full(1024, 9, dtype=np.int32)
    attr1 = rng.uniform(0.5, 1.0, (1024, 8)).astype(np.float32)
    os1, od1, oa1, inv1 = edge_index_coalesce_ref(src1, dst1, attr1, 1024)
    np.testing.assert_array_equal(os1, [7])
    np.testing.assert_array_equal(od1, [9])
    np.testing.assert_array_equal(inv1, np.zeros(1024, dtype=np.int32))
    np.testing.assert_allclose(oa1[0], attr1.sum(axis=0), rtol=1e-5)


def test_no_attr_and_self_loops():
    rng = np.random.default_rng(9)
    src = rng.integers(0, 256, 1024, dtype=np.int32)
    dst = rng.integers(0, 256, 1024, dtype=np.int32)
    dst[:64] = src[:64]
    out_src, out_dst, out_attr, inv = edge_index_coalesce_ref(src, dst, None, 256)
    assert out_attr is None
    np.testing.assert_array_equal(out_src[inv], src)
    np.testing.assert_array_equal(out_dst[inv], dst)
    keys = out_src.astype(np.int64) * 256 + out_dst.astype(np.int64)
    assert np.all(keys[1:] > keys[:-1])


def test_large_num_nodes_64bit_keys_and_dup_pairs():
    num_nodes = 1048576
    rng = np.random.default_rng(12)
    s_half = rng.integers(0, num_nodes, 256, dtype=np.int32)
    t_half = rng.integers(0, num_nodes, 256, dtype=np.int32)
    s_half[0] = num_nodes - 1
    t_half[0] = 0
    s_half[1] = num_nodes - 1
    t_half[1] = num_nodes - 1
    src = np.concatenate([s_half, s_half])
    dst = np.concatenate([t_half, t_half])
    perm = rng.permutation(512)
    src = src[perm]
    dst = dst[perm]
    attr = rng.uniform(0.5, 1.0, (512, 16)).astype(np.float32)
    out_src, out_dst, out_attr, inv = edge_index_coalesce_ref(src, dst, attr, num_nodes)
    np.testing.assert_array_equal(out_src[inv], src)
    np.testing.assert_array_equal(out_dst[inv], dst)
    np.testing.assert_allclose(out_attr.sum(axis=0), attr.sum(axis=0), rtol=1e-5)
    keys = out_src.astype(np.int64) * num_nodes + out_dst.astype(np.int64)
    assert np.all(keys[1:] > keys[:-1])


if __name__ == "__main__":
    test_basic_hand_case()
    test_empty_and_all_same_edges()
    test_no_attr_and_self_loops()
    test_large_num_nodes_64bit_keys_and_dup_pairs()

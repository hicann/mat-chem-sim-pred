# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from dataclasses import dataclass
import numpy as np


@dataclass
class GraphCase:
    node: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    we: np.ndarray
    be: np.ndarray
    wn: np.ndarray
    bn: np.ndarray


def mesh_edge_mp_ref(case: GraphCase, act=0, residual=True):
    src = case.edge_index[0]
    dst = case.edge_index[1]
    ein = np.concatenate([case.node[src], case.node[dst], case.edge_attr], axis=1)
    edge_lin = ein @ case.we + case.be
    edge_out = np.maximum(edge_lin, 0.0) if act == 0 else np.tanh(edge_lin)
    agg = np.zeros((case.node.shape[0], edge_out.shape[1]), dtype=np.float32)
    np.add.at(agg, dst, edge_out)
    hin = np.concatenate([case.node, agg], axis=1)
    inc_lin = hin @ case.wn + case.bn
    inc = np.maximum(inc_lin, 0.0) if act == 0 else np.tanh(inc_lin)
    node_out = case.node + inc if residual else inc
    return node_out.astype(np.float32), edge_out.astype(np.float32)


def apply_graph_mode(mode, rng, case: GraphCase):
    n_nodes, dn = case.node.shape
    n_edges, de = case.edge_attr.shape
    src = case.edge_index[0]
    dst = case.edge_index[1]
    if mode == "isolated3":
        dst = rng.integers(0, n_nodes - 3, n_edges).astype(np.int32)
        dst[: n_nodes - 3] = np.arange(n_nodes - 3, dtype=np.int32)
        case.edge_index = np.stack([src, dst])
        return case
    if mode == "self_loop":
        idx = rng.choice(n_edges, size=max(1, n_edges // 8), replace=False)
        dst[idx] = src[idx]
        case.edge_index = np.stack([src, dst])
        return case
    if mode == "high_indegree":
        dst = np.full(n_edges, n_nodes - 1, dtype=np.int32)
        perm = rng.permutation(n_edges)
        case.edge_index = np.stack([src[perm], dst[perm]])
        return case
    if mode == "signed":
        case.node[rng.random((n_nodes, dn)) < 0.3] = 0.0
        case.edge_attr[rng.random((n_edges, de)) < 0.3] = 0.0
        return case
    if mode == "big_weight":
        case.we = (rng.uniform(-1.0, 1.0, (2 * dn + de, de)) * 100.0).astype(np.float32)
        case.wn = (rng.uniform(-1.0, 1.0, (dn + de, dn)) * 100.0).astype(np.float32)
    return case


def make_random_graph(seed, n_nodes, n_edges, dn, de, mode="random"):
    rng = np.random.default_rng(seed)
    node = rng.uniform(-1.0, 1.0, (n_nodes, dn)).astype(np.float32)
    edge_attr = rng.uniform(-1.0, 1.0, (n_edges, de)).astype(np.float32)
    src = rng.integers(0, n_nodes, n_edges).astype(np.int32)
    dst = rng.integers(0, n_nodes, n_edges).astype(np.int32)
    se = 0.5 / np.sqrt(2 * dn + de)
    sn = 0.5 / np.sqrt(dn + de)
    we = rng.uniform(-se, se, (2 * dn + de, de)).astype(np.float32)
    be = np.zeros(de, dtype=np.float32)
    wn = rng.uniform(-sn, sn, (dn + de, dn)).astype(np.float32)
    bn = np.zeros(dn, dtype=np.float32)
    sample = GraphCase(node, np.stack([src, dst]), edge_attr, we, be, wn, bn)
    return apply_graph_mode(mode, rng, sample)


def test_single_edge_hand_check():
    sample = GraphCase(
        node=np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32),
        edge_index=np.array([[0], [1]], dtype=np.int32),
        edge_attr=np.array([[0.5]], dtype=np.float32),
        we=np.ones((5, 1), dtype=np.float32),
        be=np.zeros(1, dtype=np.float32),
        wn=np.ones((3, 2), dtype=np.float32),
        bn=np.zeros(2, dtype=np.float32),
    )
    node_out, edge_out = mesh_edge_mp_ref(sample, act=0, residual=True)
    np.testing.assert_allclose(edge_out, np.array([[3.5]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(node_out, np.array([[2.0, 1.0], [5.5, 7.5]], dtype=np.float32), atol=1e-6)


def test_isolated_nodes_zero_aggregation():
    sample = make_random_graph(4, 64, 128, 32, 32, mode="isolated3")
    node_out, edge_out = mesh_edge_mp_ref(sample, act=0, residual=True)
    assert node_out.shape == (64, 32)
    assert edge_out.shape == (128, 32)
    tail_in = np.concatenate([sample.node[61:], np.zeros((3, 32), dtype=np.float32)], axis=1)
    expected_tail = sample.node[61:] + np.maximum(tail_in @ sample.wn + sample.bn, 0.0)
    np.testing.assert_allclose(node_out[61:], expected_tail, atol=1e-5)


def test_tanh_and_no_residual_variants():
    sample = make_random_graph(9, 64, 256, 32, 32, mode="random")
    out_tanh, edge_tanh = mesh_edge_mp_ref(sample, act=1, residual=True)
    assert np.all(np.abs(edge_tanh) <= 1.0)
    assert np.all(np.isfinite(out_tanh))
    out_nores, _ = mesh_edge_mp_ref(sample, act=0, residual=False)
    assert np.all(out_nores >= 0.0)


def test_unaligned_and_high_indegree_regimes():
    specs = [
        (0, 8, 8, 16, 16, "random"),
        (2, 1024, 4096, 64, 64, "random"),
        (5, 32, 64, 16, 16, "self_loop"),
        (7, 2, 10000, 32, 32, "high_indegree"),
        (8, 64, 256, 36, 20, "random"),
        (12, 64, 256, 32, 32, "signed"),
        (14, 256, 1024, 64, 64, "big_weight"),
    ]
    for seed, n_nodes, n_edges, dn, de, mode in specs:
        sample = make_random_graph(seed, n_nodes, n_edges, dn, de, mode=mode)
        node_out, edge_out = mesh_edge_mp_ref(sample, act=0, residual=True)
        assert node_out.shape == (n_nodes, dn)
        assert edge_out.shape == (n_edges, de)
        assert np.all(np.isfinite(node_out))
        assert np.all(np.isfinite(edge_out))


if __name__ == "__main__":
    test_single_edge_hand_check()
    test_isolated_nodes_zero_aggregation()
    test_tanh_and_no_residual_variants()
    test_unaligned_and_high_indegree_regimes()

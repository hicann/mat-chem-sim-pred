# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for MeshEdgeMessagePassing NumPy reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REF_PATH = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
_SPEC = importlib.util.spec_from_file_location("memp_reference", _REF_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
mesh_edge_message_passing_reference = _MOD.mesh_edge_message_passing_reference


def test_single_edge_hand_checked() -> None:
    node = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    edge_index = np.array([[0], [1]], dtype=np.int32)
    edge_attr = np.array([[0.5]], dtype=np.float32)
    we = np.ones((5, 1), dtype=np.float32)
    be = np.zeros((1,), dtype=np.float32)
    wn = np.ones((3, 2), dtype=np.float32)
    bn = np.zeros((2,), dtype=np.float32)
    node_out, edge_out = mesh_edge_message_passing_reference(
        node, edge_index, edge_attr, we, be, wn, bn, act=0, residual=True
    )
    np.testing.assert_allclose(edge_out, [[3.5]], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(node_out, [[2.0, 1.0], [5.5, 7.5]], rtol=1e-6, atol=1e-6)


def test_isolated_node_and_duplicate_edges_and_self_loop() -> None:
    node = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    edge_index = np.array([[0, 0, 1], [1, 1, 1]], dtype=np.int32)
    edge_attr = np.array([[0.5], [1.5], [1.0]], dtype=np.float32)
    we = np.ones((5, 1), dtype=np.float32)
    be = np.zeros((1,), dtype=np.float32)
    wn = np.ones((3, 2), dtype=np.float32)
    bn = np.zeros((2,), dtype=np.float32)
    node_out, edge_out = mesh_edge_message_passing_reference(
        node, edge_index, edge_attr, we, be, wn, bn
    )
    np.testing.assert_allclose(edge_out, [[3.5], [4.5], [5.0]], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(node_out[2], [10.0, 11.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(node_out[1], [15.0, 17.0], rtol=1e-6, atol=1e-6)


def test_unaligned_dims_tanh_and_no_residual() -> None:
    rng = np.random.default_rng(7)
    n, e, dn, de = 16, 48, 36, 20
    node = rng.standard_normal((n, dn)).astype(np.float32) * 0.2
    idx = rng.integers(0, n, size=(2, e), dtype=np.int32)
    ea = rng.standard_normal((e, de)).astype(np.float32) * 0.2
    we = rng.standard_normal((2 * dn + de, de)).astype(np.float32) * 0.1
    be = rng.standard_normal((de,)).astype(np.float32) * 0.05
    wn = rng.standard_normal((dn + de, dn)).astype(np.float32) * 0.1
    bn = rng.standard_normal((dn,)).astype(np.float32) * 0.05
    node_out, edge_out = mesh_edge_message_passing_reference(
        node, idx, ea, we, be, wn, bn, act=1, residual=False
    )
    assert node_out.shape == (n, dn)
    assert edge_out.shape == (e, de)
    assert np.all(np.abs(edge_out) <= 1.0)
    assert np.all(np.abs(node_out) <= 1.0)


def test_rejects_out_of_range_indices_and_bad_act() -> None:
    node = np.zeros((4, 2), dtype=np.float32)
    idx_bad = np.array([[0], [4]], dtype=np.int32)
    ea = np.zeros((1, 2), dtype=np.float32)
    we = np.zeros((6, 2), dtype=np.float32)
    be = np.zeros((2,), dtype=np.float32)
    wn = np.zeros((4, 2), dtype=np.float32)
    bn = np.zeros((2,), dtype=np.float32)
    with pytest.raises(ValueError, match="out-of-range"):
        mesh_edge_message_passing_reference(node, idx_bad, ea, we, be, wn, bn)
    idx_ok = np.array([[0], [1]], dtype=np.int32)
    with pytest.raises(ValueError, match="unsupported act"):
        mesh_edge_message_passing_reference(node, idx_ok, ea, we, be, wn, bn, act=2)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference implementation for MeshEdgeMessagePassing."""

from __future__ import annotations

import numpy as np

MAX_NODES = 1048576
MAX_EDGES = 4194304
MAX_FEATURE_DIM = 256
MAX_COMBINED_ELEMENTS = 1 << 28


def _validate_bounds(num_nodes: int, num_edges: int, dim_n: int, dim_e: int, act: int) -> None:
    if num_nodes < 1 or num_nodes > MAX_NODES:
        raise ValueError(f"N out of range: {num_nodes}")
    if num_edges < 1 or num_edges > MAX_EDGES:
        raise ValueError(f"E out of range: {num_edges}")
    if dim_n < 1 or dim_n > MAX_FEATURE_DIM:
        raise ValueError(f"d_n out of range: {dim_n}")
    if dim_e < 1 or dim_e > MAX_FEATURE_DIM:
        raise ValueError(f"d_e out of range: {dim_e}")
    if act not in (0, 1):
        raise ValueError(f"unsupported act={act}; expected 0 (ReLU) or 1 (tanh)")
    if num_edges * (2 * dim_n + dim_e) + num_nodes * (dim_n + dim_e) > MAX_COMBINED_ELEMENTS:
        raise ValueError("combined feature workload exceeds 2^28")


def _validate_shapes(
    node: np.ndarray,
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    we: np.ndarray,
    be: np.ndarray,
    wn: np.ndarray,
    bn: np.ndarray,
) -> tuple[int, int, int, int]:
    if node.ndim != 2 or edge_index.ndim != 2 or edge_attr.ndim != 2:
        raise ValueError("node, edge_index, and edge_attr must be 2D tensors")
    if edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    num_nodes, dim_n = node.shape
    num_edges = edge_index.shape[1]
    dim_e = edge_attr.shape[1]
    if edge_attr.shape[0] != num_edges:
        raise ValueError("edge_attr row count must match edge_index E")
    if we.shape != (2 * dim_n + dim_e, dim_e) or be.shape != (dim_e,):
        raise ValueError("We/be shape mismatch")
    if wn.shape != (dim_n + dim_e, dim_n) or bn.shape != (dim_n,):
        raise ValueError("Wn/bn shape mismatch")
    return num_nodes, num_edges, dim_n, dim_e


def _check_indices(idx: np.ndarray, num_nodes: int) -> None:
    if np.any(idx < 0) or np.any(idx >= num_nodes):
        raise ValueError("edge_index contains out-of-range node indices")


def mesh_edge_message_passing_reference(
    node: np.ndarray,
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    we: np.ndarray,
    be: np.ndarray,
    wn: np.ndarray,
    bn: np.ndarray,
    act: int = 0,
    residual: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one fused MeshGraphNet edge-update + dst-scatter-add + node-update step."""
    node_f32 = np.asarray(node, dtype=np.float32)
    idx_i32 = np.asarray(edge_index, dtype=np.int32)
    ea_f32 = np.asarray(edge_attr, dtype=np.float32)
    we_f32 = np.asarray(we, dtype=np.float32)
    be_f32 = np.asarray(be, dtype=np.float32)
    wn_f32 = np.asarray(wn, dtype=np.float32)
    bn_f32 = np.asarray(bn, dtype=np.float32)
    num_nodes, num_edges, dim_n, dim_e = _validate_shapes(
        node_f32, idx_i32, ea_f32, we_f32, be_f32, wn_f32, bn_f32
    )
    _validate_bounds(num_nodes, num_edges, dim_n, dim_e, act)
    _check_indices(idx_i32, num_nodes)
    src = idx_i32[0]
    dst = idx_i32[1]
    ein = np.concatenate([node_f32[src], node_f32[dst], ea_f32], axis=1)
    edge_lin = ein @ we_f32 + be_f32
    edge_out = np.maximum(edge_lin, np.float32(0.0)) if act == 0 else np.tanh(edge_lin)
    edge_out = edge_out.astype(np.float32, copy=False)
    agg = np.zeros((num_nodes, dim_e), dtype=np.float32)
    np.add.at(agg, dst, edge_out)
    hin = np.concatenate([node_f32, agg], axis=1)
    node_lin = hin @ wn_f32 + bn_f32
    inc = np.maximum(node_lin, np.float32(0.0)) if act == 0 else np.tanh(node_lin)
    inc = inc.astype(np.float32, copy=False)
    node_out = (node_f32 + inc) if residual else inc
    return node_out.astype(np.float32, copy=False), edge_out

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU oracle for two-stage node attention on a hypergraph."""

__all__ = ["is_supported", "reference"]

import numpy as np


def _owners(offsets, indices, count, target_count):
    if offsets.dtype.kind not in "iu" or indices.dtype.kind not in "iu":
        raise ValueError("hypergraph CSR offsets and indices must be integers")
    if offsets.shape != (count + 1,) or indices.ndim != 1:
        raise ValueError("invalid hypergraph CSR dimensions")
    if offsets[0] != 0 or offsets[-1] != indices.size or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("invalid hypergraph CSR offsets")
    if np.any(indices < 0) or np.any(indices >= target_count):
        raise ValueError("hypergraph incidence index out of range")
    return np.repeat(np.arange(count), np.diff(offsets).astype(np.intp))


def _validate(inputs):
    edge_ptr, nodes, edge_scale, node_ptr, edges, positions, node_scale, features, scores = inputs
    if features.ndim != 3 or edge_scale.ndim != 1:
        raise ValueError("invalid hypergraph feature shapes")
    node_count, heads, _ = features.shape
    edge_count = edge_scale.size
    if node_scale.shape != (node_count,) or scores.shape != (nodes.size, heads):
        raise ValueError("invalid hypergraph scale or logit shape")

    edge_owner = _owners(edge_ptr, nodes, edge_count, node_count)
    node_owner = _owners(node_ptr, edges, node_count, edge_count)
    if positions.dtype.kind not in "iu" or positions.shape != edges.shape or positions.size != nodes.size:
        raise ValueError("invalid hypergraph incidence map dimensions or type")
    if np.any(positions < 0) or np.any(positions >= nodes.size) or np.unique(positions).size != nodes.size:
        raise ValueError("incidence positions must be a permutation")
    if not np.array_equal(edge_owner[positions], edges) or not np.array_equal(nodes[positions], node_owner):
        raise ValueError("incidence map does not match both CSR views")
    return node_owner


def is_supported(*inputs, requires_grad=False):
    """Check topology and the supported inference shape limits on CPU arrays."""
    if requires_grad or len(inputs) != 9:
        return False
    arrays = tuple(np.asarray(value) for value in inputs)
    try:
        _validate(arrays)
    except ValueError:
        return False
    _, heads, channels = arrays[7].shape
    return bool(
        0 < heads <= 4
        and 0 < channels <= 32
        and np.all(np.diff(arrays[0]) <= 512)
        and np.all(np.diff(arrays[3]) <= 512)
    )


def reference(*inputs, negative_slope=0.2):
    """Normalize per edge and reuse the same weights in both directions."""
    arrays = tuple(np.asarray(value) for value in inputs)
    node_owner = _validate(arrays)
    edge_ptr, nodes, edge_scale, _, edges, positions, node_scale, features, scores = arrays
    if not np.isfinite(negative_slope) or not 0 <= negative_slope <= 1:
        raise ValueError("negative_slope must be finite and in [0, 1]")

    state = features.astype(np.float32)
    logits = scores.astype(np.float32)
    attention = np.empty_like(logits)
    edge_features = np.zeros((edge_scale.size, *state.shape[1:]), np.float32)
    for edge, (start, end) in enumerate(zip(edge_ptr, edge_ptr[1:])):
        if start == end:
            continue
        scores_on_edge = logits[start:end]
        scores_on_edge = np.where(scores_on_edge >= 0, scores_on_edge, negative_slope * scores_on_edge)
        weights = np.exp(scores_on_edge - scores_on_edge.max(axis=0))
        weights /= weights.sum(axis=0)
        attention[start:end] = weights
        edge_features[edge] = edge_scale[edge] * (weights[..., None] * state[nodes[start:end]]).sum(axis=0)

    output = np.zeros_like(state)
    np.add.at(output, node_owner, attention[positions, :, None] * edge_features[edges])
    return (output * node_scale[:, None, None]).astype(features.dtype)

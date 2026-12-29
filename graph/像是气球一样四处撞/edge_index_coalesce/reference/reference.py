# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""NumPy reference implementation for EdgeIndexCoalesce."""

from __future__ import annotations

import numpy as np

MAX_EDGES = 8388608
MAX_ATTR_DIM = 256
MAX_NODES = 1048576
MAX_ATTR_ELEMENTS = 1 << 28


def _validate_inputs(src: np.ndarray, dst: np.ndarray, attr: np.ndarray | None, num_nodes: int) -> int:
    if src.ndim != 1 or dst.ndim != 1 or src.shape != dst.shape:
        raise ValueError("src and dst must be 1D tensors of identical length")
    num_edges = int(src.shape[0])
    if num_edges > MAX_EDGES:
        raise ValueError(f"K out of range: {num_edges}")
    if num_nodes < 1 or num_nodes > MAX_NODES:
        raise ValueError(f"num_nodes out of range: {num_nodes}")
    if attr is not None:
        if attr.ndim != 2 or attr.shape[0] != num_edges:
            raise ValueError("attr must have shape [K, d]")
        if attr.shape[1] > MAX_ATTR_DIM:
            raise ValueError(f"d out of range: {attr.shape[1]}")
        if num_edges * int(attr.shape[1]) > MAX_ATTR_ELEMENTS:
            raise ValueError("K*d exceeds 2^28")
    return num_edges


def edge_index_coalesce_reference(
    src: np.ndarray,
    dst: np.ndarray,
    attr: np.ndarray | None,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Coalesce duplicate directed edges in ascending (src, dst) lexicographic order."""
    src_i32 = np.asarray(src, dtype=np.int32)
    dst_i32 = np.asarray(dst, dtype=np.int32)
    attr_f32 = None if attr is None else np.asarray(attr, dtype=np.float32)
    num_edges = _validate_inputs(src_i32, dst_i32, attr_f32, num_nodes)
    if num_edges == 0:
        empty_i32 = np.empty((0,), dtype=np.int32)
        empty_attr = None if attr_f32 is None else np.empty((0, attr_f32.shape[1]), dtype=np.float32)
        return empty_i32, empty_i32.copy(), empty_attr, empty_i32.copy()

    keys = src_i32.astype(np.int64) * np.int64(num_nodes) + dst_i32.astype(np.int64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    uniq_mask = np.ones_like(sorted_keys, dtype=bool)
    uniq_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
    uniq = sorted_keys[uniq_mask]
    out_src = (uniq // np.int64(num_nodes)).astype(np.int32)
    out_dst = (uniq % np.int64(num_nodes)).astype(np.int32)
    inverse = np.searchsorted(uniq, keys).astype(np.int32)
    if attr_f32 is None:
        return out_src, out_dst, None, inverse
    out_attr = np.zeros((uniq.shape[0], attr_f32.shape[1]), dtype=np.float32)
    np.add.at(out_attr, inverse, attr_f32)
    return out_src, out_dst, out_attr, inverse

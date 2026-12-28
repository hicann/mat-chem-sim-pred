# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent, tensor-library-free bit-exact reorder golden."""


class CapacityError(ValueError):
    def __init__(self, required, capacity):
        super().__init__(f"required {required} edges, capacity {capacity}")
        self.required, self.capacity = required, capacity


def ensure_capacity(required, capacity):
    if capacity < 0:
        raise ValueError("negative capacity")
    if required > capacity:
        raise CapacityError(required, capacity)


def _validate_inputs(edge_index, cell_offsets, neighbors, edge_dist, edge_vector):
    if len(edge_index) != 2 or len(edge_index[0]) != len(edge_index[1]):
        raise ValueError("edge_index must be [2,E]")
    e_count = len(edge_dist)
    if not (
        len(cell_offsets) == len(edge_vector) == e_count
        and len(edge_index[0]) == e_count
    ):
        raise ValueError("per-edge shape mismatch")
    if any(len(row) != 3 for row in cell_offsets + edge_vector):
        raise ValueError("cell/vector rows must have three columns")
    if any(
        not isinstance(x, int) or isinstance(x, bool) for row in edge_index for x in row
    ):
        raise TypeError("edge_index must contain int64 values")
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in neighbors):
        raise ValueError("neighbors must be nonnegative integers")
    if sum(neighbors) != e_count:
        raise ValueError("neighbors must sum to E")


def reorder_golden(edge_index, cell_offsets, neighbors, edge_dist, edge_vector):
    _validate_inputs(edge_index, cell_offsets, neighbors, edge_dist, edge_vector)
    src, dst = edge_index
    keep = [
        s < d
        or (
            s == d
            and (
                c[0] < 0 or (c[0] == 0 and c[1] < 0) or (c[0] == c[1] == 0 and c[2] < 0)
            )
        )
        for s, d, c in zip(src, dst, cell_offsets)
    ]
    kept_per_image, image = [], []
    cursor = 0
    for count in neighbors:
        image.extend([len(kept_per_image)] * count)
        end = cursor + count
        kept_per_image.append(sum(keep[cursor:end]))
        cursor += count
    order = []
    base = 0
    cursor = 0
    for count in neighbors:
        representatives = [e for e in range(cursor, cursor + count) if keep[e]]
        order.extend((e, 1.0, base + i) for i, e in enumerate(representatives))
        order.extend(
            (e, -1.0, base + len(representatives) + i)
            for i, e in enumerate(representatives)
        )
        base += 2 * len(representatives)
        cursor += count
    order.sort(key=lambda item: item[2])
    out_edge = [[], []]
    out_cell, out_dist, out_vector = [], [], []
    for e, sign, _ in order:
        if sign > 0:
            out_edge[0].append(src[e])
            out_edge[1].append(dst[e])
        else:
            out_edge[0].append(dst[e])
            out_edge[1].append(src[e])
        out_cell.append([sign * x for x in cell_offsets[e]])
        out_vector.append([sign * x for x in edge_vector[e]])
        out_dist.append(edge_dist[e])
    return out_edge, out_cell, [2 * x for x in kept_per_image], out_dist, out_vector

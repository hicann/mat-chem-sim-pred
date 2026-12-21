# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Helpers for the independent PBC radius-neighbor golden implementation."""

import itertools


def pbc_shift_grid(ns):
    import numpy as np

    ranges = tuple(range(-int(n), int(n) + 1) for n in ns)
    shifts = list(itertools.product(*ranges))
    return np.asarray(shifts, dtype=np.int64).reshape(-1, 3)


def prepare_pbc_batch(positions, ptr, cells):
    import numpy as np

    if positions.dim() != 2 or positions.shape[-1] != 3:
        raise ValueError(f"positions must be (N,3), got {tuple(positions.shape)}")
    pos64 = positions.detach().cpu().double().numpy()
    n = pos64.shape[0]
    if ptr is None or ptr.numel() == 0:
        bounds = [0, n]
    else:
        bounds = [int(x) for x in ptr.detach().cpu().tolist()]
    graph_count = len(bounds) - 1
    if graph_count < 1:
        raise ValueError("ptr must have >= 2 elements")

    cells_np = np.asarray(cells, dtype=np.float64)
    if cells_np.ndim == 2:
        cells_np = cells_np[None, :, :]
    if cells_np.shape[0] == 1 and graph_count > 1:
        cells_np = np.repeat(cells_np, graph_count, axis=0)
    if cells_np.shape[0] != graph_count:
        raise ValueError(f"cells batch {cells_np.shape[0]} != ptr graphs {graph_count}")
    return pos64, bounds, cells_np


def pbc_edge_order(edges):
    import numpy as np

    if not edges.size:
        return np.zeros(0, dtype=int)
    return np.lexsort((edges[1], edges[4], edges[3], edges[2], edges[0]))


def pbc_graph_edges(pos64, lo, hi, cell, shifts, cut2):
    import numpy as np

    edges = []
    for shift in shifts:
        displacement = np.asarray(shift, dtype=np.float64) @ cell
        pair_displacements = (
            pos64[None, lo:hi, :] + displacement[None, None, :] - pos64[lo:hi, None, :]
        )
        d2 = np.einsum("ijk,ijk->ij", pair_displacements, pair_displacements)
        valid = d2 < cut2
        if np.all(shift == 0):
            np.fill_diagonal(valid, False)
        ii, jj = np.nonzero(valid)
        for a, c in zip(ii, jj):
            edges.append((int(a), int(c), int(shift[0]), int(shift[1]), int(shift[2])))

    if not edges:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((3, 0), dtype=np.int64),
        )
    edges = np.asarray(edges, dtype=np.int64)
    edges = edges[pbc_edge_order(edges.T)]
    return np.stack((edges[:, 0] + lo, edges[:, 1] + lo)), edges[:, 2:5].T


def matscipy_pbc_reference(pos, cells, bounds, pbc, cutoff):
    import numpy as np
    from matscipy.neighbours import neighbour_list

    rows = []
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        i, j, shifts = neighbour_list(
            quantities="ijS",
            pbc=tuple(bool(x) for x in pbc),
            cell=cells[b],
            positions=pos[lo:hi],
            cutoff=cutoff,
        )
        rows.append(
            np.concatenate(
                (
                    np.stack((i.astype(np.int64) + lo, j.astype(np.int64) + lo)),
                    shifts.astype(np.int64).T
                    if shifts.size
                    else np.zeros((3, 0), dtype=np.int64),
                )
            )
        )
    if not rows:
        return np.zeros((5, 0), dtype=np.int64)
    return np.concatenate(rows, axis=1)

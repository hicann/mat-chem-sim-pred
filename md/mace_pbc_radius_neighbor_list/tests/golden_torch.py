# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
golden_torch.py — radius neighbor list 的纯 torch golden 实现（精度对照基准）

周期与排序语义由小体系性质测试锁定，当前规范见 ../docs/PBC_SEMANTICS.md。非周期路径等价于
matscipy neighbour_list('ijS', pbc=(False,False,False), cell=巨型 identity) 经
mace get_neighborhood (cell=None, true_self_interaction=False) 过滤后的行为：

  1. 有序对 (i, j)：i != j、同一图内、dist(i, j) < cutoff（严格小于）
  2. 输出边序：图内 sender i 升序、同 i 内 receiver j 升序；batched 时图间按图序
  3. edge_index 为全局索引（local_i + ptr[b]）；单图 ptr=None 时即 local 索引
  4. 自环不出现（i == j 恒被排除）
  5. E_max 单图 = N * (N - 1)

实现要点：torch.nonzero 的 row-major 遍历序恰好给出 (i asc, j asc)，无需排序。
只依赖标准 torch 算子（可在 CPU / CUDA / NPU 上跑），供 test_torch.py 与
REVIEW 的 op-vs-golden fuzz 使用。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from pbc_golden_helpers import (
    matscipy_pbc_reference,
    pbc_edge_order,
    pbc_graph_edges,
    pbc_shift_grid,
    prepare_pbc_batch,
)


def golden_radius_neighbor_list(
    positions: torch.Tensor,
    ptr: Optional[torch.Tensor] = None,
    cutoff: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 torch golden 实现。

    Args:
        positions: (N_total, 3) fp32/fp64（任意设备）
        ptr:       (B+1,) int；None 或 numel==0 视为单图 B=1
        cutoff:    搜索半径

    Returns:
        edge_index: (2, E_total) int64，全局索引，图内 (i asc, j asc)
        num_edges_per_graph: (B,) int64
        num_edges_total: () int64 标量
    """
    if positions.dim() != 2 or positions.shape[-1] != 3:
        raise ValueError(f"positions must be (N,3), got {tuple(positions.shape)}")
    n = positions.shape[0]
    device = positions.device

    if ptr is None or ptr.numel() == 0:
        bounds = torch.tensor([0, n], dtype=torch.long, device=device)
    else:
        bounds = ptr.to(dtype=torch.long, device=device)

    b = bounds.numel() - 1
    if b < 1:
        raise ValueError(f"ptr must have >= 2 elements, got {bounds.numel()}")

    cut2 = float(cutoff) * float(cutoff)
    # fp64 距离判定做 golden（matscipy 在 CPU 上用 double 精度比较）
    pos = (
        positions.to(dtype=torch.float64)
        if positions.dtype != torch.float64
        else positions
    )
    d2 = torch.cdist(pos, pos, p=2.0) ** 2  # (N, N)
    valid = d2 < cut2
    valid.fill_diagonal_(False)

    edge_rows: list = []
    counts: list = []
    for k in range(b):
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        sub = valid[lo:hi, lo:hi]
        idx = torch.nonzero(sub, as_tuple=False)  # row-major => (i asc, j asc)
        counts.append(idx.shape[0])
        if idx.numel():
            edge_rows.append(idx.t() + lo)  # 全局索引
        else:
            edge_rows.append(torch.empty(2, 0, dtype=torch.long, device=device))

    num_edges_per_graph = (
        torch.stack([torch.tensor(c, dtype=torch.long, device=device) for c in counts])
        if b
        else torch.zeros(0, dtype=torch.long, device=device)
    )
    if edge_rows:
        edge_index = torch.cat(edge_rows, dim=1).to(dtype=torch.int64)
    else:
        edge_index = torch.empty(2, 0, dtype=torch.int64, device=device)
    num_edges_total = edge_index.shape[1]
    return (
        edge_index,
        num_edges_per_graph.to(dtype=torch.int64),
        torch.tensor(num_edges_total, dtype=torch.long, device=device),
    )


def compare_with_matscipy(positions, cutoff: float = 5.0) -> bool:
    """与 matscipy golden 交叉验证（单图形态，CPU numpy）。"""
    import numpy as np
    from matscipy.neighbours import neighbour_list

    pos = positions.detach().cpu().double().numpy()
    max_positions = np.max(np.absolute(pos)) + 1
    cell = np.identity(3, dtype=float)
    cell[0, :] = max_positions * 5 * cutoff * cell[0, :]
    cell[1, :] = max_positions * 5 * cutoff * cell[1, :]
    cell[2, :] = max_positions * 5 * cutoff * cell[2, :]
    i, j, s = neighbour_list(
        quantities="ijS",
        pbc=(False, False, False),
        cell=cell,
        positions=pos,
        cutoff=cutoff,
    )
    keep = ~((i == j) & np.all(s == 0, axis=1))
    ref = np.stack((i[keep], j[keep]))
    got = golden_radius_neighbor_list(positions, None, cutoff)[0].cpu().numpy()
    if ref.shape != got.shape:
        return False
    return bool(np.array_equal(ref, got))


# ===========================================================================
# PBC golden（v2 mace_pbc_radius_neighbor_list 的权威基准）
#
# 语义 = docs/PBC_SEMANTICS.md（2026-11-28 实测锁定）：
#   1. 边 (i,j,S) ⟺ |pos[j] − pos[i] + S·cell| < cutoff（严格小于，fp64 判定）
#   2. 自零边不出现（i==j 且 S==0 排除）；跨镜像自边（i==j 且 S≠0）保留
#   3. 输出边序：图内 (i asc, j asc, S 字典序)，图间按图序（确定性契约）
#   4. edge_index 全局索引；unit_shifts 与 edge_index 同列
#   5. 输入坐标须 prewrapped（S 为最小化 |D| 的整数位移，语义不含 wrap）
# ===========================================================================


def build_pbc_shifts(cell, pbc, cutoff: float):
    """单图镜像枚举表（host 侧，numpy）。"""
    import numpy as np

    cell = np.asarray(cell, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3,3), got {cell.shape}")
    pbc = np.asarray(pbc, dtype=bool)
    inv = np.linalg.inv(cell)
    d_spacings = [1.0 / np.linalg.norm(inv[:, k]) for k in range(3)]
    ns = [int(np.ceil(cutoff / d_spacings[k])) if pbc[k] else 0 for k in range(3)]
    return pbc_shift_grid(ns)


def build_pbc_shifts_batch(cells, pbc, cutoff: float):
    """整批最坏上界枚举表（算子 host 侧共享逻辑）。"""
    import numpy as np

    cells = np.asarray(cells, dtype=np.float64)
    if cells.ndim == 2:
        cells = cells[None, :, :]
    if not any(pbc):
        return np.zeros((1, 3), dtype=np.int64)
    max_n = np.zeros(3, dtype=np.int64)
    for k in range(3):
        if not pbc[k]:
            continue
        for b in range(cells.shape[0]):
            inv = np.linalg.inv(cells[b])
            d_k = 1.0 / np.linalg.norm(inv[:, k])
            max_n[k] = max(max_n[k], int(np.ceil(cutoff / d_k)))
    return pbc_shift_grid(max_n)


def golden_pbc_radius_neighbor_list(
    positions: torch.Tensor,
    ptr: Optional[torch.Tensor] = None,
    cells: Optional[torch.Tensor] = None,
    pbc=(True, True, True),
    cutoff: float = 5.0,
    shifts: Optional[torch.Tensor] = None,
):
    """纯 torch PBC golden（fp64 判定，CPU/NPU 均可跑）。"""
    import numpy as np

    pos64, bounds, cells_np = prepare_pbc_batch(positions, ptr, cells)
    pbc_np = np.asarray(pbc, dtype=bool)
    cut2 = float(cutoff) * float(cutoff)
    shifts_np = (
        shifts.detach().cpu().numpy().astype(np.int64) if shifts is not None else None
    )

    edge_rows: list = []
    shift_rows: list = []
    counts: list = []
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        shifts_b = (
            shifts_np
            if shifts_np is not None
            else build_pbc_shifts(cells_np[b], pbc_np, cutoff)
        )
        edge_b, shift_b = pbc_graph_edges(pos64, lo, hi, cells_np[b], shifts_b, cut2)
        counts.append(edge_b.shape[1])
        if edge_b.shape[1]:
            edge_rows.append(edge_b)
            shift_rows.append(shift_b)

    if edge_rows:
        edge_index = torch.from_numpy(np.concatenate(edge_rows, axis=1)).to(torch.int64)
        unit_shifts = torch.from_numpy(np.concatenate(shift_rows, axis=1)).to(
            torch.int64
        )
    else:
        edge_index = torch.empty(2, 0, dtype=torch.int64)
        unit_shifts = torch.empty(3, 0, dtype=torch.int64)
    num_pg = torch.tensor(counts, dtype=torch.int64)
    num_total = torch.tensor(int(sum(counts)), dtype=torch.int64)
    return edge_index, unit_shifts, num_pg, num_total


def compare_with_matscipy_pbc(
    positions, cell, pbc=(True, True, True), cutoff: float = 5.0, ptr=None
) -> bool:
    """PBC 交叉验证：matscipy vs golden，两侧 lexsort 后全等。"""
    import numpy as np

    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("positions must be (N,3)")
    bounds = (
        [int(x) for x in np.asarray(ptr).tolist()]
        if ptr is not None
        else [0, pos.shape[0]]
    )
    cells = np.asarray(cell, dtype=np.float64)
    if cells.ndim == 2:
        cells = np.repeat(cells[None, :, :], len(bounds) - 1, axis=0)

    ref = matscipy_pbc_reference(pos, cells, bounds, pbc, cutoff)
    got_e, got_s, _, _ = golden_pbc_radius_neighbor_list(
        torch.from_numpy(pos),
        None if ptr is None else torch.tensor(bounds),
        cells,
        pbc,
        cutoff,
    )
    got = np.concatenate((got_e.numpy(), got_s.numpy()), axis=0)
    if ref.size == 0 and got.size == 0:
        return True
    if ref.shape != got.shape:
        return False
    return bool(
        np.array_equal(
            ref[:, pbc_edge_order(ref)].T,
            got[:, pbc_edge_order(got)].T,
        )
    )

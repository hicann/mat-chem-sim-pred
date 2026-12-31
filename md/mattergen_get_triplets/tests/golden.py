# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent stable-CSR triplet golden; no tensor library is required."""


class CapacityError(ValueError):
    def __init__(self, required, capacity):
        super().__init__(f"required {required} triplets, capacity {capacity}")
        self.required, self.capacity = required, capacity


def ensure_capacity(required, capacity):
    if capacity < 0:
        raise ValueError("negative capacity")
    if required > capacity:
        raise CapacityError(required, capacity)


def triplets_golden(edge_index, num_atoms):
    if len(edge_index) != 2 or len(edge_index[0]) != len(edge_index[1]):
        raise ValueError("edge_index must be [2,E]")
    if not isinstance(num_atoms, int) or isinstance(num_atoms, bool) or num_atoms <= 0:
        raise ValueError("num_atoms must be positive")
    src, dst = edge_index
    if any(
        not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < num_atoms
        for x in src + dst
    ):
        raise ValueError("edge index outside [0,num_atoms)")
    degree = [0] * num_atoms
    for atom in dst:
        degree[atom] += 1
    start = [0]
    for count in degree:
        start.append(start[-1] + count)
    fill = [0] * num_atoms
    csr = [0] * len(dst)
    for edge, atom in enumerate(dst):
        csr[start[atom] + fill[atom]] = edge
        fill[atom] += 1
    ba, ca, ragged = [], [], []
    for edge, atom in enumerate(dst):
        local = 0
        for i in range(start[atom], start[atom + 1]):
            other = csr[i]
            if other == edge:
                continue
            ba.append(other)
            ca.append(edge)
            ragged.append(local)
            local += 1
    return ba, ca, ragged

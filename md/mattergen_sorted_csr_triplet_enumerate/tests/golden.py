# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent exact-order golden for an already sorted CSR adjacency."""


class CapacityError(ValueError):
    def __init__(self, required, capacity):
        super().__init__(f"required {required} triplets, capacity {capacity}")
        self.required, self.capacity = required, capacity


def ensure_capacity(required, capacity):
    if capacity < 0:
        raise ValueError("negative capacity")
    if required > capacity:
        raise CapacityError(required, capacity)


def make_sorted_case(q_count, rows, rng):
    values = list(range(q_count))
    rng.shuffle(values)
    row_of = [rng.randrange(rows) for _ in values]
    shuffled = []
    rowptr = [0]
    for row in range(rows):
        shuffled.extend(values[q] for q in range(q_count) if row_of[q] == row)
        rowptr.append(len(shuffled))
    query = [0] * q_count
    for q, value in enumerate(values):
        query[value] = row_of[q]
    return shuffled, rowptr, query


def sorted_triplets_golden(sorted_value, rowptr, query):
    if not rowptr:
        raise ValueError("rowptr cannot be empty")
    if any(
        not isinstance(x, int) or isinstance(x, bool)
        for x in sorted_value + rowptr + query
    ):
        raise TypeError("CSR arrays must contain int64 values")
    if (
        rowptr[0] < 0
        or any(b < a for a, b in zip(rowptr, rowptr[1:]))
        or rowptr[-1] > len(sorted_value)
    ):
        raise ValueError("rowptr is not monotone within sorted_value")
    for q, row in enumerate(query):
        if not 0 <= row + 1 < len(rowptr):
            raise ValueError("query row out of range")
        begin, end = rowptr[row], rowptr[row + 1]
        if q not in sorted_value[begin:end]:
            raise ValueError("each query edge must occur in its selected row")
    ba, ca, ragged = [], [], []
    for q, row in enumerate(query):
        begin, end = rowptr[row], rowptr[row + 1]
        local = 0
        for other in sorted_value[begin:end]:
            if other == q:
                continue
            ba.append(other)
            ca.append(q)
            ragged.append(local)
            local += 1
    return ba, ca, ragged

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU reference for ordered incoming-edge pairs without backtracking."""

from operator import index

import numpy as np


def _valid_csr(offsets, sources):
    return (
        offsets.ndim == sources.ndim == 1
        and offsets.dtype.kind in "iu"
        and sources.dtype.kind in "iu"
        and offsets.size >= 2
        and offsets[0] == 0
        and offsets[-1] == sources.size
        and np.all(offsets[1:] >= offsets[:-1])
        and np.all(sources >= 0)
        and np.all(sources < offsets.size - 1)
    )


def _triplets_for_edge(offsets, sources, edge_ji, i):
    j = sources[edge_ji]
    for edge_kj in range(offsets[j], offsets[j + 1]):
        k = sources[edge_kj]
        if k != i:
            yield i, j, k, edge_kj, edge_ji


def _triplets(offsets, sources):
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for edge_ji in range(start, end):
            yield from _triplets_for_edge(offsets, sources, edge_ji, i)


def required_capacity(row_ptr, source_index):
    """Count the valid ordered triplets before allocating bounded outputs."""
    offsets, sources = np.asarray(row_ptr), np.asarray(source_index)
    if not _valid_csr(offsets, sources):
        raise ValueError("invalid destination-row CSR")
    return sum(1 for _ in _triplets(offsets, sources))


def dimenet_triplet_enumerate_fused(row_ptr, source_index, capacity):
    """Return five valid prefixes and the count/error pair from the API."""
    capacity = index(capacity)
    if not 0 < capacity <= np.iinfo(np.int32).max:
        raise ValueError("capacity must be a positive int32")
    offsets, sources = np.asarray(row_ptr), np.asarray(source_index)
    records = []
    malformed = not _valid_csr(offsets, sources)
    overflow = False
    if not malformed:
        for triplet in _triplets(offsets, sources):
            if len(records) == capacity:
                overflow = True
                break
            records.append(triplet)
    columns = np.asarray(records, dtype=np.int32).reshape(-1, 5).T
    counts = np.asarray([len(records), malformed or overflow], dtype=np.int32)
    return (*columns, counts)

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GRAPH_KERNEL_IMPL_H_
#define MATTERGEN_GRAPH_KERNEL_IMPL_H_

#include <cstdint>

#include "kernel_operator.h"

namespace mattergen_graph_device
{

__aicore__ inline bool CellEarlier(const __gm__ float* cell, uint32_t edge)
{
    const uint64_t base = 3ULL * static_cast<uint64_t>(edge);
    const float c0 = cell[base];
    const float c1 = cell[base + 1U];
    const float c2 = cell[base + 2U];
    return c0 < 0.0F || (c0 == 0.0F && c1 < 0.0F) || (c0 == 0.0F && c1 == 0.0F && c2 < 0.0F);
}

__aicore__ inline bool KeepRepresentative(const __gm__ int64_t* edgeIndex, const __gm__ float* cell, uint32_t numEdges,
                                          uint32_t edge)
{
    const int64_t source = edgeIndex[edge];
    const int64_t target = edgeIndex[static_cast<uint64_t>(numEdges) + edge];
    return source < target || (source == target && CellEarlier(cell, edge));
}

__aicore__ inline void ReorderPrep(const __gm__ int64_t* edgeIndex, const __gm__ float* cell,
                                   const __gm__ int64_t* neighbors, __gm__ int64_t* pos, __gm__ int32_t* image,
                                   __gm__ int64_t* keptPerImage, __gm__ int64_t* neighborsNew,
                                   __gm__ int64_t* numEdgesOut, uint32_t numEdges, uint32_t numImages)
{
    uint32_t edge = 0;
    for (uint32_t b = 0; b < numImages; ++b)
    {
        const int64_t count = neighbors[b];
        if (count < 0 || static_cast<uint64_t>(count) > static_cast<uint64_t>(numEdges - edge))
        {
            numEdgesOut[0] = -1;
            return;
        }
        const uint32_t end = edge + static_cast<uint32_t>(count);
        int64_t kept = 0;
        for (uint32_t k = edge; k < end; ++k)
        {
            image[k] = static_cast<int32_t>(b);
            kept += KeepRepresentative(edgeIndex, cell, numEdges, k) ? 1 : 0;
        }
        keptPerImage[b] = kept;
        neighborsNew[b] = 2 * kept;
        edge = end;
    }
    if (edge != numEdges)
    {
        numEdgesOut[0] = -1;
        return;
    }

    int64_t blockBase = 0;
    edge = 0;
    for (uint32_t b = 0; b < numImages; ++b)
    {
        const uint32_t end = edge + static_cast<uint32_t>(neighbors[b]);
        int64_t rank = 0;
        for (uint32_t k = edge; k < end; ++k)
        {
            const bool keep = KeepRepresentative(edgeIndex, cell, numEdges, k);
            pos[k] = keep ? blockBase + rank : -1;
            rank += keep ? 1 : 0;
        }
        blockBase += 2 * keptPerImage[b];
        edge = end;
    }
    numEdgesOut[0] = blockBase;
}

__aicore__ inline void ReorderWrite(const __gm__ int64_t* edgeIndex, const __gm__ float* cell,
                                    const __gm__ float* distance, const __gm__ float* vector, const __gm__ int64_t* pos,
                                    const __gm__ int32_t* image, const __gm__ int64_t* keptPerImage,
                                    const __gm__ int64_t* numEdgesOut, __gm__ int64_t* edgeIndexOut,
                                    __gm__ float* cellOut, __gm__ float* distanceOut, __gm__ float* vectorOut,
                                    uint32_t numEdges, int64_t edgeCapacity)
{
    const int64_t actual = numEdgesOut[0];
    // The count is device data.  No output write is attempted for malformed input or
    // insufficient capacity; the caller must treat the complete result as invalid.
    if (actual < 0 || actual > edgeCapacity || actual > 2LL * static_cast<int64_t>(numEdges))
    {
        return;
    }
    for (uint32_t k = 0; k < numEdges; ++k)
    {
        const int64_t forward = pos[k];
        if (forward < 0)
        {
            continue;
        }
        const int64_t reverse = forward + keptPerImage[image[k]];
        if (forward >= actual || reverse >= actual)
        {
            return;
        }
        const int64_t source = edgeIndex[k];
        const int64_t target = edgeIndex[static_cast<uint64_t>(numEdges) + k];
        edgeIndexOut[forward] = source;
        edgeIndexOut[edgeCapacity + forward] = target;
        edgeIndexOut[reverse] = target;
        edgeIndexOut[edgeCapacity + reverse] = source;
        for (uint32_t axis = 0; axis < 3U; ++axis)
        {
            const uint64_t inputBase = 3ULL * static_cast<uint64_t>(k) + axis;
            const int64_t forwardBase = 3LL * forward + axis;
            const int64_t reverseBase = 3LL * reverse + axis;
            const float c = cell[inputBase];
            const float v = vector[inputBase];
            cellOut[forwardBase] = c;
            cellOut[reverseBase] = -c;
            vectorOut[forwardBase] = v;
            vectorOut[reverseBase] = -v;
        }
        distanceOut[forward] = distance[k];
        distanceOut[reverse] = distance[k];
    }
}

__aicore__ inline void GetTripletsPrep(const __gm__ int64_t* edgeIndex, __gm__ int64_t* degree, __gm__ int64_t* start,
                                       __gm__ int64_t* target, __gm__ int64_t* csr, __gm__ int64_t* fill,
                                       __gm__ int64_t* outputOffset, __gm__ int64_t* numTriplets, uint32_t numEdges,
                                       uint32_t numAtoms)
{
    numTriplets[0] = 0;
    outputOffset[0] = 0;
    if (numAtoms == 0U)
    {
        numTriplets[0] = -1;
        return;
    }
    for (uint32_t atom = 0; atom < numAtoms; ++atom)
    {
        degree[atom] = 0;
        fill[atom] = 0;
    }
    for (uint32_t edge = 0; edge < numEdges; ++edge)
    {
        const int64_t source = edgeIndex[edge];
        const int64_t dst = edgeIndex[static_cast<uint64_t>(numEdges) + edge];
        if (source < 0 || source >= numAtoms || dst < 0 || dst >= numAtoms)
        {
            numTriplets[0] = -1;
            return;
        }
        target[edge] = dst;
        ++degree[dst];
    }
    int64_t accumulated = 0;
    for (uint32_t atom = 0; atom < numAtoms; ++atom)
    {
        start[atom] = accumulated;
        accumulated += degree[atom];
    }
    start[numAtoms] = accumulated;
    for (uint32_t edge = 0; edge < numEdges; ++edge)
    {
        const int64_t dst = target[edge];
        csr[start[dst] + fill[dst]] = edge;
        ++fill[dst];
    }
    int64_t total = 0;
    for (uint32_t edge = 0; edge < numEdges; ++edge)
    {
        total += degree[target[edge]] - 1;
        outputOffset[edge + 1U] = total;
    }
    numTriplets[0] = total;
}

__aicore__ inline void GetTripletsWrite(const __gm__ int64_t* target, const __gm__ int64_t* start,
                                        const __gm__ int64_t* csr, const __gm__ int64_t* outputOffset,
                                        const __gm__ int64_t* numTriplets, __gm__ int64_t* id3Ba, __gm__ int64_t* id3Ca,
                                        __gm__ int64_t* id3Ragged, uint32_t numEdges, int64_t tripletCapacity)
{
    const int64_t actual = numTriplets[0];
    if (actual < 0 || actual > tripletCapacity)
    {
        return;
    }
    int64_t output = 0;
    for (uint32_t edge = 0; edge < numEdges; ++edge)
    {
        if (outputOffset[edge] != output)
        {
            return;
        }
        const int64_t dst = target[edge];
        int64_t ragged = 0;
        for (int64_t i = start[dst]; i < start[dst + 1]; ++i)
        {
            const int64_t other = csr[i];
            if (other == edge)
            {
                continue;
            }
            if (output >= actual)
            {
                return;
            }
            id3Ba[output] = other;
            id3Ca[output] = edge;
            id3Ragged[output] = ragged;
            ++output;
            ++ragged;
        }
    }
}

__aicore__ inline void SortedCsrTripletEnumeratePrep(const __gm__ int64_t* sortedValue, const __gm__ int64_t* rowptr,
                                                     const __gm__ int64_t* query, __gm__ int64_t* outputOffset,
                                                     __gm__ int64_t* numTriplets, uint32_t numQueries,
                                                     uint32_t numValues, uint32_t numRows)
{
    numTriplets[0] = 0;
    outputOffset[0] = 0;
    int64_t previous = 0;
    for (uint32_t row = 0; row <= numRows; ++row)
    {
        const int64_t current = rowptr[row];
        if (current < previous || current < 0 || current > numValues)
        {
            numTriplets[0] = -1;
            return;
        }
        previous = current;
    }
    int64_t total = 0;
    for (uint32_t q = 0; q < numQueries; ++q)
    {
        const int64_t row = query[q];
        if (row < 0 || row >= numRows)
        {
            numTriplets[0] = -1;
            return;
        }
        const int64_t begin = rowptr[row];
        const int64_t end = rowptr[row + 1];
        int64_t selfCount = 0;
        for (int64_t i = begin; i < end; ++i)
        {
            selfCount += sortedValue[i] == q ? 1 : 0;
        }
        if (selfCount == 0)
        {
            numTriplets[0] = -1;
            return;
        }
        total += end - begin - selfCount;
        outputOffset[q + 1U] = total;
    }
    numTriplets[0] = total;
}

__aicore__ inline void SortedCsrTripletEnumerateWrite(const __gm__ int64_t* sortedValue, const __gm__ int64_t* rowptr,
                                                      const __gm__ int64_t* query, const __gm__ int64_t* outputOffset,
                                                      const __gm__ int64_t* numTriplets, __gm__ int64_t* id3Ba,
                                                      __gm__ int64_t* id3Ca, __gm__ int64_t* id3Ragged,
                                                      uint32_t numQueries, int64_t tripletCapacity)
{
    const int64_t actual = numTriplets[0];
    if (actual < 0 || actual > tripletCapacity)
    {
        return;
    }
    int64_t output = 0;
    for (uint32_t q = 0; q < numQueries; ++q)
    {
        if (outputOffset[q] != output)
        {
            return;
        }
        const int64_t row = query[q];
        int64_t ragged = 0;
        for (int64_t i = rowptr[row]; i < rowptr[row + 1]; ++i)
        {
            const int64_t other = sortedValue[i];
            if (other == q)
            {
                continue;
            }
            if (output >= actual)
            {
                return;
            }
            // Do not sort or otherwise normalize this row: its stored order is the API contract.
            id3Ba[output] = other;
            id3Ca[output] = q;
            id3Ragged[output] = ragged;
            ++output;
            ++ragged;
        }
    }
}

}  // namespace mattergen_graph_device

#endif  // MATTERGEN_GRAPH_KERNEL_IMPL_H_

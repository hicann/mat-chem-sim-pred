/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GRAPH_WORKSPACE_H_
#define MATTERGEN_GRAPH_WORKSPACE_H_

#include <cstdint>
#include <limits>

namespace mattergen_graph
{

constexpr uint64_t kWorkspaceAlignment = 64U;

inline bool CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs)
    {
        return false;
    }
    result = lhs + rhs;
    return true;
}

inline bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs != 0U && rhs > std::numeric_limits<uint64_t>::max() / lhs)
    {
        return false;
    }
    result = lhs * rhs;
    return true;
}

inline bool AlignUp64(uint64_t value, uint64_t& result)
{
    if (!CheckedAdd(value, kWorkspaceAlignment - 1U, result))
    {
        return false;
    }
    result = result / kWorkspaceAlignment * kWorkspaceAlignment;
    return true;
}

class WorkspaceBuilder
{
   public:
    bool Reserve(uint64_t bytes, uint64_t& offset)
    {
        offset = size_;
        uint64_t aligned = 0;
        return AlignUp64(bytes, aligned) && CheckedAdd(size_, aligned, size_);
    }

    uint64_t Size() const { return size_; }

   private:
    uint64_t size_ = 0;
};

inline bool TensorBytes(uint64_t elements, uint64_t elementSize, uint64_t& bytes)
{
    return CheckedMultiply(elements, elementSize, bytes);
}

struct ReorderWorkspace
{
    uint64_t posOffset = 0;
    uint64_t imageOffset = 0;
    uint64_t keptPerImageOffset = 0;
    uint64_t intermediateSize = 0;
};

inline bool MakeReorderWorkspace(uint64_t numEdges, uint64_t numImages, ReorderWorkspace& layout)
{
    WorkspaceBuilder builder;
    uint64_t bytes = 0;
    if (!TensorBytes(numEdges, sizeof(int64_t), bytes) || !builder.Reserve(bytes, layout.posOffset) ||
        !TensorBytes(numEdges, sizeof(int32_t), bytes) || !builder.Reserve(bytes, layout.imageOffset) ||
        !TensorBytes(numImages, sizeof(int64_t), bytes) || !builder.Reserve(bytes, layout.keptPerImageOffset))
    {
        return false;
    }
    layout.intermediateSize = builder.Size();
    return true;
}

struct TripletsWorkspace
{
    uint64_t degreeOffset = 0;
    uint64_t startOffset = 0;
    uint64_t targetOffset = 0;
    uint64_t csrOffset = 0;
    uint64_t fillOffset = 0;
    uint64_t outputOffsetOffset = 0;
    uint64_t intermediateSize = 0;
};

inline bool MakeTripletsWorkspace(uint64_t numEdges, uint64_t numAtoms, TripletsWorkspace& layout)
{
    WorkspaceBuilder builder;
    uint64_t bytes = 0;
    uint64_t starts = 0;
    if (!TensorBytes(numAtoms, sizeof(int64_t), bytes) || !builder.Reserve(bytes, layout.degreeOffset) ||
        !CheckedAdd(numAtoms, 1U, starts) || !TensorBytes(starts, sizeof(int64_t), bytes) ||
        !builder.Reserve(bytes, layout.startOffset))
    {
        return false;
    }
    if (!TensorBytes(numEdges, sizeof(int64_t), bytes) || !builder.Reserve(bytes, layout.targetOffset) ||
        !builder.Reserve(bytes, layout.csrOffset) || !TensorBytes(numAtoms, sizeof(int64_t), bytes) ||
        !builder.Reserve(bytes, layout.fillOffset))
    {
        return false;
    }
    uint64_t offsets = 0;
    if (!CheckedAdd(numEdges, 1U, offsets) || !TensorBytes(offsets, sizeof(int64_t), bytes) ||
        !builder.Reserve(bytes, layout.outputOffsetOffset))
    {
        return false;
    }
    layout.intermediateSize = builder.Size();
    return true;
}

struct SortedCsrTripletEnumerateWorkspace
{
    uint64_t outputOffsetOffset = 0;
    uint64_t intermediateSize = 0;
};

inline bool MakeSortedCsrTripletEnumerateWorkspace(uint64_t numQueries, SortedCsrTripletEnumerateWorkspace& layout)
{
    WorkspaceBuilder builder;
    uint64_t offsets = 0;
    uint64_t bytes = 0;
    if (!CheckedAdd(numQueries, 1U, offsets) || !TensorBytes(offsets, sizeof(int64_t), bytes) ||
        !builder.Reserve(bytes, layout.outputOffsetOffset))
    {
        return false;
    }
    layout.intermediateSize = builder.Size();
    return true;
}

inline bool AppendPhase(uint64_t& totalSize, uint64_t phaseSize, uint64_t& phaseOffset)
{
    phaseOffset = totalSize;
    uint64_t aligned = 0;
    return AlignUp64(phaseSize, aligned) && CheckedAdd(totalSize, aligned, totalSize);
}

}  // namespace mattergen_graph

#endif  // MATTERGEN_GRAPH_WORKSPACE_H_

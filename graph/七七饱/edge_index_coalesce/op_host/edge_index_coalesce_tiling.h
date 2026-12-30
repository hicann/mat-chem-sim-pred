/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRAPH_EDGE_INDEX_COALESCE_OP_HOST_EDGE_INDEX_COALESCE_TILING_H
#define GRAPH_EDGE_INDEX_COALESCE_OP_HOST_EDGE_INDEX_COALESCE_TILING_H

#include <cstdint>

namespace edge_index_coalesce
{

constexpr int64_t kMaxEdges = 8388608;
constexpr int64_t kMaxAttrDim = 256;
constexpr int64_t kMaxNodes = 1048576;
constexpr int64_t kMaxAttrElements = 1LL << 28;
constexpr uint32_t kInUbEdgeLimit = 4096U;

enum PathId : uint32_t
{
    kPathEmpty = 0U,
    kPathSmallInUb = 1U,
    kPathLargeGmRadix = 2U,
};

struct EdgeIndexCoalesceTilingPlan
{
    uint32_t numEdges;
    uint32_t attrDim;
    uint32_t numNodes;
    uint32_t outCap;
    uint32_t pathKey;
    uint32_t blockDim;
    uint32_t reserved0;
    uint32_t reserved1;
};

inline bool ValidateParams(int64_t numEdges, int64_t attrDim, int64_t numNodes, int64_t outCap)
{
    if (numEdges < 0 || numEdges > kMaxEdges || attrDim < 0 || attrDim > kMaxAttrDim)
    {
        return false;
    }
    if (numNodes < 1 || numNodes > kMaxNodes)
    {
        return false;
    }
    if (numEdges * attrDim > kMaxAttrElements)
    {
        return false;
    }
    if (numEdges == 0)
    {
        return outCap == 0;
    }
    return (outCap >= 1) && (outCap <= numEdges);
}

inline bool PlanEdgeIndexCoalesce(int64_t numEdges, int64_t attrDim, int64_t numNodes, int64_t outCap,
                                  EdgeIndexCoalesceTilingPlan* outPlan, uint64_t* outWorkspaceBytes)
{
    if (outPlan == nullptr || outWorkspaceBytes == nullptr)
    {
        return false;
    }
    if (!ValidateParams(numEdges, attrDim, numNodes, outCap))
    {
        return false;
    }
    outPlan->numEdges = static_cast<uint32_t>(numEdges);
    outPlan->attrDim = static_cast<uint32_t>(attrDim);
    outPlan->numNodes = static_cast<uint32_t>(numNodes);
    outPlan->outCap = static_cast<uint32_t>(outCap);
    outPlan->blockDim = 1U;
    outPlan->reserved0 = 0U;
    outPlan->reserved1 = 0U;
    if (numEdges == 0)
    {
        outPlan->pathKey = kPathEmpty;
        *outWorkspaceBytes = 0ULL;
        return true;
    }
    if (static_cast<uint32_t>(numEdges) <= kInUbEdgeLimit)
    {
        outPlan->pathKey = kPathSmallInUb;
        *outWorkspaceBytes = 256ULL;
        return true;
    }
    outPlan->pathKey = kPathLargeGmRadix;
    const uint64_t rawBytes = static_cast<uint64_t>(numEdges) * 6ULL * sizeof(uint32_t);
    *outWorkspaceBytes = ((rawBytes + 255ULL) / 256ULL) * 256ULL;
    return true;
}

}  // namespace edge_index_coalesce

#endif

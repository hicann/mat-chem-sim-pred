/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRAPH_MESH_EDGE_MESSAGE_PASSING_OP_HOST_MESH_EDGE_MESSAGE_PASSING_TILING_H
#define GRAPH_MESH_EDGE_MESSAGE_PASSING_OP_HOST_MESH_EDGE_MESSAGE_PASSING_TILING_H

#include <cstdint>

namespace mesh_edge_message_passing
{

constexpr int64_t kMaxNodes = 1048576;
constexpr int64_t kMaxEdges = 4194304;
constexpr int64_t kMaxFeatureDim = 256;
constexpr int64_t kMaxCombinedElements = 1LL << 28;
constexpr uint32_t kDefaultMaxCores = 16U;
constexpr uint32_t kNodeShardGran = 16U;

struct MeshEdgeMessagePassingTilingPlan
{
    uint32_t numNodes;
    uint32_t numEdges;
    uint32_t dimNode;
    uint32_t dimEdge;
    uint32_t act;
    uint32_t residual;
    uint32_t blockDim;
    uint32_t reserved;
};

inline bool ValidateDimsAndScale(int64_t numNodes, int64_t numEdges, int64_t dimNode, int64_t dimEdge, int64_t act)
{
    if (numNodes < 1 || numNodes > kMaxNodes || numEdges < 1 || numEdges > kMaxEdges)
    {
        return false;
    }
    if (dimNode < 1 || dimNode > kMaxFeatureDim || dimEdge < 1 || dimEdge > kMaxFeatureDim)
    {
        return false;
    }
    if (act != 0 && act != 1)
    {
        return false;
    }
    const int64_t edgeWork = numEdges * (2 * dimNode + dimEdge);
    const int64_t nodeWork = numNodes * (dimNode + dimEdge);
    return (edgeWork + nodeWork) <= kMaxCombinedElements;
}

inline uint32_t ChooseBlockDim(int64_t numNodes, int64_t dimEdge, uint32_t availCores)
{
    if (availCores == 0U || (dimEdge % 16) != 0 || numNodes < 64)
    {
        return 1U;
    }
    const uint32_t maxCap = (availCores < kDefaultMaxCores) ? availCores : kDefaultMaxCores;
    const uint32_t chunks = static_cast<uint32_t>((numNodes + kNodeShardGran - 1) / kNodeShardGran);
    return (chunks < maxCap) ? chunks : maxCap;
}

inline bool PlanMeshEdgeMessagePassing(int64_t numNodes, int64_t numEdges, int64_t dimNode, int64_t dimEdge,
                                       int64_t act, bool residual, uint32_t availCores,
                                       MeshEdgeMessagePassingTilingPlan* outPlan, uint64_t* outWorkspaceBytes)
{
    if (outPlan == nullptr || outWorkspaceBytes == nullptr)
    {
        return false;
    }
    if (!ValidateDimsAndScale(numNodes, numEdges, dimNode, dimEdge, act))
    {
        return false;
    }
    outPlan->numNodes = static_cast<uint32_t>(numNodes);
    outPlan->numEdges = static_cast<uint32_t>(numEdges);
    outPlan->dimNode = static_cast<uint32_t>(dimNode);
    outPlan->dimEdge = static_cast<uint32_t>(dimEdge);
    outPlan->act = static_cast<uint32_t>(act);
    outPlan->residual = residual ? 1U : 0U;
    outPlan->blockDim = ChooseBlockDim(numNodes, dimEdge, availCores);
    outPlan->reserved = 0U;
    const uint64_t rawBytes = static_cast<uint64_t>(numNodes) * static_cast<uint64_t>(dimEdge) * sizeof(float);
    *outWorkspaceBytes = ((rawBytes + 255ULL) / 256ULL) * 256ULL;
    return true;
}

}  // namespace mesh_edge_message_passing

#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mesh_edge_message_passing_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "mesh_edge_message_passing_tiling.h"

extern "C" void mesh_edge_message_passing_do(uint32_t blockDim, void* stream, uint8_t* node, uint8_t* edgeIndex,
                                             uint8_t* edgeAttr, uint8_t* we, uint8_t* be, uint8_t* wn, uint8_t* bn,
                                             uint8_t* nodeOut, uint8_t* edgeOut, uint8_t* workspace, uint8_t* tiling);

namespace
{

constexpr uint64_t kTilingRegionBytes = 256ULL;

bool CheckIoPointers(void* node, void* edgeIndex, void* edgeAttr, void* we, void* be, void* wn, void* bn, void* nodeOut,
                     void* edgeOut, void* workspace)
{
    return (node != nullptr) && (edgeIndex != nullptr) && (edgeAttr != nullptr) && (we != nullptr) && (be != nullptr) &&
           (wn != nullptr) && (bn != nullptr) && (nodeOut != nullptr) && (edgeOut != nullptr) && (workspace != nullptr);
}

}  // namespace

extern "C" uint64_t aclnnMeshEdgeMessagePassingGetWorkspaceSize(int64_t numNodes, int64_t numEdges, int64_t dimNode,
                                                                int64_t dimEdge, int64_t act, bool residual)
{
    mesh_edge_message_passing::MeshEdgeMessagePassingTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!mesh_edge_message_passing::PlanMeshEdgeMessagePassing(numNodes, numEdges, dimNode, dimEdge, act, residual,
                                                               mesh_edge_message_passing::kDefaultMaxCores, &plan,
                                                               &userWs))
    {
        return 0ULL;
    }
    return userWs + kTilingRegionBytes;
}

extern "C" int32_t aclnnMeshEdgeMessagePassing(void* node, void* edge_index, void* edge_attr, void* we, void* be,
                                               void* wn, void* bn, void* node_out, void* edge_out, int64_t numNodes,
                                               int64_t numEdges, int64_t dimNode, int64_t dimEdge, int64_t act,
                                               bool residual, void* workspace, uint64_t workspaceSize, void* stream)
{
    if (!CheckIoPointers(node, edge_index, edge_attr, we, be, wn, bn, node_out, edge_out, workspace))
    {
        return -1;
    }
    mesh_edge_message_passing::MeshEdgeMessagePassingTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!mesh_edge_message_passing::PlanMeshEdgeMessagePassing(numNodes, numEdges, dimNode, dimEdge, act, residual,
                                                               mesh_edge_message_passing::kDefaultMaxCores, &plan,
                                                               &userWs))
    {
        return -1;
    }
    if (workspaceSize < userWs + kTilingRegionBytes)
    {
        return -1;
    }
    auto* wsBytes = static_cast<uint8_t*>(workspace);
    uint8_t* devTiling = wsBytes + userWs;
    const aclError cpRet = aclrtMemcpyAsync(devTiling, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE,
                                            static_cast<aclrtStream>(stream));
    if (cpRet != ACL_SUCCESS || aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) != ACL_SUCCESS)
    {
        return -1;
    }
    mesh_edge_message_passing_do(plan.blockDim, stream, static_cast<uint8_t*>(node), static_cast<uint8_t*>(edge_index),
                                 static_cast<uint8_t*>(edge_attr), static_cast<uint8_t*>(we), static_cast<uint8_t*>(be),
                                 static_cast<uint8_t*>(wn), static_cast<uint8_t*>(bn), static_cast<uint8_t*>(node_out),
                                 static_cast<uint8_t*>(edge_out), wsBytes, devTiling);
    return 0;
}

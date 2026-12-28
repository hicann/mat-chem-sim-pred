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
#include "mesh_edge_message_passing_tiling.h"

#include <cstdint>
#include <limits>
#include "acl/acl.h"

namespace {

uint64_t ComputeAlignedTilingBytes()
{
    constexpr uint64_t kAlign = 32U;
    return (sizeof(MeshEdgeMpTiling) + kAlign - 1U) / kAlign * kAlign;
}

bool FitsPositiveI32(int64_t value)
{
    return value > 0 && value <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
}

bool ValidateBuffers(
    void* node, void* edgeIndex, void* edgeAttr, void* weightE, void* biasE,
    void* weightN, void* biasN, void* nodeOut, void* edgeOut)
{
    bool firstOk = (node != nullptr) && (edgeIndex != nullptr) && (edgeAttr != nullptr) && (weightE != nullptr);
    bool restOk = (biasE != nullptr) && (weightN != nullptr) && (biasN != nullptr);
    bool outOk = (nodeOut != nullptr) && (edgeOut != nullptr);
    return firstOk && restOk && outOk;
}

}

extern "C" uint32_t aclrtlaunch_mesh_edge_message_passing_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* node, void* edgeIndex, void* edgeAttr,
    void* weightE, void* biasE, void* weightN, void* biasN,
    void* nodeOut, void* edgeOut, void* workspace, void* tiling);

extern "C" uint64_t aclnnMeshEdgeMessagePassingGetWorkspaceSize(
    int64_t numNodes, int64_t numEdges, int64_t dimN, int64_t dimE)
{
    (void)numNodes;
    (void)numEdges;
    (void)dimN;
    (void)dimE;
    return ComputeAlignedTilingBytes();
}

extern "C" int32_t aclnnMeshEdgeMessagePassing(
    void* node, void* edgeIndex, void* edgeAttr,
    void* weightE, void* biasE, void* weightN, void* biasN,
    void* nodeOut, void* edgeOut,
    int64_t numNodes, int64_t numEdges, int64_t dimN, int64_t dimE,
    int64_t actMode, bool residual, void* workspace, uint64_t workspaceSize, void* stream)
{
    const uint64_t reqBytes = ComputeAlignedTilingBytes();
    bool bufOk = ValidateBuffers(node, edgeIndex, edgeAttr, weightE, biasE, weightN, biasN, nodeOut, edgeOut);
    bool sysOk = (workspace != nullptr) && (stream != nullptr) && (workspaceSize >= reqBytes);
    bool dimOk = FitsPositiveI32(numNodes) && FitsPositiveI32(numEdges) &&
                 FitsPositiveI32(dimN) && FitsPositiveI32(dimE);
    bool actOk = (actMode == 0 || actMode == 1);
    if (!bufOk || !sysOk || !dimOk || !actOk) {
        return ACL_ERROR_INVALID_PARAM;
    }
    MeshEdgeMpTiling tiling{};
    bool planned = me_mp_plan::PlanMeshEdgeMpTiling(
        static_cast<int32_t>(numNodes), static_cast<int32_t>(numEdges),
        static_cast<int32_t>(dimN), static_cast<int32_t>(dimE),
        static_cast<int32_t>(actMode), residual, 20, tiling);
    if (!planned) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t copyRet = aclrtMemcpy(workspace, sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE);
    if (copyRet != ACL_SUCCESS) {
        return copyRet;
    }
    uint32_t launchRet = aclrtlaunch_mesh_edge_message_passing_kernel(
        static_cast<uint32_t>(tiling.blockDim), reinterpret_cast<aclrtStream>(stream),
        node, edgeIndex, edgeAttr, weightE, biasE, weightN, biasN, nodeOut, edgeOut, workspace, workspace);
    return (launchRet == 0U) ? ACL_SUCCESS : static_cast<int32_t>(launchRet);
}

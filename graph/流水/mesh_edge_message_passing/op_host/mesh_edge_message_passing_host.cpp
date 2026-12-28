/*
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

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_mesh_edge_message_passing_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    MeshEdgeMessagePassingTiling*);

namespace
{
int64_t QueryMeshAicCores()
{
    int32_t devId = 0;
    int64_t hwAic = 0;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS &&
        aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_AICORE_CORE_NUM, &hwAic) == ACL_SUCCESS &&
        hwAic > 0)
    {
        return hwAic;
    }
    return 20;
}

bool ValidateMeshDirectPtrs(void* node, void* edgeIndex, void* edgeAttr, void* we, void* be,
                            void* wn, void* bn, void* nodeOut, void* edgeOut, void* stream)
{
    const bool inOk = (node != nullptr) && (edgeIndex != nullptr) && (edgeAttr != nullptr);
    const bool wOk = (we != nullptr) && (be != nullptr) && (wn != nullptr) && (bn != nullptr);
    const bool outOk = (nodeOut != nullptr) && (edgeOut != nullptr) && (stream != nullptr);
    return inOk && wOk && outOk;
}
}  // namespace

extern "C" int32_t aclnnMeshEdgeMessagePassingDirect(
    void* node, void* edgeIndex, void* edgeAttr,
    void* we, void* be, void* wn, void* bn,
    void* nodeOut, void* edgeOut,
    int64_t n, int64_t e, int64_t dn, int64_t de, int64_t act, bool residual, void* stream)
{
    if (!ValidateMeshDirectPtrs(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, stream))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    MeshEdgeMessagePassingTiling tiling{};
    uint32_t blockDim = 1U;
    size_t wsBytes = 0U;
    if (!mesh_mp_host_plan::BuildPlan(n, e, dn, de, act, residual, QueryMeshAicCores(), tiling, blockDim, wsBytes))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* ws = nullptr;
    if (wsBytes > 0U)
    {
        const aclError allocRet = aclrtMalloc(&ws, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (allocRet != ACL_SUCCESS)
        {
            return static_cast<int32_t>(allocRet);
        }
    }
    const uint32_t res = aclrtlaunch_mesh_edge_message_passing_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, ws, &tiling);
    if (ws != nullptr)
    {
        (void)aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream));
        (void)aclrtFree(ws);
    }
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

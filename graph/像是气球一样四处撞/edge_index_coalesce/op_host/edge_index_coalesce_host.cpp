/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "edge_index_coalesce_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "edge_index_coalesce_tiling.h"

extern "C" void edge_index_coalesce_do(uint32_t blockDim, void* stream, uint8_t* src, uint8_t* dst, uint8_t* attr,
                                       uint8_t* outSrc, uint8_t* outDst, uint8_t* outAttr, uint8_t* inverse,
                                       uint8_t* workspace, uint8_t* tiling);

namespace
{

constexpr uint64_t kTilingRegionBytes = 256ULL;

bool CheckRequiredPointers(void* src, void* dst, void* attr, void* outSrc, void* outDst, void* outAttr, void* inverse,
                           void* workspace, int64_t numEdges, int64_t attrDim)
{
    if (workspace == nullptr)
    {
        return false;
    }
    if (numEdges == 0)
    {
        return true;
    }
    if (src == nullptr || dst == nullptr || outSrc == nullptr || outDst == nullptr || inverse == nullptr)
    {
        return false;
    }
    return (attrDim == 0) || (attr != nullptr && outAttr != nullptr);
}

}  // namespace

extern "C" uint64_t aclnnEdgeIndexCoalesceGetWorkspaceSize(int64_t numEdges, int64_t attrDim, int64_t numNodes,
                                                           int64_t outCap)
{
    edge_index_coalesce::EdgeIndexCoalesceTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!edge_index_coalesce::PlanEdgeIndexCoalesce(numEdges, attrDim, numNodes, outCap, &plan, &userWs))
    {
        return 0ULL;
    }
    return userWs + kTilingRegionBytes;
}

extern "C" int32_t aclnnEdgeIndexCoalesce(void* src, void* dst, void* attr, void* out_src, void* out_dst,
                                          void* out_attr, void* inverse, int64_t numEdges, int64_t attrDim,
                                          int64_t numNodes, int64_t outCap, void* workspace, uint64_t workspaceSize,
                                          void* stream)
{
    if (!CheckRequiredPointers(src, dst, attr, out_src, out_dst, out_attr, inverse, workspace, numEdges, attrDim))
    {
        return -1;
    }
    edge_index_coalesce::EdgeIndexCoalesceTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!edge_index_coalesce::PlanEdgeIndexCoalesce(numEdges, attrDim, numNodes, outCap, &plan, &userWs))
    {
        return -1;
    }
    if (workspaceSize < userWs + kTilingRegionBytes)
    {
        return -1;
    }
    if (numEdges == 0)
    {
        return 0;
    }
    auto* wsBytes = static_cast<uint8_t*>(workspace);
    uint8_t* devTiling = wsBytes + userWs;
    const aclError cpRet = aclrtMemcpyAsync(devTiling, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE,
                                            static_cast<aclrtStream>(stream));
    if (cpRet != ACL_SUCCESS || aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) != ACL_SUCCESS)
    {
        return -1;
    }
    edge_index_coalesce_do(plan.blockDim, stream, static_cast<uint8_t*>(src), static_cast<uint8_t*>(dst),
                           static_cast<uint8_t*>(attr), static_cast<uint8_t*>(out_src), static_cast<uint8_t*>(out_dst),
                           static_cast<uint8_t*>(out_attr), static_cast<uint8_t*>(inverse), wsBytes, devTiling);
    return 0;
}

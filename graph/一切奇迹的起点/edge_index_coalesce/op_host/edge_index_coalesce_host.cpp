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
#include "edge_index_coalesce_tiling.h"

#include <cstdint>
#include "acl/acl.h"

namespace {

uint64_t AlignEcTilingBytes()
{
    constexpr uint64_t kGran = 64U;
    return (sizeof(EdgeCoalesceTiling) + kGran - 1U) / kGran * kGran;
}

bool CheckEcPointers(
    void* src, void* dst, void* outSrc, void* outDst, void* inverse, void* workspace, void* stream)
{
    bool inOk = (src != nullptr) && (dst != nullptr);
    bool outOk = (outSrc != nullptr) && (outDst != nullptr) && (inverse != nullptr);
    bool envOk = (workspace != nullptr) && (stream != nullptr);
    return inOk && outOk && envOk;
}

}

extern "C" uint32_t aclrtlaunch_edge_index_coalesce_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* src, void* dst, void* attr,
    void* outSrc, void* outDst, void* outAttr, void* inverse,
    void* workspace, void* tiling);

extern "C" uint64_t aclnnEdgeIndexCoalesceGetWorkspaceSize(
    int64_t numEdges, int64_t numUnique, int64_t attrDim)
{
    (void)numEdges;
    (void)numUnique;
    (void)attrDim;
    return AlignEcTilingBytes();
}

extern "C" int32_t aclnnEdgeIndexCoalesce(
    void* src, void* dst, void* attr,
    void* outSrc, void* outDst, void* outAttr, void* inverse,
    int64_t numEdges, int64_t numUnique, int64_t attrDim, int64_t numNodes,
    void* workspace, uint64_t workspaceSize, void* stream)
{
    const uint64_t minWs = AlignEcTilingBytes();
    if (!CheckEcPointers(src, dst, outSrc, outDst, inverse, workspace, stream) || workspaceSize < minWs) {
        return ACL_ERROR_INVALID_PARAM;
    }
    bool hasAttr = (attr != nullptr) && (outAttr != nullptr) && (attrDim > 0);
    EdgeCoalesceTiling cfg{};
    if (!ec_plan::PlanEdgeCoalesceTiling(numEdges, numUnique, attrDim, numNodes, hasAttr, 40, cfg)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (numEdges == 0) {
        return ACL_SUCCESS;
    }
    int32_t cpErr = aclrtMemcpy(workspace, sizeof(cfg), &cfg, sizeof(cfg), ACL_MEMCPY_HOST_TO_DEVICE);
    if (cpErr != ACL_SUCCESS) {
        return cpErr;
    }
    uint32_t launchErr = aclrtlaunch_edge_index_coalesce_kernel(
        static_cast<uint32_t>(cfg.blockDim), reinterpret_cast<aclrtStream>(stream),
        src, dst, attr, outSrc, outDst, outAttr, inverse, workspace, workspace);
    return (launchErr == 0U) ? ACL_SUCCESS : static_cast<int32_t>(launchErr);
}

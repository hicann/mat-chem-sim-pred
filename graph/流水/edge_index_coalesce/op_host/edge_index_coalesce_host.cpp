/*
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

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_edge_index_coalesce_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, EdgeIndexCoalesceTiling*);

extern "C" int32_t aclnnEdgeIndexCoalesceDirect(
    void* src, void* dst, void* attr,
    void* outSrc, void* outDst, void* outAttr, void* inverse,
    int64_t k, int64_t kp, int64_t d, int64_t numNodes, void* stream)
{
    const bool inputsValid = (src != nullptr) && (dst != nullptr) && (attr != nullptr) && (stream != nullptr);
    const bool outputsValid = (outSrc != nullptr) && (outDst != nullptr) &&
                              (outAttr != nullptr) && (inverse != nullptr);
    if (!inputsValid || !outputsValid)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t vecCores = 40;
    int32_t devId = 0;
    int64_t hwVec = 0;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS &&
        aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwVec) == ACL_SUCCESS &&
        hwVec > 0)
    {
        vecCores = hwVec;
    }
    EdgeIndexCoalesceTiling tiling{};
    uint32_t blockDim = 1U;
    if (!coalesce_host_plan::BuildPlan(k, kp, d, numNodes, vecCores, tiling, blockDim))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t res = aclrtlaunch_edge_index_coalesce_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream), src, dst, attr, outSrc, outDst, outAttr, inverse, &tiling);
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

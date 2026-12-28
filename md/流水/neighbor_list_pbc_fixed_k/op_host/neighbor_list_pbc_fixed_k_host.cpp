/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_list_pbc_fixed_k_host.h"
#include "neighbor_list_pbc_fixed_k_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_neighbor_list_pbc_fixed_k_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, NeighborListPbcFixedKTiling*);

static int64_t ResolveFixedKAicCores()
{
    int32_t dev = 0;
    int64_t hw = 0;
    if (aclrtGetDevice(&dev) != ACL_SUCCESS) { return 20; }
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev), ACL_DEV_ATTR_AICORE_CORE_NUM, &hw) != ACL_SUCCESS) { return 20; }
    return (hw > 0) ? hw : 20;
}

extern "C" int32_t aclnnNeighborListPbcFixedKDirect(
    void* pos, void* box, void* idx, void* dist, void* num,
    int64_t bsz, int64_t natoms, int64_t kLim, float rCut, void* stream)
{
    const bool nullInput = (pos == nullptr) || (box == nullptr) || (stream == nullptr);
    const bool nullOutput = (idx == nullptr) || (dist == nullptr) || (num == nullptr);
    if (nullInput || nullOutput)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int64_t aicCores = ResolveFixedKAicCores();
    NeighborListPbcFixedKTiling tiling{};
    uint32_t blockDim = 1U;
    size_t wsBytes = 0U;
    if (!pbc_fixedk_host_plan::BuildPlan(bsz, natoms, kLim, rCut, aicCores, tiling, blockDim, wsBytes)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* wsBuf = nullptr;
    if (wsBytes > 0U) {
        const aclError status = aclrtMalloc(&wsBuf, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS) {
            return static_cast<int32_t>(status);
        }
    }
    auto aclStream = reinterpret_cast<aclrtStream>(stream);
    const uint32_t launchCode = aclrtlaunch_neighbor_list_pbc_fixed_k_kernel(
        blockDim, aclStream, pos, box, idx, dist, num, wsBuf, &tiling);
    if (wsBuf != nullptr) {
        (void)aclrtSynchronizeStream(aclStream);
        (void)aclrtFree(wsBuf);
    }
    return (launchCode == 0U) ? ACL_SUCCESS : static_cast<int32_t>(launchCode);
}

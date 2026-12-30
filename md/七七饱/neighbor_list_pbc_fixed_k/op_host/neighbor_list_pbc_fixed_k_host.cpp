/**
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

extern "C" void neighbor_list_pbc_fixed_k_kernel_do(uint32_t blockDim, void* stream, const uint8_t* pos,
                                                    const uint8_t* box, uint8_t* idx, uint8_t* dist, uint8_t* num,
                                                    uint8_t* workspace, const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return neighbor_list_pbc_fixed_k::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return neighbor_list_pbc_fixed_k::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnNeighborListPbcFixedK(const void* pos, const void* box, int64_t batch, int64_t atoms, int64_t kCap,
                                    float rCut, void* idx, void* dist, void* num, aclrtStream stream)
{
    if (pos == nullptr || box == nullptr || idx == nullptr || dist == nullptr || num == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    neighbor_list_pbc_fixed_k::NeighborListTilingPlan plan{};
    uint64_t wsBytes = 0ULL;
    if (!neighbor_list_pbc_fixed_k::PlanNeighborListPbcFixedK(batch, atoms, kCap, rCut, QueryVectorCoreNum(), &plan,
                                                               &wsBytes))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* tilingDev = nullptr;
    void* wsDev = nullptr;
    aclError ret = aclrtMalloc(&tilingDev, sizeof(plan), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS)
    {
        return ret;
    }
    if (wsBytes > 0ULL)
    {
        ret = aclrtMalloc(&wsDev, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS)
        {
            (void)aclrtFree(tilingDev);
            return ret;
        }
    }
    ret = aclrtMemcpyAsync(tilingDev, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (ret == ACL_SUCCESS)
    {
        uint8_t* wsPtr = reinterpret_cast<uint8_t*>(wsDev != nullptr ? wsDev : num);
        neighbor_list_pbc_fixed_k_kernel_do(plan.blockDim, stream, reinterpret_cast<const uint8_t*>(pos),
                                            reinterpret_cast<const uint8_t*>(box), reinterpret_cast<uint8_t*>(idx),
                                            reinterpret_cast<uint8_t*>(dist), reinterpret_cast<uint8_t*>(num), wsPtr,
                                            reinterpret_cast<const uint8_t*>(tilingDev));
        ret = aclrtSynchronizeStream(stream);
    }
    if (wsDev != nullptr)
    {
        (void)aclrtFree(wsDev);
    }
    (void)aclrtFree(tilingDev);
    return ret;
}

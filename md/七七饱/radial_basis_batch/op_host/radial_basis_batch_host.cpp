/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_host.h"

#include "radial_basis_batch_tiling.h"

extern "C" void radial_basis_batch_kernel_do(uint32_t blockDim, void* stream, const uint8_t* d, const uint8_t* idx,
                                             uint8_t* rbf, const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return radial_basis_batch::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return radial_basis_batch::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnRadialBasisBatch(const void* d, const void* idx, int64_t totalEdges, float rc, float rmin, int64_t nb,
                               int64_t pOrder, bool isHalf, void* rbf, aclrtStream stream)
{
    if (d == nullptr || idx == nullptr || rbf == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    radial_basis_batch::RadialBasisTilingPlan plan{};
    if (!radial_basis_batch::PlanRadialBasisBatch(totalEdges, rc, rmin, nb, pOrder, isHalf, QueryVectorCoreNum(),
                                                  &plan))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* tilingDev = nullptr;
    aclError ret = aclrtMalloc(&tilingDev, sizeof(plan), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS)
    {
        return ret;
    }
    ret = aclrtMemcpyAsync(tilingDev, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (ret != ACL_SUCCESS)
    {
        (void)aclrtFree(tilingDev);
        return ret;
    }
    radial_basis_batch_kernel_do(plan.blockDim, stream, reinterpret_cast<const uint8_t*>(d),
                                 reinterpret_cast<const uint8_t*>(idx), reinterpret_cast<uint8_t*>(rbf),
                                 reinterpret_cast<const uint8_t*>(tilingDev));
    ret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(tilingDev);
    return ret;
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "revin_norm_host.h"

#include "revin_norm_tiling.h"

extern "C" void revin_norm_kernel_do(uint32_t blockDim, void* stream, const uint8_t* x, const uint8_t* gamma,
                                     const uint8_t* beta, uint8_t* y, uint8_t* mean, uint8_t* stdev,
                                     const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return revin_norm::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return revin_norm::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnRevinNorm(const void* x, const void* gamma, const void* beta, int64_t batch, int64_t length,
                        int64_t channels, void* y, void* mean, void* stdev, float eps, bool affine, aclrtStream stream)
{
    if (x == nullptr || y == nullptr || mean == nullptr || stdev == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (affine && (gamma == nullptr || beta == nullptr))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    revin_norm::RevINNormTilingPlan plan{};
    if (!revin_norm::PlanRevINNorm(batch, length, channels, eps, affine, QueryVectorCoreNum(), &plan))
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
    const uint8_t* gammaPtr = reinterpret_cast<const uint8_t*>(affine ? gamma : x);
    const uint8_t* betaPtr = reinterpret_cast<const uint8_t*>(affine ? beta : x);
    revin_norm_kernel_do(plan.blockDim, stream, reinterpret_cast<const uint8_t*>(x), gammaPtr, betaPtr,
                         reinterpret_cast<uint8_t*>(y), reinterpret_cast<uint8_t*>(mean),
                         reinterpret_cast<uint8_t*>(stdev), reinterpret_cast<const uint8_t*>(tilingDev));
    ret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(tilingDev);
    return ret;
}

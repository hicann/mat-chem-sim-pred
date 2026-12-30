/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_host.h"

#include "cg_tensor_product_tiling.h"

extern "C" void cg_tensor_product_kernel_do(uint32_t blockDim, void* stream, const uint8_t* a, const uint8_t* b,
                                            const uint8_t* w, const uint8_t* path, uint8_t* out,
                                            const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return cg_tensor_product::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return cg_tensor_product::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnCgTensorProduct(const void* a, const void* b, const void* w, const void* path, int64_t rows,
                              int64_t numPaths, int64_t wLoDim, int64_t l1, int64_t l2, int64_t aCols, int64_t bCols,
                              int64_t outWidth, void* out, aclrtStream stream)
{
    if (a == nullptr || b == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (numPaths > 0 && (w == nullptr || path == nullptr || out == nullptr))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    cg_tensor_product::CgTensorProductTilingPlan plan{};
    if (!cg_tensor_product::PlanCgTensorProduct(rows, numPaths, wLoDim, l1, l2, aCols, bCols, outWidth,
                                                QueryVectorCoreNum(), &plan))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (plan.numPaths == 0U || plan.outWidth == 0U)
    {
        return ACL_SUCCESS;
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
    cg_tensor_product_kernel_do(plan.blockDim, stream, reinterpret_cast<const uint8_t*>(a),
                                reinterpret_cast<const uint8_t*>(b), reinterpret_cast<const uint8_t*>(w),
                                reinterpret_cast<const uint8_t*>(path), reinterpret_cast<uint8_t*>(out),
                                reinterpret_cast<const uint8_t*>(tilingDev));
    ret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(tilingDev);
    return ret;
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_scale_calib_host.h"

#include "quant_scale_calib_tiling.h"

extern "C" void quant_scale_calib_kernel_do(uint32_t blockDim, void* stream, const uint8_t* x, uint8_t* scale,
                                            uint8_t* zp, uint8_t* q, const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return quant_scale_calib::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return quant_scale_calib::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnQuantScaleCalib(const void* x, int64_t rows, int64_t cols, int64_t mode, int64_t qmin, int64_t qmax,
                              float percentile, void* scale, void* zp, void* q, aclrtStream stream)
{
    if (x == nullptr || scale == nullptr || zp == nullptr || q == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    quant_scale_calib::QuantScaleCalibTilingPlan plan{};
    if (!quant_scale_calib::PlanQuantScaleCalib(rows, cols, mode, qmin, qmax, percentile, QueryVectorCoreNum(), &plan))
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
    if (ret != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        (void)aclrtFree(tilingDev);
        return (ret != ACL_SUCCESS) ? ret : ACL_ERROR_FAILURE;
    }
    quant_scale_calib_kernel_do(plan.blockDim, stream, reinterpret_cast<const uint8_t*>(x),
                                reinterpret_cast<uint8_t*>(scale), reinterpret_cast<uint8_t*>(zp),
                                reinterpret_cast<uint8_t*>(q), reinterpret_cast<const uint8_t*>(tilingDev));
    ret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(tilingDev);
    return ret;
}

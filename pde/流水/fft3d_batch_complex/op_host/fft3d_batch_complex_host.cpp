/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft3d_batch_complex_host.h"
#include "fft3d_batch_complex_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_fft3d_batch_complex_mix11_kernel(
    uint32_t, aclrtStream, void*, void*, Fft3dBatchComplexTiling*);
extern "C" uint32_t aclrtlaunch_fft3d_batch_complex_mix12_kernel(
    uint32_t, aclrtStream, void*, void*, Fft3dBatchComplexTiling*);

extern "C" int32_t aclnnFft3dBatchComplexDirect(
    void* x, void* y, int64_t b, int64_t nx, int64_t ny, int64_t nz,
    bool inverse, int64_t normMode, int64_t axesMask, void* stream)
{
    if (!x || !y || !stream)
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
    Fft3dBatchComplexTiling tiling{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = fft3d_host_plan::kTilingKeyMix12;
    if (!fft3d_host_plan::BuildPlan(b, nx, ny, nz, inverse, normMode, axesMask, vecCores,
                                    tiling, blockDim, tilingKey))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t res = (tilingKey == fft3d_host_plan::kTilingKeyMix11)
        ? aclrtlaunch_fft3d_batch_complex_mix11_kernel(blockDim, reinterpret_cast<aclrtStream>(stream), x, y, &tiling)
        : aclrtlaunch_fft3d_batch_complex_mix12_kernel(blockDim, reinterpret_cast<aclrtStream>(stream), x, y, &tiling);
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

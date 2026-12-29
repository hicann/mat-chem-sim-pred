/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft3d_batch_complex_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "fft3d_batch_complex_tiling.h"

extern "C" void fft3d_batch_complex_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y, uint8_t* workspace,
                                       uint8_t* tiling);

namespace
{

constexpr uint64_t kTilingRegionBytes = 256ULL;

}  // namespace

extern "C" uint64_t aclnnFft3dBatchComplexGetWorkspaceSize(int64_t batch, int64_t nx, int64_t ny, int64_t nz,
                                                           bool inverse, int64_t normMode, int64_t axesMask)
{
    fft3d_batch_complex::Fft3dBatchComplexTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!fft3d_batch_complex::PlanFft3dBatchComplex(batch, nx, ny, nz, inverse, normMode, axesMask, &plan, &userWs))
    {
        return 0ULL;
    }
    return userWs + kTilingRegionBytes;
}

extern "C" int32_t aclnnFft3dBatchComplex(void* x, void* y, int64_t batch, int64_t nx, int64_t ny, int64_t nz,
                                          bool inverse, int64_t normMode, int64_t axesMask, void* workspace,
                                          uint64_t workspaceSize, void* stream)
{
    if (x == nullptr || y == nullptr || workspace == nullptr)
    {
        return -1;
    }
    fft3d_batch_complex::Fft3dBatchComplexTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!fft3d_batch_complex::PlanFft3dBatchComplex(batch, nx, ny, nz, inverse, normMode, axesMask, &plan, &userWs))
    {
        return -1;
    }
    if (workspaceSize < userWs + kTilingRegionBytes)
    {
        return -1;
    }
    auto* wsBytes = static_cast<uint8_t*>(workspace);
    uint8_t* devTiling = wsBytes + userWs;
    const aclError cpRet = aclrtMemcpyAsync(devTiling, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE,
                                            static_cast<aclrtStream>(stream));
    if (cpRet != ACL_SUCCESS || aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) != ACL_SUCCESS)
    {
        return -1;
    }
    fft3d_batch_complex_do(plan.blockDim, stream, static_cast<uint8_t*>(x), static_cast<uint8_t*>(y), wsBytes,
                           devTiling);
    return 0;
}

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "body_slice_extract_host.h"
#include "body_slice_extract_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_body_slice_extract_mix_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, BodySliceExtractTiling*);
extern "C" uint32_t aclrtlaunch_body_slice_extract_aiv_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, BodySliceExtractTiling*);

extern "C" int32_t aclnnBodySliceExtractDirect(
    void* x, void* starts, void* sizes, void* steps, void* y,
    int64_t b, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
    bool isF16, int64_t padMode, float padValue, void* stream)
{
    (void)sizes;
    const bool badPtr = (x == nullptr) || (starts == nullptr) || (steps == nullptr);
    if (badPtr || (y == nullptr) || (stream == nullptr))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t vecCores = 40;
    int32_t devId = 0;
    int64_t hwVec = 0;
    const bool gotDev = (aclrtGetDevice(&devId) == ACL_SUCCESS);
    if (gotDev &&
        aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwVec) == ACL_SUCCESS &&
        hwVec > 0)
    {
        vecCores = hwVec;
    }
    const bool aligned32 = (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);
    BodySliceExtractTiling tiling{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = body_slice_host_plan::kTilingKeyAiv;
    if (!body_slice_host_plan::BuildPlan(b, d1, d2, d3, s1, s2, s3, isF16, padMode, padValue,
                                         aligned32, vecCores, tiling, blockDim, tilingKey))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto aclStream = reinterpret_cast<aclrtStream>(stream);
    const uint32_t res = (tilingKey == body_slice_host_plan::kTilingKeyMix)
        ? aclrtlaunch_body_slice_extract_mix_kernel(blockDim, aclStream, x, starts, steps, y, &tiling)
        : aclrtlaunch_body_slice_extract_aiv_kernel(blockDim, aclStream, x, starts, steps, y, &tiling);
    return (res == 0U) ? ACL_SUCCESS : static_cast<int32_t>(res);
}

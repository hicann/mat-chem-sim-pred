/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_host.h"
#include "sliding_window_gather_tiling.h"

#include <cstdint>
#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_sliding_window_gather_aiv_kernel(
    uint32_t, aclrtStream, void*, void*, void*, SlidingWindowGatherTiling*);
extern "C" uint32_t aclrtlaunch_sliding_window_gather_mix_kernel(
    uint32_t, aclrtStream, void*, void*, void*, SlidingWindowGatherTiling*);

namespace
{

bool AreDirectInputsValid(const void* x, const void* stream, int64_t seqLen, int64_t channels, int64_t win,
                          int64_t stride, int64_t dilation)
{
    const bool ptrsOk = (x != nullptr) && (stream != nullptr);
    const bool shapeOk = (seqLen > 0) && (channels > 0) && (win > 0);
    const bool stepOk = (stride > 0) && (dilation > 0);
    return ptrsOk && shapeOk && stepOk;
}

int64_t QueryVectorCoreCount()
{
    constexpr int64_t kDefaultVecCores = 40;
    int32_t devId = 0;
    int64_t hwVec = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS)
    {
        return kDefaultVecCores;
    }
    const aclError ret = aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwVec);
    return (ret == ACL_SUCCESS && hwVec > 0) ? hwVec : kDefaultVecCores;
}

bool ArePointersAligned32(const void* x, const void* out, const void* index)
{
    const bool xOk = (reinterpret_cast<uintptr_t>(x) & 31U) == 0U;
    const bool outOk = (reinterpret_cast<uintptr_t>(out) & 31U) == 0U;
    const bool idxOk = (reinterpret_cast<uintptr_t>(index) & 31U) == 0U;
    return xOk && outOk && idxOk;
}

uint32_t LaunchDirectKernel(swg_tiling::LaunchPlan& plan, void* stream, void* x, void* out, void* index)
{
    aclrtStream aclStream = reinterpret_cast<aclrtStream>(stream);
    if (plan.tilingKey == swg_tiling::kTilingKeyMix)
    {
        return aclrtlaunch_sliding_window_gather_mix_kernel(plan.blockDim, aclStream, x, out, index, &plan.tiling);
    }
    return aclrtlaunch_sliding_window_gather_aiv_kernel(plan.blockDim, aclStream, x, out, index, &plan.tiling);
}

}  // namespace

extern "C" int32_t aclnnSlidingWindowGatherDirect(
    void* x, void* out, void* index, int64_t seqLen, int64_t channels,
    int64_t win, int64_t stride, int64_t dilation, uint32_t dtype, void* stream)
{
    if (!AreDirectInputsValid(x, stream, seqLen, channels, win, stride, dilation))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t winTotal = 0;
    if (!swg_tiling::ComputeWindowCount(seqLen, win, stride, dilation, winTotal))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (winTotal == 0)
    {
        return ACL_SUCCESS;
    }
    if (out == nullptr || index == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    const int64_t vecCores = QueryVectorCoreCount();
    const bool aligned32 = ArePointersAligned32(x, out, index);
    swg_tiling::LaunchPlan plan;
    if (!swg_tiling::BuildLaunchPlan(seqLen, channels, win, stride, dilation, dtype, vecCores, aligned32, plan))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t result = LaunchDirectKernel(plan, stream, x, out, index);
    return (result == 0U) ? ACL_SUCCESS : static_cast<int32_t>(result);
}

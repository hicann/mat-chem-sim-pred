/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "sliding_window_gather_tiling.h"

namespace
{

uint64_t TilingWorkspaceBytes()
{
    return (sizeof(sliding_window_gather::SlidingWindowTilingPlan) + 31ULL) / 32ULL * 32ULL;
}

bool IsAligned32(const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 31U) == 0U; }

}  // namespace

extern "C" uint32_t aclrtlaunch_sliding_window_gather_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* out,
                                                             void* index, void* workspace, void* tiling);

extern "C" uint64_t aclnnSlidingWindowGatherGetWorkspaceSize(int64_t length, int64_t channels, int64_t win,
                                                             int64_t stride, int64_t dilation)
{
    (void)length;
    (void)channels;
    (void)win;
    (void)stride;
    (void)dilation;
    return TilingWorkspaceBytes();
}

extern "C" int32_t aclnnSlidingWindowGather(void* x, void* out, void* index, int64_t length, int64_t channels,
                                            int64_t win, int64_t stride, int64_t dilation, void* workspace,
                                            uint64_t workspace_size, void* stream)
{
    const uint64_t required = aclnnSlidingWindowGatherGetWorkspaceSize(length, channels, win, stride, dilation);
    if (workspace == nullptr || stream == nullptr || workspace_size < required)
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    const bool aligned32 = (x != nullptr && out != nullptr && index != nullptr) && IsAligned32(x) && IsAligned32(out) &&
                           IsAligned32(index);
    sliding_window_gather::SlidingWindowTilingPlan plan{};
    if (!sliding_window_gather::PlanSlidingWindowGather(length, channels, win, stride, dilation,
                                                        sliding_window_gather::kDefaultMaxCores, aligned32, &plan))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (plan.windows == 0U)
    {
        return ACL_SUCCESS;
    }
    if (x == nullptr || out == nullptr || index == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    aclrtStream aclStream = reinterpret_cast<aclrtStream>(stream);
    const int32_t copyRet =
        aclrtMemcpyAsync(workspace, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE, aclStream);
    if (copyRet != ACL_SUCCESS)
    {
        return copyRet;
    }
    const uint32_t launchRet =
        aclrtlaunch_sliding_window_gather_kernel(plan.blockDim, aclStream, x, out, index, workspace, workspace);
    if (launchRet != 0U)
    {
        return static_cast<int32_t>(launchRet);
    }
    return aclrtSynchronizeStream(aclStream);
}

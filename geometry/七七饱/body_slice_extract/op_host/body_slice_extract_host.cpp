/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "body_slice_extract_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "body_slice_extract_tiling.h"

namespace
{

uint64_t TilingWorkspaceBytes() { return (sizeof(body_slice_extract::BodySliceTilingPlan) + 31ULL) / 32ULL * 32ULL; }

bool IsAligned32(const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 31U) == 0U; }

bool ValidateHostPointers(void* x, void* starts, void* sizes, void* steps, void* y, int64_t s1, int64_t s2, int64_t s3,
                          int32_t dtype, void* workspace, uint64_t workspaceSize, uint64_t required, void* stream)
{
    if (x == nullptr || starts == nullptr || sizes == nullptr || steps == nullptr)
    {
        return false;
    }
    if (workspace == nullptr || stream == nullptr || workspaceSize < required)
    {
        return false;
    }
    if (dtype != kBodySliceDtypeFloat32 && dtype != kBodySliceDtypeFloat16)
    {
        return false;
    }
    const bool hasOutput = (s1 > 0 && s2 > 0 && s3 > 0);
    return !hasOutput || y != nullptr;
}

}  // namespace

extern "C" uint32_t aclrtlaunch_body_slice_extract_kernel(uint32_t blockDim, aclrtStream stream, void* x, void* starts,
                                                          void* sizes, void* steps, void* y, void* workspace,
                                                          void* tiling);

extern "C" uint64_t aclnnBodySliceExtractGetWorkspaceSize(int64_t batch, int64_t d1, int64_t d2, int64_t d3, int64_t s1,
                                                          int64_t s2, int64_t s3)
{
    (void)batch;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)s1;
    (void)s2;
    (void)s3;
    return TilingWorkspaceBytes();
}

extern "C" int32_t aclnnBodySliceExtract(void* x, void* starts, void* sizes, void* steps, void* y, int64_t batch,
                                         int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
                                         int32_t mode, float pad_value, int32_t dtype, void* workspace,
                                         uint64_t workspace_size, void* stream)
{
    const uint64_t required = aclnnBodySliceExtractGetWorkspaceSize(batch, d1, d2, d3, s1, s2, s3);
    if (!ValidateHostPointers(x, starts, sizes, steps, y, s1, s2, s3, dtype, workspace, workspace_size, required,
                              stream))
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    const bool aligned32 = IsAligned32(x) && (y == nullptr || IsAligned32(y));
    body_slice_extract::BodySliceTilingPlan plan{};
    if (!body_slice_extract::PlanBodySliceExtract(batch, d1, d2, d3, s1, s2, s3, mode, pad_value,
                                                  dtype == kBodySliceDtypeFloat16, body_slice_extract::kDefaultMaxCores,
                                                  aligned32, &plan))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (s1 == 0 || s2 == 0 || s3 == 0)
    {
        return ACL_SUCCESS;
    }

    const int32_t copyRet = aclrtMemcpy(workspace, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE);
    if (copyRet != ACL_SUCCESS)
    {
        return copyRet;
    }
    const uint32_t launchRet = aclrtlaunch_body_slice_extract_kernel(
        plan.blockDim, reinterpret_cast<aclrtStream>(stream), x, starts, sizes, steps, y, workspace, workspace);
    return launchRet == 0U ? ACL_SUCCESS : static_cast<int32_t>(launchRet);
}

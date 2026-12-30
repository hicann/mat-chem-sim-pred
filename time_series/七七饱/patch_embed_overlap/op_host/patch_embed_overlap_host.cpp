/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "patch_embed_overlap_host.h"

#include "patch_embed_overlap_tiling.h"

extern "C" void patch_embed_overlap_kernel_do(uint32_t blockDim, void* stream, const uint8_t* x, uint8_t* z,
                                              uint8_t* padMask, const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return patch_embed_overlap::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return patch_embed_overlap::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnPatchEmbedOverlap(const void* x, int64_t batch, int64_t channels, int64_t length, void* z, void* padMask,
                                int64_t patchLen, int64_t stride, int64_t padMode, aclrtStream stream)
{
    if (x == nullptr || z == nullptr || padMask == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    patch_embed_overlap::PatchEmbedOverlapTilingPlan plan{};
    if (!patch_embed_overlap::PlanPatchEmbedOverlap(batch, channels, length, patchLen, stride, padMode,
                                                    QueryVectorCoreNum(), &plan))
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

    patch_embed_overlap_kernel_do(plan.blockDim, stream, reinterpret_cast<const uint8_t*>(x),
                                  reinterpret_cast<uint8_t*>(z), reinterpret_cast<uint8_t*>(padMask),
                                  reinterpret_cast<const uint8_t*>(tilingDev));
    ret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(tilingDev);
    return ret;
}

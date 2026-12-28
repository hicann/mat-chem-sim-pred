/*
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

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_patch_embed_overlap_kernel(
    uint32_t, aclrtStream, void*, void*, void*, PatchEmbedOverlapTiling*);

extern "C" int32_t aclnnPatchEmbedOverlapDirect(
    void* x, void* z, void* padMask, int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, int64_t padMode, void* stream)
{
    if (!x || !z || !padMask || !stream)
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
    PatchEmbedOverlapTiling tiling{};
    uint32_t blockDim = 1U;
    if (!peo_host_plan::BuildPlan(batch, channels, seqLen, patchLen, stride, padMode, vecCores, tiling, blockDim))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t res = aclrtlaunch_patch_embed_overlap_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream), x, z, padMask, &tiling);
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

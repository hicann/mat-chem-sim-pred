/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bucket_pack_mask_host.h"
#include "bucket_pack_mask_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_bucket_pack_mask_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, BucketPackMaskTiling*);

extern "C" int32_t aclnnBucketPackMaskDirect(
    void* seqs, void* offsets, void* packed, void* mask, void* inverse, void* caps,
    int64_t nrows, int64_t ncols, int64_t batch, int64_t ng, int64_t cap, bool isF16,
    const int64_t* boundaries, int64_t bLen, float padValue, void* stream)
{
    const bool inputsOk = (seqs != nullptr) && (offsets != nullptr) && (boundaries != nullptr) && (stream != nullptr);
    const bool outputsOk = (packed != nullptr) && (mask != nullptr) && (inverse != nullptr) && (caps != nullptr);
    if (!inputsOk || !outputsOk)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t devId = 0;
    int64_t hwVec = 0;
    int64_t vecCores = 40;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS)
    {
        if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwVec) == ACL_SUCCESS &&
            hwVec > 0)
        {
            vecCores = hwVec;
        }
    }
    BucketPackMaskTiling tiling{};
    uint32_t blockDim = 1U;
    if (!bucket_pack_host_plan::BuildPlan(nrows, ncols, batch, ng, cap, isF16, boundaries, bLen, padValue,
                                          vecCores, tiling, blockDim))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t res = aclrtlaunch_bucket_pack_mask_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream), seqs, offsets, packed, mask, inverse, caps, &tiling);
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

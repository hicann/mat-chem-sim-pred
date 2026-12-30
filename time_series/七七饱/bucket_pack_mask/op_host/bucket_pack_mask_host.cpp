/**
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

extern "C" void bucket_pack_mask_kernel_do(uint32_t blockDim, void* stream, const uint8_t* seqs, const uint8_t* offsets,
                                           const uint8_t* boundaries, uint8_t* packed, uint8_t* mask, uint8_t* inverse,
                                           uint8_t* caps, const uint8_t* tiling);

namespace
{

uint32_t QueryVectorCoreNum()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS || devId < 0)
    {
        return bucket_pack_mask::kDefaultMaxCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS ||
        cores <= 0)
    {
        return bucket_pack_mask::kDefaultMaxCores;
    }
    return static_cast<uint32_t>(cores);
}

}  // namespace

aclError aclnnBucketPackMask(const void* seqs, const void* offsets, const void* boundaries, int64_t batch, int64_t rows,
                             int64_t channels, int64_t groups, int64_t cap, int64_t buckets, bool isHalf,
                             float padValue, void* packed, void* mask, void* inverse, void* caps, aclrtStream stream)
{
    if (offsets == nullptr || boundaries == nullptr || inverse == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (groups > 0 && (seqs == nullptr || packed == nullptr || mask == nullptr || caps == nullptr))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    bucket_pack_mask::BucketPackMaskTilingPlan plan{};
    if (!bucket_pack_mask::PlanBucketPackMask(batch, rows, channels, groups, cap, buckets, isHalf, padValue,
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
    const uint8_t* seqsPtr = reinterpret_cast<const uint8_t*>(seqs != nullptr ? seqs : offsets);
    uint8_t* packedPtr = reinterpret_cast<uint8_t*>(packed != nullptr ? packed : inverse);
    uint8_t* maskPtr = reinterpret_cast<uint8_t*>(mask != nullptr ? mask : inverse);
    uint8_t* capsPtr = reinterpret_cast<uint8_t*>(caps != nullptr ? caps : inverse);
    bucket_pack_mask_kernel_do(plan.blockDim, stream, seqsPtr, reinterpret_cast<const uint8_t*>(offsets),
                               reinterpret_cast<const uint8_t*>(boundaries), packedPtr, maskPtr,
                               reinterpret_cast<uint8_t*>(inverse), capsPtr,
                               reinterpret_cast<const uint8_t*>(tilingDev));
    ret = aclrtSynchronizeStream(stream);
    (void)aclrtFree(tilingDev);
    return ret;
}

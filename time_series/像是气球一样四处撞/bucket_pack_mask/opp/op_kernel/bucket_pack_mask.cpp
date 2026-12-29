/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define BUCKET_PACK_MASK_OPP
#include "bucket_pack_mask_kernel.h"

extern "C" __global__ __aicore__ void bucket_pack_mask(GM_ADDR seqs, GM_ADDR offsets, GM_ADDR boundaries,
                                                       GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    bpm_impl::KernelTiling plan{};
    plan.batch = tilingData.batch;
    plan.rows = tilingData.rows;
    plan.channels = tilingData.channels;
    plan.groups = tilingData.groups;
    plan.cap = tilingData.cap;
    plan.buckets = tilingData.buckets;
    plan.isHalf = tilingData.isHalf;
    plan.padBits = tilingData.padBits;
    plan.pathKey = tilingData.pathKey;
    plan.blockDim = tilingData.blockDim;
    bpm_impl::ExecuteBucketPackMask(seqs, offsets, boundaries, packed, mask, inverse, caps, plan);
}

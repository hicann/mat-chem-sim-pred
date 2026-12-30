/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define PATCH_EMBED_OVERLAP_OPP
#include "patch_embed_overlap_kernel.h"

extern "C" __global__ __aicore__ void patch_embed_overlap(GM_ADDR x, GM_ADDR z, GM_ADDR padMask, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    peo_impl::KernelTiling plan{};
    plan.rows = tilingData.rows;
    plan.length = tilingData.length;
    plan.patchLen = tilingData.patchLen;
    plan.stride = tilingData.stride;
    plan.patches = tilingData.patches;
    plan.padMode = tilingData.padMode;
    plan.pathKey = tilingData.pathKey;
    plan.blockDim = tilingData.blockDim;
    plan.param0 = tilingData.param0;
    plan.param1 = tilingData.param1;
    plan.param2 = tilingData.param2;
    plan.param3 = tilingData.param3;
    plan.param4 = tilingData.param4;
    plan.param5 = tilingData.param5;
    plan.param6 = tilingData.param6;
    plan.reserved = tilingData.reserved;
    peo_impl::ExecutePatchEmbedOverlap(x, z, padMask, plan);
}

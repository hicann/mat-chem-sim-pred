/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define PEO_OPP_BUILD
#include "patch_embed_overlap_kernel.h"

extern "C" __global__ __aicore__ void patch_embed_overlap(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(td, tiling);
    NsPeo::RunGeneralFallbackDevice(
        x, z, pad_mask,
        td.m, td.l, td.p, td.d, td.s,
        td.padLast, td.maskVal, td.stepUnit,
        td.baseB, td.remB, td.maskBaseB, td.maskRemB);
}

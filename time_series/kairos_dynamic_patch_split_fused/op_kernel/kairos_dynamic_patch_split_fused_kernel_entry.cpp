/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kairos_dynamic_patch_split_fused_kernel_impl.h"

extern "C" __global__ __aicore__ void kairos_dynamic_patch_split_fused_kernel(
    GM_ADDR x, GM_ADDR mask, GM_ADDR size, GM_ADDR weights, GM_ADDR indices, GM_ADDR toDivide,
    GM_ADDR xOutput, GM_ADDR maskOutput, GM_ADDR sizeOutput, GM_ADDR weightsOutput, GM_ADDR indicesOutput,
    KairosDynamicPatchSplitFusedTiling tiling)
{
    KairosDynamicPatchSplitFusedKernel kernel;
    kernel.Init(
        x, mask, size, weights, indices, toDivide,
        xOutput, maskOutput, sizeOutput, weightsOutput, indicesOutput, tiling);
    kernel.Process();
}

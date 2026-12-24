/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("kairos_dynamic_patch_split_fused_kernel_impl.h")
#include "kairos_dynamic_patch_split_fused_kernel_impl.h"
#else
#include "../../op_kernel/kairos_dynamic_patch_split_fused_kernel_impl.h"
#endif

extern "C" __global__ __aicore__ void kairos_dynamic_patch_split_fused(
    GM_ADDR x, GM_ADDR mask, GM_ADDR size, GM_ADDR weights, GM_ADDR indices, GM_ADDR toDivide,
    GM_ADDR xOutput, GM_ADDR maskOutput, GM_ADDR sizeOutput, GM_ADDR weightsOutput, GM_ADDR indicesOutput,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    const KairosDynamicPatchSplitFusedTiling params{data.batch, data.input_patches, data.output_patches,
        data.patch_size, data.experts};
    KairosDynamicPatchSplitFusedKernel kernel;
    kernel.Init(x, mask, size, weights, indices, toDivide, xOutput, maskOutput,
        sizeOutput, weightsOutput, indicesOutput, params);
    kernel.Process();
}

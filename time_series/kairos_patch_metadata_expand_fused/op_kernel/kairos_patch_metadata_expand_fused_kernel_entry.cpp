/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kairos_patch_metadata_expand_fused_kernel_impl.h"

extern "C" __global__ __aicore__ void kairos_patch_metadata_expand_fused_kernel(
    GM_ADDR parentMapping,
    GM_ADDR positionMapping,
    GM_ADDR routingLevels,
    GM_ADDR toDivide,
    GM_ADDR outputParent,
    GM_ADDR outputPosition,
    GM_ADDR outputRouting,
    KairosPatchMetadataExpandFusedTiling tiling)
{
    KairosPatchMetadataExpandFusedKernel kernel;
    kernel.Init(
        parentMapping, positionMapping, routingLevels, toDivide,
        outputParent, outputPosition, outputRouting, tiling);
    kernel.Process();
}

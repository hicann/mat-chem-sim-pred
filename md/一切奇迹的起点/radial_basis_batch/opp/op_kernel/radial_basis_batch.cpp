/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define QIJI_RB_OPP_ENTRY
#include "radial_basis_batch_kernel.h"

extern "C" __global__ __aicore__ void radial_basis_batch(
    GM_ADDR d,
    GM_ADDR idx,
    GM_ADDR rbf,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    const qiji_rb_eval::RbKernelArgs args = {
        tilingData.dispatchMode,
        tilingData.totalEdges,
        tilingData.metaWord,
        tilingData.rMin,
        tilingData.rCut,
        tilingData.scaleParam,
        tilingData.cScaleParam
    };
    qiji_rb_eval::RunRbBatchDevice(d, idx, rbf, args);
}

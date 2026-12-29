/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define CG_TENSOR_PRODUCT_OPP
#include "cg_tensor_product_kernel.h"

extern "C" __global__ __aicore__ void cg_tensor_product(GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    cg_impl::KernelTiling plan{};
    plan.rows = tilingData.rows;
    plan.numPaths = tilingData.numPaths;
    plan.wLoDim = tilingData.wLoDim;
    plan.d1 = tilingData.d1;
    plan.d2 = tilingData.d2;
    plan.aCols = tilingData.aCols;
    plan.bCols = tilingData.bCols;
    plan.outWidth = tilingData.outWidth;
    plan.blockDim = tilingData.blockDim;
    cg_impl::ExecuteCgTensorProduct(a, b, w, path, out, plan);
}

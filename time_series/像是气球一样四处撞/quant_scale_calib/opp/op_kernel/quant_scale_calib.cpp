/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define QUANT_SCALE_CALIB_OPP
#include "quant_scale_calib_kernel.h"

extern "C" __global__ __aicore__ void quant_scale_calib(GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    qsc_impl::KernelTiling plan{};
    plan.rows = tilingData.rows;
    plan.cols = tilingData.cols;
    plan.mode = tilingData.mode;
    plan.qmin = tilingData.qmin;
    plan.qmax = tilingData.qmax;
    plan.pctBits = tilingData.pctBits;
    plan.pathKey = tilingData.pathKey;
    plan.blockDim = tilingData.blockDim;
    qsc_impl::ExecuteQuantScaleCalib(x, scale, zp, q, plan);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define SLIDING_WINDOW_GATHER_OPP
#include "sliding_window_gather_kernel.h"

extern "C" __global__ __aicore__ void sliding_window_gather(GM_ADDR x, GM_ADDR out, GM_ADDR index, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    swg_impl::KernelTiling plan{};
    plan.length = tilingData.length;
    plan.channels = tilingData.channels;
    plan.windows = tilingData.windows;
    plan.win = tilingData.win;
    plan.stride = tilingData.stride;
    plan.dilation = tilingData.dilation;
    plan.tileRows = tilingData.tileRows;
    plan.pathKey = tilingData.pathKey;
    plan.blockDim = tilingData.blockDim;
    plan.param0 = tilingData.param0;
    plan.param1 = tilingData.param1;
    plan.param2 = tilingData.param2;
    plan.param3 = tilingData.param3;
    plan.param4 = tilingData.param4;
    plan.param5 = tilingData.param5;
    plan.param6 = tilingData.param6;
    swg_impl::ExecuteSlidingWindowGather(x, out, index, plan);
}

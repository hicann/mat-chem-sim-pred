/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define GEOMETRY_OPP
#include "body_slice_extract_kernel.h"

extern "C" __global__ __aicore__ void body_slice_extract(GM_ADDR x, GM_ADDR starts, GM_ADDR sizes, GM_ADDR steps,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)sizes;
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    bse_impl::KernelTiling plan{};
    plan.batches = tilingData.batches;
    plan.d1 = tilingData.d1;
    plan.d2 = tilingData.d2;
    plan.d3 = tilingData.d3;
    plan.s1 = tilingData.s1;
    plan.s2 = tilingData.s2;
    plan.s3 = tilingData.s3;
    plan.cropFlag = tilingData.cropFlag;
    plan.fillBits32 = tilingData.fillBits32;
    plan.dtypeFlag = tilingData.dtypeFlag;
    plan.pathKey = tilingData.pathKey;
    plan.blockDim = tilingData.blockDim;
    plan.param0 = tilingData.param0;
    plan.param1 = tilingData.param1;
    plan.param2 = tilingData.param2;
    plan.param3 = tilingData.param3;
    bse_impl::ExecuteBodySliceExtract<sizeof(DTYPE_X)>(x, starts, steps, y, plan);
}

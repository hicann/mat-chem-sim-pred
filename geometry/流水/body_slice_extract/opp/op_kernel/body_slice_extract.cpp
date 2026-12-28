/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define BODY_SLICE_EXTRACT_OPP
#include "lib/matmul_intf.h"
#include "body_slice_extract_kernel.h"

extern "C" __global__ __aicore__ void body_slice_extract(
    GM_ADDR x, GM_ADDR starts, GM_ADDR sizes, GM_ADDR steps, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)sizes;
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
    if (TILING_KEY_IS(1))
    {
        body_slice_dispatch::RunMix(x, starts, steps, y, data);
    }
    else if (TILING_KEY_IS(0))
    {
        body_slice_dispatch::RunAiv(x, starts, steps, y, data);
    }
}

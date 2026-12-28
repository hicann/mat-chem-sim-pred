/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define SGEMM_FP16_CUBE_OPP
#include "lib/matmul_intf.h"
#include "sgemm_fp16_cube_kernel.h"

extern "C" __global__ __aicore__ void sgemm_fp16_cube(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(td, tiling);
    const sg_kunit::SgKernelCfg cfg{
        td.batch, td.m, td.n, td.k, td.route, td.trFlags,
        td.param0, td.param1, td.kStep, td.splitPacked
    };
    sg_kunit::ExecuteSgemm(a, b, c, workspace, cfg);
}

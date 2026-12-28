/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kunit_sg_dispatch.h"

#ifndef SGEMM_FP16_CUBE_OPP
#include "../op_host/sgemm_fp16_cube_tiling.h"

extern "C" __global__ __aicore__ void sgemm_fp16_cube_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const __gm__ SgemmFp16CubeTiling* td = reinterpret_cast<const __gm__ SgemmFp16CubeTiling*>(tiling);
    sg_kunit::SgKernelCfg cfg{};
    cfg.batch = td->batch;
    cfg.m = td->m;
    cfg.n = td->n;
    cfg.k = td->k;
    cfg.route = td->route;
    cfg.trFlags = td->trFlags;
    cfg.p0 = td->param0;
    cfg.p1 = td->param1;
    cfg.ks = td->kStep;
    cfg.splitPacked = td->splitPacked;
    sg_kunit::ExecuteSgemm(a, b, c, workspace, cfg);
}
#endif

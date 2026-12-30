/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define RADIAL_BASIS_BATCH_OPP
#include "radial_basis_batch_kernel.h"

extern "C" __global__ __aicore__ void radial_basis_batch(GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    rbb_impl::KernelTiling plan{};
    plan.totalEdges = tilingData.totalEdges;
    plan.nb = tilingData.nb;
    plan.pOrder = tilingData.pOrder;
    plan.isHalf = tilingData.isHalf;
    plan.rcBits = tilingData.rcBits;
    plan.rminBits = tilingData.rminBits;
    plan.c0Bits = tilingData.c0Bits;
    plan.blockDim = tilingData.blockDim;
    rbb_impl::ExecuteRadialBasisBatch(d, idx, rbf, plan);
}

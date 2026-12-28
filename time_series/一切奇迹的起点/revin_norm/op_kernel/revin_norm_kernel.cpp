/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include <cstdint>
#include "kunit_rn_dispatch.h"

#ifndef QIJI_RN_OPP_KERNEL
#include "../op_host/revin_norm_tiling.h"

extern "C" __global__ __aicore__ void revin_norm_kernel(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR std_out, GM_ADDR workspace)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    __gm__ const qiji_rn_host::RnDispatchTiling* cfg =
        reinterpret_cast<__gm__ const qiji_rn_host::RnDispatchTiling*>(workspace);
    uint32_t routeId = cfg->routeId;
    uint32_t batchVal = cfg->batchSize;
    uint32_t seqLen = cfg->seqLen;
    uint32_t chVal = cfg->channels;
    uint32_t affineFlag = cfg->affineFlag;
    float epsVal = cfg->eps;
    uint64_t packLo = cfg->packLo;
    uint64_t packHi = cfg->packHi;
    qiji_rn_dev::DispatchRevinNorm(
        x, gamma, beta, y, mean, std_out,
        routeId, batchVal, seqLen, chVal, affineFlag, epsVal, packLo, packHi);
#else
    (void)x;
    (void)gamma;
    (void)beta;
    (void)y;
    (void)mean;
    (void)std_out;
    (void)workspace;
#endif
}
#endif

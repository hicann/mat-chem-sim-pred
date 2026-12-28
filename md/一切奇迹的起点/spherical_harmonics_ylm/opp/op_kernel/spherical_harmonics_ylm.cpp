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
#define QIJI_SH_OPP_ENTRY
#include "spherical_harmonics_ylm_kernel.h"

extern "C" __global__ __aicore__ void spherical_harmonics_ylm(
    GM_ADDR direction, GM_ADDR ylm, GM_ADDR workspace, GM_ADDR tiling) {
#ifdef KERNEL_TASK_TYPE_DEFAULT
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    qiji_sh_ylm::DispatchShYlmKernel(
        direction,
        ylm,
        tilingData.totalPoints,
        tilingData.chunkPoints,
        tilingData.lmax,
        tilingData.pathKind);
}

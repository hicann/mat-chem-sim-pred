/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mpc_box_projected_rollout_tiling.h"
#include "mpc_box_projected_rollout_impl.h"

extern "C" __global__ __aicore__ void mpc_box_projected_rollout_kernel(
    GM_ADDR x0, GM_ADDR uInit, GM_ADDR A, GM_ADDR BMat, GM_ADDR xRef,
    GM_ADDR qDiag, GM_ADDR rDiag, GM_ADDR uMin, GM_ADDR uMax,
    GM_ADDR uOpt, GM_ADDR u0Cmd,
    MpcBoxProjectedRolloutTiling tiling)
{
    MpcBoxProjectedRolloutKernel kernel;
    kernel.Init(x0, uInit, A, BMat, xRef, qDiag, rDiag, uMin, uMax, uOpt, u0Cmd, tiling);
    kernel.Process();
}

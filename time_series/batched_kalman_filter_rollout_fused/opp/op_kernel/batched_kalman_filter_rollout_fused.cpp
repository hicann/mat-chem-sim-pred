/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define BATCHED_KALMAN_FILTER_ROLLOUT_OPP
#include "batched_kalman_filter_rollout_kernel.h"

extern "C" __global__ __aicore__ void batched_kalman_filter_rollout_fused(
    GM_ADDR z, GM_ADDR u, GM_ADDR x0, GM_ADDR P0,
    GM_ADDR FMat, GM_ADDR BMat, GM_ADDR HMat, GM_ADDR QMat, GM_ADDR RMat,
    GM_ADDR xOut, GM_ADDR POut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    BatchedKalmanFilterRolloutKernel kernel;
    kernel.Init(z, u, x0, P0, FMat, BMat, HMat, QMat, RMat, xOut, POut, data);
    kernel.Process();
}

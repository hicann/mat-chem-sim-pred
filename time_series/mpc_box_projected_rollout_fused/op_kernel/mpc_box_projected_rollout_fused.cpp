/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "mpc_box_projected_rollout_impl.h"

extern "C" __global__ __aicore__ void mpc_box_projected_rollout_fused(
    GM_ADDR x0, GM_ADDR u_init, GM_ADDR a, GM_ADDR b_mat, GM_ADDR x_ref,
    GM_ADDR q_diag, GM_ADDR r_diag, GM_ADDR u_min, GM_ADDR u_max,
    GM_ADDR u_opt, GM_ADDR u0_cmd, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    MpcBoxProjectedRolloutKernel kernel;
    kernel.Init(x0, u_init, a, b_mat, x_ref, q_diag, r_diag, u_min, u_max, u_opt, u0_cmd, data);
    kernel.Process();
}

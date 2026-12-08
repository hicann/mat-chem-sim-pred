/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_rollout_kernel.h"

extern "C" __global__ __aicore__ void pid_sopdt_batch_rollout_score_local_kernel(
    GM_ADDR a1, GM_ADDR a2, GM_ADDR b, GM_ADDR delay, GM_ADDR y0, GM_ADDR sp, GM_ADDR kp, GM_ADDR ki, GM_ADDR kd,
    GM_ADDR partial_result, GM_ADDR partial_idx, GM_ADDR tiling)
{
    (void)partial_idx;
    pid_rollout::RunLocalRollout<pid_rollout::PlantModel::SecondOrder>(
        a1, a2, b, delay, y0, sp, kp, ki, kd, partial_result, tiling);
}

extern "C" __global__ __aicore__ void pid_sopdt_batch_rollout_score_final_kernel(
    GM_ADDR kp, GM_ADDR ki, GM_ADDR kd, GM_ADDR metrics, GM_ADDR best_result, GM_ADDR best_idx, GM_ADDR tiling)
{
    pid_rollout::RunFinalRollout(kp, ki, kd, metrics, best_result, best_idx, tiling);
}

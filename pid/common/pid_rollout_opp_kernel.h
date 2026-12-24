/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "pid_rollout_kernel.h"

namespace pid_rollout {
template <PlantModel model>
__aicore__ inline void RunOppRollout(
    GM_ADDR a1, GM_ADDR a2, GM_ADDR b, GM_ADDR delay, GM_ADDR y0, GM_ADDR sp, GM_ADDR kp, GM_ADDR ki, GM_ADDR kd,
    GM_ADDR best_result, GM_ADDR best_idx, GM_ADDR workspace, GM_ADDR tiling)
{
    if ASCEND_IS_AIC { return; }
    static_assert(sizeof(LocalTilingData) == 56 && sizeof(FinalTilingData) == 16, "Check OPP tiling layout");
    GM_ADDR metrics = GetUserWorkspace(workspace);
    RunLocalRollout<model>(a1, a2, b, delay, y0, sp, kp, ki, kd, metrics, tiling);
    // Both phases own the same disjoint range of complete rows. Wait for this
    // core's five DMA planes before reading scores; no cross-core reduction.
    pipe_barrier(PIPE_ALL);
    RunFinalRollout(kp, ki, kd, metrics, best_result, best_idx, tiling + 64U);
}
}  // namespace pid_rollout

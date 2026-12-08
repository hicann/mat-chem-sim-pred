/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pid_sopdt_batch_rollout_score_host.h"

#include "../../common/pid_rollout_host_impl.h"

extern "C" uint32_t aclrtlaunch_pid_sopdt_batch_rollout_score_local_kernel(
    uint32_t blockDim, aclrtStream stream, void* a1, void* a2, void* b, void* delay, void* y0, void* sp, void* kp,
    void* ki, void* kd, void* partial_result, void* partial_idx, void* tiling);

extern "C" uint32_t aclrtlaunch_pid_sopdt_batch_rollout_score_final_kernel(
    uint32_t blockDim, aclrtStream stream, void* kp, void* ki, void* kd, void* metrics, void* best_result,
    void* best_idx, void* tiling);

extern "C" int32_t aclnnPidSopdtBatchRolloutScore(
    void* a1, void* a2, void* b, void* delay, void* y0, void* sp, void* kp, void* ki, void* kd, void* best_result,
    void* best_idx, int64_t batch, int64_t candidates, int64_t sim_steps, int64_t candidate_tile,
    float sample_interval, float settle_band, float overshoot_weight, float settling_weight, float control_weight,
    void* workspace, uint64_t workspace_size, void* stream)
{
    if (a1 == nullptr || a2 == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    return pid_rollout::RunRollout(
        {batch, candidates, sim_steps, candidate_tile},
        {sample_interval, settle_band, overshoot_weight, settling_weight, control_weight},
        {workspace, workspace_size, reinterpret_cast<aclrtStream>(stream)},
        {b, delay, y0, sp, kp, ki, kd, best_result, best_idx},
        aclrtlaunch_pid_sopdt_batch_rollout_score_local_kernel, aclrtlaunch_pid_sopdt_batch_rollout_score_final_kernel, a1, a2);
}

extern "C" uint64_t aclnnPidSopdtBatchRolloutScoreGetWorkspaceSize(
    int64_t batch, int64_t candidates, int64_t sim_steps, int64_t candidate_tile)
{
    (void)sim_steps;
    return pid_rollout::GetWorkspaceSize(batch, candidates, candidate_tile);
}

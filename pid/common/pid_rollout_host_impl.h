/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_ROLLOUT_HOST_IMPL_H
#define PID_ROLLOUT_HOST_IMPL_H

#include <algorithm>

#include "acl/acl.h"
#include "pid_rollout_tiling.h"

namespace pid_rollout {

struct RolloutShape {
    int64_t batch;
    int64_t candidates;
    int64_t steps;
    int64_t candidate_tile;
};

struct RolloutWeights {
    float sample_interval;
    float settle_band;
    float overshoot;
    float settling;
    float control;
};

struct RolloutBuffers {
    void* b;
    void* delay;
    void* y0;
    void* sp;
    void* kp;
    void* ki;
    void* kd;
    void* best_result;
    void* best_idx;

    bool IsValid() const
    {
        return b != nullptr && delay != nullptr && y0 != nullptr && sp != nullptr && kp != nullptr &&
               ki != nullptr && kd != nullptr && best_result != nullptr && best_idx != nullptr;
    }
};

struct RolloutExecution {
    void* workspace;
    uint64_t workspace_size;
    aclrtStream stream;
};

inline uint32_t ComputeCoreNum(int64_t batch)
{
    constexpr uint32_t kStableCoreNum = 24U;
    const uint32_t task_units = static_cast<uint32_t>(batch);
    return task_units > kStableCoreNum ? kStableCoreNum : (task_units == 0U ? 1U : task_units);
}

inline uint64_t ComputeTileCount(int64_t candidates, int64_t candidate_tile)
{
    if (candidates <= 0 || candidate_tile <= 0) {
        return 0U;
    }
    const uint64_t tile = static_cast<uint64_t>(std::min<int64_t>(candidate_tile, candidates));
    return (static_cast<uint64_t>(candidates) + tile - 1U) / tile;
}

inline int64_t ResolveCandidateTile(int64_t candidates, int64_t candidate_tile)
{
    if (candidate_tile > 0) {
        return candidate_tile;
    }
    return std::min<int64_t>(candidates, kLane);
}

inline uint64_t ComputeTilingStride()
{
    return AlignUp(std::max<uint64_t>(sizeof(LocalTilingData), sizeof(FinalTilingData)), 32U);
}

inline uint64_t MetricsBytes(int64_t batch, int64_t candidates)
{
    const auto elements = static_cast<uint64_t>(batch) * static_cast<uint64_t>(candidates);
    return AlignUp(kMetricPlanes * AlignUp(elements, 8U) * sizeof(float), 32U);
}

inline uint64_t GetWorkspaceSize(int64_t batch, int64_t candidates, int64_t candidate_tile)
{
    if (batch <= 0 || candidates <= 0) {
        return 0U;
    }
    const uint64_t tiles = ComputeTileCount(candidates, ResolveCandidateTile(candidates, candidate_tile));
    return MetricsBytes(batch, candidates) + (tiles + 1U) * ComputeTilingStride();
}

template <typename T, typename Launch>
int32_t CopyTilingAndLaunch(const T& tiling, void* tiling_device, const Launch& launch, void* metrics)
{
    const auto ret = aclrtMemcpy(tiling_device, sizeof(T), &tiling, sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    return static_cast<int32_t>(launch(tiling.core_num, metrics, tiling_device));
}

template <typename Launch>
int32_t LaunchTiles(const RolloutShape& shape, const RolloutWeights& weights, uint32_t core_num,
                    uint64_t tile_count, uint8_t* tiling_base, void* metrics, const Launch& launch)
{
    const uint64_t stride = ComputeTilingStride();
    for (uint64_t tile = 0U; tile < tile_count; ++tile) {
        const uint64_t candidate_start = tile * static_cast<uint64_t>(shape.candidate_tile);
        const uint64_t remaining = static_cast<uint64_t>(shape.candidates) - candidate_start;
        const uint64_t candidate_count = std::min<uint64_t>(shape.candidate_tile, remaining);
        const LocalTilingData tiling{
            static_cast<uint32_t>(shape.batch), static_cast<uint32_t>(shape.candidates),
            static_cast<uint32_t>(shape.steps), static_cast<uint32_t>(candidate_start),
            static_cast<uint32_t>(candidate_count), static_cast<uint32_t>(tile),
            static_cast<uint32_t>(tile_count), core_num, 0U, weights.sample_interval, weights.settle_band,
            weights.overshoot, weights.settling, weights.control};
        const auto ret = CopyTilingAndLaunch(tiling, tiling_base + tile * stride, launch, metrics);
        if (ret != ACL_SUCCESS) {
            return ret;
        }
    }
    return ACL_SUCCESS;
}

template <typename LocalLaunch, typename FinalLaunch, typename... Coefficients>
int32_t RunRollout(RolloutShape shape, const RolloutWeights& weights, const RolloutExecution& execution,
                   const RolloutBuffers& buffers, LocalLaunch local_kernel, FinalLaunch final_kernel,
                   Coefficients... coefficients)
{
    if (!buffers.IsValid() || execution.workspace == nullptr || execution.stream == nullptr || shape.batch <= 0 ||
        shape.candidates <= 0 || shape.steps <= 0 ||
        execution.workspace_size < GetWorkspaceSize(shape.batch, shape.candidates, shape.candidate_tile)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    shape.candidate_tile = ResolveCandidateTile(shape.candidates, shape.candidate_tile);
    const uint64_t tile_count = ComputeTileCount(shape.candidates, shape.candidate_tile);
    auto* metrics = static_cast<uint8_t*>(execution.workspace);
    uint8_t* tiling_base = metrics + MetricsBytes(shape.batch, shape.candidates);
    const uint32_t core_num = ComputeCoreNum(shape.batch);
    const auto launch_local = [&](uint32_t cores, void* result, void* tiling) {
        return local_kernel(cores, execution.stream, coefficients..., buffers.b, buffers.delay, buffers.y0,
                            buffers.sp, buffers.kp, buffers.ki, buffers.kd, result, result, tiling);
    };
    const auto ret = LaunchTiles(shape, weights, core_num, tile_count, tiling_base, metrics, launch_local);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    const FinalTilingData tiling{static_cast<uint32_t>(shape.batch), static_cast<uint32_t>(shape.candidates),
                                core_num, 0U};
    const auto launch_final = [&](uint32_t cores, void* result, void* device_tiling) {
        return final_kernel(cores, execution.stream, buffers.kp, buffers.ki, buffers.kd, result,
                            buffers.best_result, buffers.best_idx, device_tiling);
    };
    return CopyTilingAndLaunch(tiling, tiling_base + tile_count * ComputeTilingStride(), launch_final, metrics);
}

}  // namespace pid_rollout

#endif  // PID_ROLLOUT_HOST_IMPL_H

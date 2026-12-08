/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_ROLLOUT_TILING_H
#define PID_ROLLOUT_TILING_H

#include <cstdint>

namespace pid_rollout {

struct LocalTilingData {
    uint32_t batch;
    uint32_t candidates;
    uint32_t sim_steps;
    uint32_t candidate_start;
    uint32_t candidate_count;
    uint32_t tile_index;
    uint32_t tile_count;
    uint32_t core_num;
    uint32_t reserved;
    float sample_interval;
    float settle_band;
    float overshoot_weight;
    float settling_weight;
    float control_weight;
};

struct FinalTilingData {
    uint32_t batch;
    uint32_t candidates;
    uint32_t core_num;
    uint32_t reserved;
};

constexpr uint32_t kLane = 768U;
constexpr uint32_t kMetricPlanes = 5U;

inline constexpr uint64_t AlignUp(uint64_t value, uint64_t align)
{
    // CWE-369 fix: an unspecified alignment needs no padding.
    if (align == 0U) {
        return value;
    }
    return ((value + align - 1U) / align) * align;
}

}  // namespace pid_rollout

#endif  // PID_ROLLOUT_TILING_H

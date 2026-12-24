/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_scalar_kernel.h"
#include "../../common/pid_scalar_tiling.h"

using namespace AscendC;
using namespace pid_scalar;

namespace {

constexpr uint32_t kFeatureCount = 12U;

struct StepResponse {
    float target;
    float initial;
    float final_value;
    float abs_delta;
    float direction;
    float band;
};

struct StepScan {
    float peak;
    float trough;
    float peak_time = 0.0f;
    float rise10_time = 0.0f;
    float rise90_time = 0.0f;
    float last_time = 0.0f;
    bool found10 = false;
    bool found90 = false;
    float settling_time = 0.0f;
    float iae = 0.0f;
    float ise = 0.0f;
};

__aicore__ inline StepScan ScanResponse(
    GlobalTensor<float>& pv_gm, GlobalTensor<float>& sp_gm, uint64_t pv_base, uint64_t sp_base,
    uint32_t sample_count, float sample_interval, const StepResponse& response)
{
    StepScan state{response.initial, response.initial};
    float time_value = 0.0f;

    for (uint32_t i = 0; i < sample_count; ++i) {
        const float pv_value = pv_gm.GetValue(pv_base + i);
        const float sp_value = sp_gm.GetValue(sp_base + i);
        if (pv_value > state.peak) {
            state.peak = pv_value;
            state.peak_time = time_value;
        }
        state.trough = MinF(state.trough, pv_value);

        const float normalized = response.direction * (pv_value - response.initial) / response.abs_delta;
        if (!state.found10 && normalized >= 0.1f) {
            state.rise10_time = time_value;
            state.found10 = true;
        }
        if (!state.found90 && normalized >= 0.9f) {
            state.rise90_time = time_value;
            state.found90 = true;
        }

        const float error = AbsF(sp_value - pv_value);
        state.iae += error * sample_interval;
        state.ise += error * error * sample_interval;
        if (error > response.band) {
            state.settling_time = time_value + sample_interval;
        }
        state.last_time = time_value;
        time_value += sample_interval;
    }
    return state;
}

__aicore__ inline void StoreFeatures(
    GlobalTensor<float>& features_gm, uint32_t task, const StepResponse& response, StepScan& state)
{
    if (!state.found10) {
        state.rise10_time = state.last_time;
    }
    if (!state.found90) {
        state.rise90_time = state.last_time;
    }
    const float rise_time = state.rise90_time >= state.rise10_time ? state.rise90_time - state.rise10_time : 0.0f;
    const float overshoot = MaxF(response.direction * (state.peak - response.target), 0.0f) / response.abs_delta;
    const float undershoot = MaxF(response.direction * (response.target - state.trough), 0.0f) / response.abs_delta;
    const uint64_t out_base = static_cast<uint64_t>(task) * kFeatureCount;

    features_gm.SetValue(out_base + 0U, response.initial);
    features_gm.SetValue(out_base + 1U, response.final_value);
    features_gm.SetValue(out_base + 2U, AbsF(response.target - response.final_value));
    features_gm.SetValue(out_base + 3U, state.peak);
    features_gm.SetValue(out_base + 4U, state.trough);
    features_gm.SetValue(out_base + 5U, overshoot);
    features_gm.SetValue(out_base + 6U, undershoot);
    features_gm.SetValue(out_base + 7U, rise_time);
    features_gm.SetValue(out_base + 8U, state.peak_time);
    features_gm.SetValue(out_base + 9U, state.settling_time);
    features_gm.SetValue(out_base + 10U, state.iae);
    features_gm.SetValue(out_base + 11U, state.ise);
}

}  // namespace

#ifdef PID_OPP
__aicore__ inline void pid_step_response_features_kernel(
#else
extern "C" __global__ __aicore__ void pid_step_response_features_kernel(
#endif
    GM_ADDR pv_candidates, GM_ADDR sp, GM_ADDR features, GM_ADDR tiling)
{
    const __gm__ StepResponseFeaturesTilingData* tiling_data =
        reinterpret_cast<const __gm__ StepResponseFeaturesTilingData*>(tiling);
    const uint32_t batch = tiling_data->batch;
    const uint32_t candidates = tiling_data->candidates;
    const uint32_t sample_count = tiling_data->sample_count;
    const uint32_t total_tasks = tiling_data->total_tasks;
    const uint32_t core_num = tiling_data->core_num;
    const float sample_interval = tiling_data->sample_interval;
    const float settle_band_ratio = tiling_data->settle_band_ratio;

    if (batch == 0U || candidates == 0U || sample_count <= 1U || total_tasks == 0U || core_num == 0U ||
        !(sample_interval > 0.0f) || (sample_interval - sample_interval != 0.0f) ||
        !(settle_band_ratio >= 0.0f) || (settle_band_ratio - settle_band_ratio != 0.0f)) {
        return;
    }

    auto pv_gm = BindGlobal<float>(pv_candidates);
    auto sp_gm = BindGlobal<float>(sp);
    auto features_gm = BindGlobal<float>(features);

    const TaskRange range = DistributeTasks(total_tasks, core_num);
    for (uint32_t task = range.begin; task < range.end; ++task) {
        const uint32_t loop = task / candidates;
        const uint64_t pv_base = static_cast<uint64_t>(task) * sample_count;
        const uint64_t sp_base = static_cast<uint64_t>(loop) * sample_count;

        const float target = sp_gm.GetValue(sp_base + sample_count - 1U);
        const float initial = pv_gm.GetValue(pv_base);
        const float final_value = pv_gm.GetValue(pv_base + sample_count - 1U);
        const float delta = target - initial;
        const float abs_delta = MaxF(AbsF(delta), kEpsilon);
        const float direction = delta >= 0.0f ? 1.0f : -1.0f;
        const float band = MaxF(abs_delta * settle_band_ratio, 1.0e-4f);
        const StepResponse response{target, initial, final_value, abs_delta, direction, band};
        auto state = ScanResponse(pv_gm, sp_gm, pv_base, sp_base, sample_count, sample_interval, response);
        StoreFeatures(features_gm, task, response, state);
    }
}

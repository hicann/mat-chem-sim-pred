/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/pid_capability_kernel.h"
#include "../../common/pid_scalar_tiling.h"

using namespace AscendC;
using namespace pid_scalar;

namespace {

constexpr uint32_t kMetricCount = 13U;

__aicore__ inline void ComputeMetrics(
    GlobalTensor<float>& values_gm, GlobalTensor<float>& metrics_gm,
    uint32_t loop, uint32_t sample_count, float lower, float upper)
{
    RunningMoments moments;
    float out_count = 0.0f;
    const uint64_t base = static_cast<uint64_t>(loop) * sample_count;
    float min_value = values_gm.GetValue(base);
    float max_value = min_value;

    for (uint32_t i = 0; i < sample_count; ++i) {
        const float value = values_gm.GetValue(base + i);
        moments.Add(value);
        min_value = MinF(min_value, value);
        max_value = MaxF(max_value, value);
        if (value < lower || value > upper) {
            out_count += 1.0f;
        }
    }

    const auto capability = CalculateCapability(moments, sample_count, lower, upper);
    const float spec_width = upper - lower;
    const uint64_t out_base = static_cast<uint64_t>(loop) * kMetricCount;

    metrics_gm.SetValue(out_base + 0U, moments.mean);
    metrics_gm.SetValue(out_base + 1U, capability.std_sample);
    metrics_gm.SetValue(out_base + 2U, capability.std_population);
    metrics_gm.SetValue(out_base + 3U, spec_width / (2.0f * capability.denom_sample));
    metrics_gm.SetValue(out_base + 4U, capability.cpu);
    metrics_gm.SetValue(out_base + 5U, capability.cpl);
    metrics_gm.SetValue(out_base + 6U, MinF(capability.cpu, capability.cpl));
    metrics_gm.SetValue(out_base + 7U, spec_width / (2.0f * capability.denom_population));
    metrics_gm.SetValue(out_base + 8U, MinF(capability.ppu, capability.ppl));
    metrics_gm.SetValue(out_base + 9U, out_count / moments.n);
    metrics_gm.SetValue(out_base + 10U, out_count);
    metrics_gm.SetValue(out_base + 11U, min_value);
    metrics_gm.SetValue(out_base + 12U, max_value);
}

}  // namespace

#ifdef PID_OPP
__aicore__ inline void pid_process_capability_metrics_kernel(
#else
extern "C" __global__ __aicore__ void pid_process_capability_metrics_kernel(
#endif
    GM_ADDR values, GM_ADDR lsl, GM_ADDR usl, GM_ADDR metrics, GM_ADDR tiling)
{
    const __gm__ ProcessCapabilityTilingData* tiling_data =
        reinterpret_cast<const __gm__ ProcessCapabilityTilingData*>(tiling);
    const uint32_t batch = tiling_data->batch;
    const uint32_t sample_count = tiling_data->sample_count;
    const uint32_t core_num = tiling_data->core_num;

    if (batch == 0U || sample_count == 0U || core_num == 0U) {
        return;
    }

    auto values_gm = BindGlobal<float>(values);
    auto lsl_gm = BindGlobal<float>(lsl);
    auto usl_gm = BindGlobal<float>(usl);
    auto metrics_gm = BindGlobal<float>(metrics);

    const TaskRange range = DistributeTasks(batch, core_num);
    for (uint32_t loop = range.begin; loop < range.end; ++loop) {
        ComputeMetrics(values_gm, metrics_gm, loop, sample_count, lsl_gm.GetValue(loop), usl_gm.GetValue(loop));
    }
}

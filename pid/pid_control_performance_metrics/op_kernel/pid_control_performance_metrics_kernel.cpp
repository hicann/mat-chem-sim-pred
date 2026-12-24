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

constexpr uint32_t kMetricCount = 20U;

struct ControlScan {
    RunningMoments moments;
    float out_count = 0.0f;
    float abs_error_sum = 0.0f;
    float ise = 0.0f;
    float itae = 0.0f;
    float max_abs_error = 0.0f;
    float max_positive = 0.0f;
    float max_negative = 0.0f;
    float last_unsettled_time = 0.0f;
};

struct ControlLimits {
    float lower;
    float upper;
    float sample_interval;
    float settle_band;
};

__aicore__ inline ControlScan ScanMetrics(
    GlobalTensor<float>& pv_gm, GlobalTensor<float>& sp_gm, uint64_t base, uint32_t sample_count,
    const ControlLimits& limits)
{
    ControlScan stats;
    float time_value = 0.0f;

    for (uint32_t i = 0; i < sample_count; ++i) {
        const uint64_t offset = base + i;
        const float pv_value = pv_gm.GetValue(offset);
        const float sp_value = sp_gm.GetValue(offset);
        stats.moments.Add(pv_value);

        const float error = sp_value - pv_value;
        const float abs_error = AbsF(error);
        stats.abs_error_sum += abs_error;
        stats.ise += error * error * limits.sample_interval;
        stats.itae += time_value * abs_error * limits.sample_interval;
        stats.max_abs_error = MaxF(stats.max_abs_error, abs_error);
        stats.max_positive = MaxF(stats.max_positive, pv_value - sp_value);
        stats.max_negative = MaxF(stats.max_negative, sp_value - pv_value);
        if (abs_error > limits.settle_band) {
            stats.last_unsettled_time = time_value + limits.sample_interval;
        }
        if (pv_value < limits.lower || pv_value > limits.upper) {
            stats.out_count += 1.0f;
        }
        time_value += limits.sample_interval;
    }
    return stats;
}

__aicore__ inline void StoreMetrics(
    GlobalTensor<float>& metrics_gm, uint32_t loop, uint32_t sample_count, const ControlScan& stats,
    const ControlLimits& limits, float mv_variance, float final_error)
{
    float spec_width = MaxF(limits.upper - limits.lower, kEpsilon);
    // CWE-369 fix: enforce the epsilon floor before dividing by the specification width.
    if (spec_width == 0.0f) {
        spec_width = kEpsilon;
    }
    const auto capability = CalculateCapability(stats.moments, sample_count, limits.lower, limits.upper);
    const float harris = MinF(1.0f, MaxF(0.0f, mv_variance / MaxF(capability.var_population, kEpsilon)));
    const uint64_t out_base = static_cast<uint64_t>(loop) * kMetricCount;

    metrics_gm.SetValue(out_base + 0U, stats.moments.mean);
    metrics_gm.SetValue(out_base + 1U, capability.std_sample);
    metrics_gm.SetValue(out_base + 2U, capability.std_population);
    metrics_gm.SetValue(out_base + 3U, spec_width / (2.0f * capability.denom_sample));
    metrics_gm.SetValue(out_base + 4U, MinF(capability.cpu, capability.cpl));
    metrics_gm.SetValue(out_base + 5U, spec_width / (2.0f * capability.denom_population));
    metrics_gm.SetValue(out_base + 6U, MinF(capability.ppu, capability.ppl));
    metrics_gm.SetValue(out_base + 7U, harris);
    metrics_gm.SetValue(out_base + 8U, stats.abs_error_sum * limits.sample_interval);
    metrics_gm.SetValue(out_base + 9U, stats.ise);
    metrics_gm.SetValue(out_base + 10U, stats.itae);
    metrics_gm.SetValue(out_base + 11U, stats.abs_error_sum / stats.moments.n);
    metrics_gm.SetValue(out_base + 12U, SqrtNewton(stats.ise / MaxF(stats.moments.n * limits.sample_interval, kEpsilon)));
    metrics_gm.SetValue(out_base + 13U, stats.max_abs_error);
    metrics_gm.SetValue(out_base + 14U, stats.out_count / stats.moments.n);
    metrics_gm.SetValue(out_base + 15U, stats.out_count);
    metrics_gm.SetValue(out_base + 16U, MaxF(stats.max_positive, 0.0f) / spec_width);
    metrics_gm.SetValue(out_base + 17U, MaxF(stats.max_negative, 0.0f) / spec_width);
    metrics_gm.SetValue(out_base + 18U, stats.last_unsettled_time);
    metrics_gm.SetValue(out_base + 19U, final_error);
}

}  // namespace

#ifdef PID_OPP
__aicore__ inline void pid_control_performance_metrics_kernel(
#else
extern "C" __global__ __aicore__ void pid_control_performance_metrics_kernel(
#endif
    GM_ADDR pv, GM_ADDR sp, GM_ADDR lsl, GM_ADDR usl, GM_ADDR mv_variance, GM_ADDR metrics, GM_ADDR tiling)
{
    const __gm__ ControlPerformanceTilingData* tiling_data =
        reinterpret_cast<const __gm__ ControlPerformanceTilingData*>(tiling);
    const uint32_t batch = tiling_data->batch;
    const uint32_t sample_count = tiling_data->sample_count;
    const uint32_t core_num = tiling_data->core_num;
    const float sample_interval = tiling_data->sample_interval;
    const float settle_band = tiling_data->settle_band;

    if (batch == 0U || sample_count == 0U || core_num == 0U) {
        return;
    }

    auto pv_gm = BindGlobal<float>(pv);
    auto sp_gm = BindGlobal<float>(sp);
    auto lsl_gm = BindGlobal<float>(lsl);
    auto usl_gm = BindGlobal<float>(usl);
    auto mv_variance_gm = BindGlobal<float>(mv_variance);
    auto metrics_gm = BindGlobal<float>(metrics);

    const TaskRange range = DistributeTasks(batch, core_num);
    for (uint32_t loop = range.begin; loop < range.end; ++loop) {
        const ControlLimits limits{lsl_gm.GetValue(loop), usl_gm.GetValue(loop), sample_interval, settle_band};
        const uint64_t base = static_cast<uint64_t>(loop) * sample_count;
        const auto stats = ScanMetrics(pv_gm, sp_gm, base, sample_count, limits);
        const uint64_t last = base + sample_count - 1U;
        const float final_error = AbsF(sp_gm.GetValue(last) - pv_gm.GetValue(last));
        StoreMetrics(metrics_gm, loop, sample_count, stats, limits, mv_variance_gm.GetValue(loop), final_error);
    }
}

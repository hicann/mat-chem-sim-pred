/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_RESIDUAL_KERNEL_H_
#define PID_RESIDUAL_KERNEL_H_

#include "pid_scalar_kernel.h"

namespace pid_scalar {

using AscendC::GlobalTensor;

constexpr uint32_t kResidualMetricCount = 8U;

struct ResidualMeans {
    float n;
    float actual;
    float residual;
};

struct ResidualEnergy {
    float residual_center;
    float actual;
    float sse;
    float abs_sum;
    float max_abs;
    float diff_sum;
};

__aicore__ inline ResidualMeans ComputeResidualMeans(
    GlobalTensor<float>& actual_gm, GlobalTensor<float>& predicted_gm, uint64_t base, uint32_t sample_count)
{
    float actual_sum = 0.0f;
    float residual_sum = 0.0f;
    float n = 0.0f;
    for (uint32_t i = 0; i < sample_count; ++i) {
        const float actual_value = actual_gm.GetValue(base + i);
        const float predicted_value = predicted_gm.GetValue(base + i);
        n += 1.0f;
        actual_sum += actual_value;
        residual_sum += actual_value - predicted_value;
    }

    const float actual_mean = actual_sum / n;
    const float residual_mean = residual_sum / n;
    return {n, actual_mean, residual_mean};
}

__aicore__ inline ResidualEnergy ComputeResidualEnergy(
    GlobalTensor<float>& actual_gm, GlobalTensor<float>& predicted_gm, uint64_t base, uint32_t sample_count,
    const ResidualMeans& means)
{
    const float actual_mean = means.actual;
    const float residual_mean = means.residual;
    float residual_center_energy = 0.0f;
    float actual_energy = 0.0f;
    float sse = 0.0f;
    float abs_sum = 0.0f;
    float max_abs = 0.0f;
    float diff_sum = 0.0f;
    float previous_residual = 0.0f;

    for (uint32_t i = 0; i < sample_count; ++i) {
        const float actual_value = actual_gm.GetValue(base + i);
        const float predicted_value = predicted_gm.GetValue(base + i);
        const float residual = actual_value - predicted_value;
        const float centered_residual = residual - residual_mean;
        const float centered_actual = actual_value - actual_mean;
        const float abs_residual = AbsF(residual);
        residual_center_energy += centered_residual * centered_residual;
        actual_energy += centered_actual * centered_actual;
        sse += residual * residual;
        abs_sum += abs_residual;
        max_abs = MaxF(max_abs, abs_residual);
        if (i > 0U) {
            const float diff = residual - previous_residual;
            diff_sum += diff * diff;
        }
        previous_residual = residual;
    }
    return {residual_center_energy, actual_energy, sse, abs_sum, max_abs, diff_sum};
}

__aicore__ inline float ComputeAutocorrelation(
    GlobalTensor<float>& actual_gm, GlobalTensor<float>& predicted_gm, uint64_t base, uint32_t sample_count,
    uint32_t max_lag, GlobalTensor<float>& autocorr_gm, uint64_t autocorr_base,
    const ResidualMeans& means, float residual_center_energy)
{
    const float n = means.n;
    const float residual_mean = means.residual;
    float ljung_box_q = 0.0f;
    for (uint32_t lag = 1U; lag <= max_lag; ++lag) {
        float numerator = 0.0f;
        float lag_count = 0.0f;
        for (uint32_t i = lag; i < sample_count; ++i) {
            const float residual_lhs = actual_gm.GetValue(base + i) - predicted_gm.GetValue(base + i);
            const float residual_rhs = actual_gm.GetValue(base + i - lag) - predicted_gm.GetValue(base + i - lag);
            lag_count += 1.0f;
            numerator += (residual_lhs - residual_mean) * (residual_rhs - residual_mean);
        }
        const float value = numerator / MaxF(residual_center_energy, kEpsilon);
        autocorr_gm.SetValue(autocorr_base + lag - 1U, value);
        ljung_box_q += value * value / MaxF(lag_count, 1.0f);
    }
    ljung_box_q *= n * (n + 2.0f);
    return ljung_box_q;
}

__aicore__ inline void StoreResidualMetrics(
    GlobalTensor<float>& metrics_gm, uint64_t out_base, const ResidualMeans& means,
    const ResidualEnergy& energy, float ljung_box_q)
{
    const float n = means.n;
    const float sse = energy.sse;
    const float rmse = SqrtNewton(sse / n);
    const float actual_norm = SqrtNewton(MaxF(energy.actual, kEpsilon));
    const float residual_norm = SqrtNewton(sse);
    // CWE-369 fix: enforce a nonzero divisor even if the norm is zero.
    const float residual_ratio = actual_norm == 0.0f ? residual_norm / kEpsilon : residual_norm / actual_norm;
    const float fit_percent = 100.0f * (1.0f - residual_ratio);
    const float durbin_watson = energy.diff_sum / MaxF(sse, kEpsilon);
    metrics_gm.SetValue(out_base + 0U, means.residual);
    metrics_gm.SetValue(out_base + 1U, SqrtNewton(energy.residual_center / MaxF(n - 1.0f, 1.0f)));
    metrics_gm.SetValue(out_base + 2U, energy.abs_sum / n);
    metrics_gm.SetValue(out_base + 3U, rmse);
    metrics_gm.SetValue(out_base + 4U, energy.max_abs);
    metrics_gm.SetValue(out_base + 5U, fit_percent);
    metrics_gm.SetValue(out_base + 6U, durbin_watson);
    metrics_gm.SetValue(out_base + 7U, ljung_box_q);
}

class ResidualDiagnostics {
public:
    __aicore__ inline ResidualDiagnostics() {}

    __aicore__ inline void Init(GM_ADDR actual, GM_ADDR predicted, GM_ADDR metrics, GM_ADDR autocorr)
    {
        actual_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(actual));
        predicted_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(predicted));
        metrics_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(metrics));
        autocorr_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(autocorr));
    }

    __aicore__ inline void Compute(uint64_t base, uint32_t sample_count, uint32_t max_lag, uint32_t task)
    {
        const auto means = ComputeResidualMeans(actual_gm, predicted_gm, base, sample_count);
        const auto energy = ComputeResidualEnergy(actual_gm, predicted_gm, base, sample_count, means);
        const uint64_t autocorr_base = static_cast<uint64_t>(task) * max_lag;
        const float ljung_box_q = ComputeAutocorrelation(
            actual_gm, predicted_gm, base, sample_count, max_lag, autocorr_gm, autocorr_base, means,
            energy.residual_center);
        StoreResidualMetrics(metrics_gm, static_cast<uint64_t>(task) * kResidualMetricCount, means, energy, ljung_box_q);
    }

private:
    GlobalTensor<float> actual_gm;
    GlobalTensor<float> predicted_gm;
    GlobalTensor<float> metrics_gm;
    GlobalTensor<float> autocorr_gm;
};

}  // namespace pid_scalar

#endif  // PID_RESIDUAL_KERNEL_H_

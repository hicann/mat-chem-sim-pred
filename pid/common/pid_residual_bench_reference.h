/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_COMMON_PID_RESIDUAL_BENCH_REFERENCE_H
#define PID_COMMON_PID_RESIDUAL_BENCH_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pid_bench {

inline void MakeResidualInputs(
    int64_t batch, int64_t sample_count, std::vector<float>& actual_values, std::vector<float>& predicted_values)
{
    actual_values.assign(static_cast<size_t>(batch * sample_count), 0.0f);
    predicted_values.assign(static_cast<size_t>(batch * sample_count), 0.0f);
    for (int64_t b = 0; b < batch; ++b) {
        const float bias = -0.08f + 0.16f * static_cast<float>(b) / static_cast<float>(std::max<int64_t>(1, batch - 1));
        for (int64_t i = 0; i < sample_count; ++i) {
            const float phase = static_cast<float>((i * 17 + b * 13) % 4096) / 4096.0f;
            const float actual = 50.0f + 2.0f * std::sin(6.283185307179586f * phase) +
                                 0.35f * std::cos(18.84955592153876f * phase + static_cast<float>(b) * 0.017f);
            const float residual = bias +
                                   0.08f * std::sin(6.283185307179586f *
                                                     (phase * (2.0f + static_cast<float>(b % 5) * 0.04f) +
                                                      static_cast<float>(b) * 0.011f));
            const size_t offset = static_cast<size_t>(b * sample_count + i);
            actual_values[offset] = actual;
            predicted_values[offset] = actual - residual;
        }
    }
}

struct ResidualInput {
    const float* actual;
    const float* predicted;
    int64_t sample_count;
};

struct ResidualStats {
    float actual_mean;
    float residual_mean;
    float residual_energy;
    float actual_energy;
    float sse;
    float abs_sum;
    float max_abs;
    float diff_sum;
};

inline ResidualStats AccumulateResiduals(const ResidualInput& input)
{
    const auto* actual = input.actual;
    const auto* predicted = input.predicted;
    const auto sample_count = input.sample_count;
    float actual_sum = 0.0f;
    float residual_sum = 0.0f;
    for (int64_t i = 0; i < sample_count; ++i) {
        const float value = actual[i];
        const float residual = value - predicted[i];
        actual_sum += value;
        residual_sum += residual;
    }

    const float n = static_cast<float>(sample_count);
    const float actual_mean = actual_sum / n;
    const float residual_mean = residual_sum / n;
    float residual_energy = 0.0f;
    float actual_energy = 0.0f;
    float sse = 0.0f;
    float abs_sum = 0.0f;
    float max_abs = 0.0f;
    float diff_sum = 0.0f;
    float prev_residual = 0.0f;
    for (int64_t i = 0; i < sample_count; ++i) {
        const float value = actual[i];
        const float residual = value - predicted[i];
        residual_energy += (residual - residual_mean) * (residual - residual_mean);
        actual_energy += (value - actual_mean) * (value - actual_mean);
        sse += residual * residual;
        abs_sum += std::fabs(residual);
        max_abs = std::max(max_abs, std::fabs(residual));
        if (i > 0) {
            const float diff = residual - prev_residual;
            diff_sum += diff * diff;
        }
        prev_residual = residual;
    }

    return {actual_mean, residual_mean, residual_energy, actual_energy, sse, abs_sum, max_abs, diff_sum};
}

inline float ComputeResidualAutocorr(
    const ResidualInput& input, const ResidualStats& stats, int64_t max_lag, float* autocorr)
{
    constexpr float kEps = 1.0e-6f;
    const auto* actual = input.actual;
    const auto* predicted = input.predicted;
    const auto sample_count = input.sample_count;
    const float n = static_cast<float>(sample_count);
    float q = 0.0f;
    for (int64_t lag = 1; lag <= max_lag; ++lag) {
        float numerator = 0.0f;
        for (int64_t i = lag; i < sample_count; ++i) {
            const float lhs = actual[i] -
                              predicted[i] - stats.residual_mean;
            const float rhs = actual[i - lag] -
                              predicted[i - lag] - stats.residual_mean;
            numerator += lhs * rhs;
        }
        const float value = numerator / std::max(stats.residual_energy, kEps);
        autocorr[lag - 1] = value;
        q += value * value / std::max(static_cast<float>(sample_count - lag), 1.0f);
    }
    q *= n * (n + 2.0f);

    return q;
}

inline void ComputeResidualMetrics(
    const ResidualInput& input, int64_t max_lag, float sample_denominator, float* metrics, float* autocorr)
{
    constexpr float kEps = 1.0e-6f;
    const float n = static_cast<float>(input.sample_count);
    const auto stats = AccumulateResiduals(input);
    const float q = ComputeResidualAutocorr(input, stats, max_lag, autocorr);
    metrics[0U] = stats.residual_mean;
    // CWE-369 fix: Zero samples have no residual variance.
    if (sample_denominator == 0.0f) {
        metrics[1U] = 0.0f;
    } else {
        metrics[1U] = std::sqrt(std::max(stats.residual_energy / sample_denominator, 0.0f));
    }
    metrics[2U] = stats.abs_sum / n;
    metrics[3U] = std::sqrt(stats.sse / n);
    metrics[4U] = stats.max_abs;
    metrics[5U] = 100.0f * (1.0f - std::sqrt(stats.sse) / std::sqrt(std::max(stats.actual_energy, kEps)));
    metrics[6U] = stats.diff_sum / std::max(stats.sse, kEps);
    metrics[7U] = q;
}

}  // namespace pid_bench

#endif  // PID_COMMON_PID_RESIDUAL_BENCH_REFERENCE_H

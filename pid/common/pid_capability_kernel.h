/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_CAPABILITY_KERNEL_H_
#define PID_CAPABILITY_KERNEL_H_

#include "pid_scalar_kernel.h"

namespace pid_scalar {

struct RunningMoments {
    float mean = 0.0f;
    float m2 = 0.0f;
    float n = 0.0f;

    __aicore__ inline void Add(float value)
    {
        n += 1.0f;
        const float delta = value - mean;
        mean += delta / n;
        const float delta2 = value - mean;
        m2 += delta * delta2;
    }
};

struct CapabilityMetrics {
    float var_population;
    float std_sample;
    float std_population;
    float denom_sample;
    float denom_population;
    float cpu;
    float cpl;
    float ppu;
    float ppl;
};

__aicore__ inline CapabilityMetrics CalculateCapability(
    const RunningMoments& moments, uint32_t sample_count, float lower, float upper)
{
    const float var_population = MaxF(0.0f, moments.m2 / moments.n);
    const float var_sample = sample_count > 1U ? moments.m2 / (moments.n - 1.0f) : var_population;
    const float std_population = SqrtNewton(var_population);
    const float std_sample = SqrtNewton(var_sample);
    const float denom_sample = 3.0f * MaxF(std_sample, kEpsilon);
    const float denom_population = 3.0f * MaxF(std_population, kEpsilon);
    const float cpu = (upper - moments.mean) / denom_sample;
    const float cpl = (moments.mean - lower) / denom_sample;
    const float ppu = (upper - moments.mean) / denom_population;
    const float ppl = (moments.mean - lower) / denom_population;
    return {var_population, std_sample, std_population, denom_sample, denom_population, cpu, cpl, ppu, ppl};
}

}  // namespace pid_scalar

#endif  // PID_CAPABILITY_KERNEL_H_

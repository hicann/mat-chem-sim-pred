/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_SCALAR_KERNEL_H_
#define PID_SCALAR_KERNEL_H_

#include "kernel_operator.h"

namespace pid_scalar {

constexpr float kEpsilon = 1.0e-6f;

__aicore__ inline float AbsF(float value)
{
    return value >= 0.0f ? value : -value;
}

__aicore__ inline float MaxF(float lhs, float rhs)
{
    return lhs > rhs ? lhs : rhs;
}

__aicore__ inline float MinF(float lhs, float rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline float SqrtNewton(float value)
{
    if (value <= 0.0f)
    {
        return 0.0f;
    }
    float normalized = value;
    float scale = 1.0f;
    // Powers of four preserve the root scale. Binary32 needs at most 75
    // upward or 64 downward steps, including subnormals. Bounded loops also
    // retain the existing NaN/+infinity behavior without an endless loop.
    for (int i = 0; i < 75 && normalized < 1.0f; ++i)
    {
        normalized *= 4.0f;
        scale *= 0.5f;
    }
    for (int i = 0; i < 64 && normalized > 4.0f; ++i)
    {
        normalized *= 0.25f;
        scale *= 2.0f;
    }
    float x = normalized > 1.0f ? normalized : 1.0f;
    for (int i = 0; i < 8; ++i)
    {
        x = 0.5f * (x + normalized / x);
    }
    return x * scale;
}

template <typename T>
__aicore__ inline AscendC::GlobalTensor<T> BindGlobal(GM_ADDR addr)
{
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr));
    return tensor;
}

struct TaskRange {
    uint32_t begin;
    uint32_t end;
};

__aicore__ inline TaskRange DistributeTasks(uint32_t total, uint32_t cores)
{
    // CWE-369 fix: without any participating cores there are no tasks to run.
    if (cores == 0U) {
        return {0U, 0U};
    }
    const uint64_t tasks_per_core = (static_cast<uint64_t>(total) + cores - 1U) / cores;
    const uint64_t begin = AscendC::GetBlockIdx() * tasks_per_core;
    const uint64_t end = begin + tasks_per_core;
    return {begin < total ? static_cast<uint32_t>(begin) : total,
            end < total ? static_cast<uint32_t>(end) : total};
}

}  // namespace pid_scalar

#endif  // PID_SCALAR_KERNEL_H_

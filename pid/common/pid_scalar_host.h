/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_SCALAR_HOST_H_
#define PID_SCALAR_HOST_H_

#include <algorithm>
#include <cstdint>

namespace pid_scalar {

inline uint64_t AlignUp(uint64_t value, uint64_t align)
{
    // CWE-369 fix: an unspecified alignment needs no padding.
    if (align == 0U) {
        return value;
    }
    return ((value + align - 1U) / align) * align;
}

inline uint32_t ComputeCoreNum(int64_t tasks)
{
    return tasks <= 0 ? 1U : static_cast<uint32_t>(std::min<int64_t>(24, tasks));
}

// Scalar GM stores can share a cache line across adjacent cores. Keep these
// lightweight post-processing operators on one core for deterministic writeback.
constexpr uint32_t kSingleCore = 1U;

}  // namespace pid_scalar

#endif  // PID_SCALAR_HOST_H_

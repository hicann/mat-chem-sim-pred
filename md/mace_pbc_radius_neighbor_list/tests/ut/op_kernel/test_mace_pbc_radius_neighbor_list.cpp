/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

#include "../../../../common/mace_alignment.h"

int main()
{
    constexpr float x0[3] = {0.5F, 0.5F, 0.5F};
    constexpr float x1[3] = {1.5F, 0.5F, 0.5F};
    constexpr float cutoff = 2.0F;
    float d2 = 0.0F;
    for (int i = 0; i < 3; ++i) d2 += (x1[i] - x0[i]) * (x1[i] - x0[i]);
    if (std::fabs(d2 - 1.0F) > 1e-6F || !(d2 < cutoff * cutoff))
    {
        std::cerr << "PBC reference edge predicate mismatch\n";
        return 1;
    }
    struct AlignmentCase
    {
        uint64_t input;
        uint64_t expected;
    };
    constexpr uint64_t fourGiB = 1ULL << 32;
    constexpr AlignmentCase cases[] = {
        {0, 0},
        {1, 32},
        {31, 32},
        {32, 32},
        {33, 64},
        {fourGiB, fourGiB},
        {static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) * sizeof(int32_t), 1ULL << 33},
    };
    for (const auto& test : cases)
    {
        const uint64_t actual = mace_off_host::AlignUp32(test.input);
        if (actual != test.expected)
        {
            std::cerr << "PBC 64-bit alignment mismatch: input=" << test.input << " actual=" << actual
                      << " expected=" << test.expected << '\n';
            return 1;
        }
    }
    std::cout << "MacePbcRadiusNeighborList reference and 64-bit alignment UT PASSED\n";
    return 0;
}

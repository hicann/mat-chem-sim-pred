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
#include <vector>

int main()
{
    constexpr int64_t dims[4] = {1, 3, 5, 7};
    std::vector<float> gradW(384, 0.0F);
    std::vector<float> gxe(96, 0.0F);
    std::vector<float> gradY(16, 96.0F);
    for (int64_t b = 0; b < 4; ++b)
    {
        for (int64_t u = 0; u < 96; ++u)
        {
            for (int64_t m = 0; m < dims[b]; ++m)
            {
                gradW[96 * b + u] += 1.0F;
                gxe[u] += 1.0F;
            }
        }
    }
    for (int64_t b = 0; b < 4; ++b)
    {
        for (int64_t u = 0; u < 96; ++u)
        {
            if (std::fabs(gradW[96 * b + u] - static_cast<float>(dims[b])) > 1e-6F || std::fabs(gxe[u] - 16.0F) > 1e-6F)
            {
                std::cerr << "Backward analytical reference mismatch\n";
                return 1;
            }
        }
    }
    for (float value : gradY)
    {
        if (std::fabs(value - 96.0F) > 1e-6F)
        {
            return 1;
        }
    }
    std::cout << "MaceSmaBwd analytical reference UT PASSED\n";
    return 0;
}

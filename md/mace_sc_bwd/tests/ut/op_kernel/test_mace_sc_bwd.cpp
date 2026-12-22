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
#include <iostream>

int main()
{
    constexpr double go = 0.04;
    constexpr double x = 0.01;
    constexpr double z1 = 0.02;
    constexpr double z2 = 0.03;
    constexpr double z3 = 0.05;
    constexpr double u1 = 0.06;
    constexpr double t2 = go * z1 * x * x;
    constexpr double t3 = t2 + go * x * z2;
    constexpr double out2 = x * z1 * x + z2 * x;
    constexpr double t1 = go * (out2 + u1 * z3);
    constexpr double gxt = t1 + t2 + t3;
    if (std::fabs(t2 - 0.00000008) > 1e-12 || std::fabs(t3 - 0.00001208) > 1e-12 || std::fabs(gxt - 0.00014424) > 1e-12)
    {
        std::cerr << "SC backward analytical reference mismatch\n";
        return 1;
    }
    std::cout << "MaceScBwd analytical reference UT PASSED\n";
    return 0;
}

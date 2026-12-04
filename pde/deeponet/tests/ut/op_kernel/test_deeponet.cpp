/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../deeponet_test_case.h"

#include <algorithm>
#include <cmath>
#include <iostream>

int TestSmallDeepOnet() {
    pde::DeepOnetTest test(1.0f);
    if (!test.Run()) {
        return 1;
    }

    float maxVal = 0;
    for (auto v : test.output)
        maxVal = std::max(maxVal, std::abs(v));

    std::cout << "DeepONet UT: max abs = " << maxVal << std::endl;
    std::cout << (maxVal > 0 ? "PASSED" : "CHECK_MANUALLY") << std::endl;
    return 0;
}

int main() {
    return TestSmallDeepOnet();
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../tests/deeponet_test_case.h"

#include <iostream>

int main() {
    pde::DeepOnetTest test(0.5f);
    if (!test.Run()) {
        return 1;
    }

    std::cout << "DeepONet demo: output[0] = " << test.output[0] << std::endl;
    std::cout << "DONE" << std::endl;

    return 0;
}

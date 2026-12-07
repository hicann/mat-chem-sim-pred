/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "../tests/selective_scan_device.h"

int main(int argc, char** argv)
{
    const int device_id = AclExample::DeviceFromArgs(argc, argv);
    constexpr int64_t batch = 1;
    constexpr int64_t length = 2;
    constexpr int64_t dim = 1;
    constexpr int64_t state = 32;

    const std::vector<float> u{2.0f, 3.0f};
    const std::vector<float> delta{1.0f, 1.0f};
    const std::vector<float> a(static_cast<size_t>(dim * state), 0.0f);
    const std::vector<float> b(static_cast<size_t>(batch * length * state), 1.0f);
    const std::vector<float> c(static_cast<size_t>(batch * length * state), 1.0f);
    const std::vector<float> d{0.0f};
    const std::vector<float> expected{64.0f, 160.0f};
    std::vector<float> output(u.size(), 0.0f);

    AclExample::Runtime runtime(device_id);
    selective_scan_examples::DeviceScan scan({batch, length, dim, state}, u, delta, a, b, c, d);
    scan.Launch(runtime.Stream());
    AclExample::Check(aclrtSynchronizeStream(runtime.Stream()), "aclrtSynchronizeStream");
    scan.CopyOutput(output);

    const float max_abs_diff = timeseries_examples::MaxAbsDiff(output, expected);
    const bool passed = max_abs_diff <= 1.0e-4f;
    std::cout << "SelectiveScan1D smoke output:";
    for (float value : output) {
        std::cout << " " << value;
    }
    std::cout << " expected: 64 160 max_abs_diff=" << max_abs_diff << std::endl;
    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 2;
}

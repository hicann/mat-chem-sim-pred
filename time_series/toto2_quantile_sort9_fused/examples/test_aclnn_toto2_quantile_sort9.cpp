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
#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "toto2_quantile_sort9_host.h"

namespace {

void CheckAcl(aclError ret, const char* expr)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << expr << " failed, ret=" << ret << std::endl;
        std::exit(1);
    }
}

#define CHECK_ACL(expr) CheckAcl((expr), #expr)

void* MallocDevice(size_t bytes)
{
    void* ptr = nullptr;
    CHECK_ACL(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    return ptr;
}

}  // namespace

/** Smoke: groups=1, reverse 0..8 -> sorted 0..8 */
int main(int argc, char** argv)
{
    const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
    constexpr int64_t K = 9;
    constexpr int64_t groups = 1;
    std::vector<float> input(static_cast<size_t>(K * groups));
    std::vector<float> output(static_cast<size_t>(K * groups), 0.0f);
    for (int i = 0; i < K; ++i) {
        input[static_cast<size_t>(i)] = static_cast<float>(K - 1 - i);
    }

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void* d_in = MallocDevice(input.size() * sizeof(float));
    void* d_out = MallocDevice(output.size() * sizeof(float));
    CHECK_ACL(aclrtMemcpy(d_in, input.size() * sizeof(float), input.data(),
                          input.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));

    const int32_t ret = aclnnToto2QuantileSort9(d_in, d_out, groups, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnToto2QuantileSort9 failed, ret=" << ret << std::endl;
        return 1;
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(output.data(), output.size() * sizeof(float), d_out,
                          output.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));

    float max_abs = 0.0f;
    for (int i = 0; i < K; ++i) {
        max_abs = std::max(max_abs, std::fabs(output[static_cast<size_t>(i)] - static_cast<float>(i)));
    }
    if (max_abs > 1e-6f) {
        std::cerr << "sort mismatch max_abs=" << max_abs << std::endl;
        return 1;
    }
    std::cout << "Toto2QuantileSort9 ACL smoke OK, max_abs_diff=" << max_abs << std::endl;

    aclrtFree(d_in);
    aclrtFree(d_out);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 0;
}
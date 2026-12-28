/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <limits>

#include "acl/acl.h"
#include "revin_norm_host.h"

namespace {

struct RevinTestInvalidCase {
    const char* label;
    void* x;
    void* gamma;
    void* beta;
    void* y;
    void* mean;
    void* sd;
    int64_t b;
    int64_t l;
    int64_t c;
    float eps;
    bool affine;
    int64_t cores;
    void* stream;
};

int RevinTestExpectInvalid(const RevinTestInvalidCase& tc)
{
    int32_t got = aclnnRevInNorm(
        tc.x, tc.gamma, tc.beta, tc.y, tc.mean, tc.sd,
        tc.b, tc.l, tc.c, tc.eps, tc.affine, tc.cores, tc.stream);
    if (got != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "REVIN_UT_FAIL " << tc.label << ": status=" << got << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace

int main()
{
    int revinStub = 0;
    void* ptr = &revinStub;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const RevinTestInvalidCase cases[] = {
        {"null_x", nullptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 4, 1e-5f, false, 20, ptr},
        {"null_y", ptr, nullptr, nullptr, nullptr, ptr, ptr, 2, 16, 4, 1e-5f, false, 20, ptr},
        {"null_mean", ptr, nullptr, nullptr, ptr, nullptr, ptr, 2, 16, 4, 1e-5f, false, 20, ptr},
        {"null_std", ptr, nullptr, nullptr, ptr, ptr, nullptr, 2, 16, 4, 1e-5f, false, 20, ptr},
        {"affine_null_gb", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 4, 1e-5f, true, 20, ptr},
        {"affine_null_beta", ptr, ptr, nullptr, ptr, ptr, ptr, 2, 16, 4, 1e-5f, true, 20, ptr},
        {"null_stream", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 4, 1e-5f, false, 20, nullptr},
        {"b_zero", ptr, nullptr, nullptr, ptr, ptr, ptr, 0, 16, 4, 1e-5f, false, 20, ptr},
        {"b_hi", ptr, nullptr, nullptr, ptr, ptr, ptr, 8193, 16, 4, 1e-5f, false, 20, ptr},
        {"l_zero", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 0, 4, 1e-5f, false, 20, ptr},
        {"l_hi", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 4097, 4, 1e-5f, false, 20, ptr},
        {"c_hi", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 65, 1e-5f, false, 20, ptr},
        {"eps_neg", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 4, -1.0f, false, 20, ptr},
        {"eps_nan", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 4, qnan, false, 20, ptr},
        {"cores_zero", ptr, nullptr, nullptr, ptr, ptr, ptr, 2, 16, 4, 1e-5f, false, 0, ptr},
        {"overflow", ptr, nullptr, nullptr, ptr, ptr, ptr, 8192, 4096, 64, 1e-5f, false, 20, ptr},
    };
    int revinFails = 0;
    for (const auto& tc : cases) {
        revinFails += RevinTestExpectInvalid(tc);
    }
    if (revinFails != 0) {
        return 1;
    }
    std::cout << "revin_norm host UT passed." << std::endl;
    return 0;
}

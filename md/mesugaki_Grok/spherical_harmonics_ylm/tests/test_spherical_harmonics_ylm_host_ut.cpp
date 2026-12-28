/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>

#include "acl/acl.h"
#include "spherical_harmonics_ylm_host.h"

namespace {

struct YlmTestInvalidSpec {
    const char* label;
    bool hasDir;
    bool hasYlm;
    bool hasStream;
    int64_t b;
    int64_t n;
    int64_t k;
    int64_t lmax;
    int64_t cores;
};

constexpr YlmTestInvalidSpec kYlmInvalidSpecs[] = {
    {"null_dir", false, true, true, 1, 1, 1, 3, 20},
    {"null_ylm", true, false, true, 1, 1, 1, 3, 20},
    {"null_stream", true, true, false, 1, 1, 1, 3, 20},
    {"b_zero", true, true, true, 0, 1, 1, 3, 20},
    {"b_hi", true, true, true, 1025, 1, 1, 3, 20},
    {"n_zero", true, true, true, 1, 0, 1, 3, 20},
    {"n_hi", true, true, true, 1, 10001, 1, 3, 20},
    {"k_hi", true, true, true, 1, 1, 129, 3, 20},
    {"lmax_neg", true, true, true, 1, 1, 1, -1, 20},
    {"lmax_hi", true, true, true, 1, 1, 1, 5, 20},
    {"cores_zero", true, true, true, 1, 1, 1, 3, 0},
    {"joint_bound", true, true, true, 1024, 1000, 64, 4, 20},
};

bool YlmTestCheckCase(const YlmTestInvalidSpec& spec, void* sentinel)
{
    void* dirPtr = spec.hasDir ? sentinel : nullptr;
    void* ylmPtr = spec.hasYlm ? sentinel : nullptr;
    void* stmPtr = spec.hasStream ? sentinel : nullptr;
    const int32_t rc = aclnnSphericalHarmonicsYlm(
        dirPtr, ylmPtr, spec.b, spec.n, spec.k, spec.lmax, spec.cores, stmPtr);
    if (rc != ACL_ERROR_INVALID_PARAM) {
        std::cerr << "[ylm_ut] failed " << spec.label << " rc=" << rc << "\n";
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    int sentinel = 0;
    bool allPassed = true;
    for (const YlmTestInvalidSpec& spec : kYlmInvalidSpecs) {
        allPassed = YlmTestCheckCase(spec, &sentinel) && allPassed;
    }
    if (!allPassed) {
        return 1;
    }
    std::cout << "spherical_harmonics_ylm host UT passed." << std::endl;
    return 0;
}

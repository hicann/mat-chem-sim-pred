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
#include "cusum_alarm_host.h"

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

void CopyToDevice(void* destination, const std::vector<float>& source)
{
    const size_t bytes = source.size() * sizeof(float);
    CHECK_ACL(aclrtMemcpy(destination, bytes, source.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

void CopyToHost(std::vector<float>& destination, const void* source)
{
    const size_t bytes = destination.size() * sizeof(float);
    CHECK_ACL(aclrtMemcpy(destination.data(), bytes, source, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

bool VerifyOutput(const std::vector<float>& values, const std::vector<float>& alarms)
{
    const std::vector<float> expected{0.0f, 0.5f, 2.0f, 4.5f};
    float maxAbs = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        maxAbs = std::max(maxAbs, std::fabs(values[i] - expected[i]));
        if (alarms[i] != 0.0f) {
            std::cerr << "unexpected alarm at " << i << std::endl;
            return false;
        }
    }
    if (maxAbs > 1e-5f) {
        std::cerr << "sPos mismatch max_abs=" << maxAbs << std::endl;
        return false;
    }
    std::cout << "CUSUM ACL smoke OK, max_abs_diff=" << maxAbs << std::endl;
    return true;
}

}  // namespace

/**
 * Minimal ACL smoke: B=1,T=4, high threshold so alarms stay 0; checks Host returns success
 * and sPos grows as max(0, cumsum(x-mu-k)).
 */
int main(int argc, char** argv)
{
    const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
    constexpr int64_t B = 1;
    constexpr int64_t T = 4;

    const std::vector<float> x{0.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<float> mu{0.0f};
    const std::vector<float> driftK{0.5f};
    const std::vector<float> thresholdH{100.0f};
    std::vector<float> sPos(static_cast<size_t>(B * T), 0.0f);
    std::vector<float> sNeg(static_cast<size_t>(B * T), 0.0f);
    std::vector<float> alarms(static_cast<size_t>(B * T), 0.0f);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void* d_x = MallocDevice(x.size() * sizeof(float));
    void* d_mu = MallocDevice(mu.size() * sizeof(float));
    void* d_k = MallocDevice(driftK.size() * sizeof(float));
    void* d_h = MallocDevice(thresholdH.size() * sizeof(float));
    void* d_sp = MallocDevice(sPos.size() * sizeof(float));
    void* d_sn = MallocDevice(sNeg.size() * sizeof(float));
    void* d_al = MallocDevice(alarms.size() * sizeof(float));

    CopyToDevice(d_x, x);
    CopyToDevice(d_mu, mu);
    CopyToDevice(d_k, driftK);
    CopyToDevice(d_h, thresholdH);

    const int32_t ret = aclnnCusumAlarm(
        d_x, d_mu, d_k, d_h, d_sp, d_sn, d_al, B, T, /*reset_on_alarm=*/0, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnCusumAlarm failed, ret=" << ret << std::endl;
        return 1;
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CopyToHost(sPos, d_sp);
    CopyToHost(alarms, d_al);

    const bool valid = VerifyOutput(sPos, alarms);

    aclrtFree(d_x);
    aclrtFree(d_mu);
    aclrtFree(d_k);
    aclrtFree(d_h);
    aclrtFree(d_sp);
    aclrtFree(d_sn);
    aclrtFree(d_al);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return valid ? 0 : 1;
}

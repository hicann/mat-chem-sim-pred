/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>

#include "acl/acl.h"
#include "spherical_harmonics_ylm_host.h"

namespace {

struct YlmSmokeEnv {
    int devId = 0;
    aclrtStream stream = nullptr;
    void* dDir = nullptr;
    void* dOut = nullptr;

    ~YlmSmokeEnv()
    {
        if (dOut != nullptr) {
            (void)aclrtFree(dOut);
        }
        if (dDir != nullptr) {
            (void)aclrtFree(dDir);
        }
        if (stream != nullptr) {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(devId);
        (void)aclFinalize();
    }
};

bool YlmTestAssertAcl(aclError status, const char* stage)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::cerr << "[ylm_smoke] " << stage << " error=" << status << "\n";
    return false;
}

bool YlmTestVerifyOutput(const std::array<float, 4>& actual)
{
    constexpr std::array<float, 4> kRef = {0.28209479f, 0.29316151f, 0.0f, 0.39088202f};
    for (size_t idx = 0; idx < kRef.size(); ++idx) {
        if (std::fabs(actual[idx] - kRef[idx]) > 1e-5f) {
            std::cerr << "[ylm_smoke] idx=" << idx << " got=" << actual[idx] << " ref=" << kRef[idx] << "\n";
            return false;
        }
    }
    return true;
}

bool YlmTestExecute(int devId)
{
    YlmSmokeEnv env{devId, nullptr, nullptr, nullptr};
    constexpr std::array<float, 3> kDir = {0.8f, 0.6f, 0.0f};
    std::array<float, 4> hostYlm = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr size_t kDirBytes = kDir.size() * sizeof(float);
    constexpr size_t kOutBytes = hostYlm.size() * sizeof(float);

    if (!YlmTestAssertAcl(aclInit(nullptr), "aclInit") ||
        !YlmTestAssertAcl(aclrtSetDevice(devId), "setDevice") ||
        !YlmTestAssertAcl(aclrtCreateStream(&env.stream), "createStream") ||
        !YlmTestAssertAcl(aclrtMalloc(&env.dDir, kDirBytes, ACL_MEM_MALLOC_HUGE_FIRST), "mallocDir") ||
        !YlmTestAssertAcl(aclrtMalloc(&env.dOut, kOutBytes, ACL_MEM_MALLOC_HUGE_FIRST), "mallocOut") ||
        !YlmTestAssertAcl(aclrtMemcpy(env.dDir, kDirBytes, kDir.data(), kDirBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d")) {
        return false;
    }
    if (!YlmTestAssertAcl(aclnnSphericalHarmonicsYlm(env.dDir, env.dOut, 1, 1, 1, 1, 20, env.stream), "launch") ||
        !YlmTestAssertAcl(aclrtSynchronizeStream(env.stream), "sync") ||
        !YlmTestAssertAcl(aclrtMemcpy(hostYlm.data(), kOutBytes, env.dOut, kOutBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h")) {
        return false;
    }
    return YlmTestVerifyOutput(hostYlm);
}

}  // namespace

int main(int argc, char** argv)
{
    const int devId = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (!YlmTestExecute(devId)) {
        return 1;
    }
    std::cout << "SphericalHarmonicsYlm ACL smoke OK." << std::endl;
    return 0;
}

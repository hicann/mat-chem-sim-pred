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
#include "spherical_harmonics_ylm_host.h"

namespace qiji_sh_ex {

static bool VerifyOutput(
    const std::vector<float>& devOut, const std::vector<float>& refOut, float tol) {
    if (devOut.size() != refOut.size()) {
        return false;
    }
    for (size_t i = 0; i < devOut.size(); ++i) {
        if (std::fabs(devOut[i] - refOut[i]) > tol) {
            std::cerr << "Mismatch at " << i << ": dev=" << devOut[i]
                      << " ref=" << refOut[i] << "\n";
            return false;
        }
    }
    return true;
}

static bool ExecAndFetch(
    void* dDir, const qiji_sh_host::ShTensorDesc& dirDesc, int32_t lmax,
    void* dYlm, const qiji_sh_host::ShTensorDesc& ylmDesc,
    uint64_t wsSize, uint64_t outBytes, aclrtStream stream, std::vector<float>& got) {
    void* dWs = nullptr;
    bool ok = true;
    if (wsSize > 0ULL) {
        ok = (aclrtMalloc(&dWs, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    }
    if (ok) {
        ok = (qiji_sh_host::aclnnSphericalHarmonicsYlm(
            dWs, wsSize, dDir, &dirDesc, lmax, dYlm, &ylmDesc, stream) == ACL_SUCCESS);
    }
    if (ok) {
        ok = (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    }
    if (ok) {
        ok = (aclrtMemcpy(
            got.data(), outBytes, dYlm, outBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    }
    if (dWs != nullptr) {
        aclrtFree(dWs);
    }
    return ok;
}

static bool RunExampleCase(
    const std::vector<float>& dirs, int64_t b, int64_t n, int64_t k,
    int32_t lmax, aclrtStream stream) {
    int64_t ch = static_cast<int64_t>(lmax + 1) * static_cast<int64_t>(lmax + 1);
    qiji_sh_host::ShTensorDesc dirDesc{b, n, k, 3};
    qiji_sh_host::ShTensorDesc ylmDesc{b, n, k, ch};
    uint64_t wsSize = 0ULL;
    uint64_t inBytes = 0ULL;
    uint64_t outBytes = 0ULL;
    if (qiji_sh_host::aclnnSphericalHarmonicsYlmGetWorkspaceSize(
        &dirDesc, lmax, &ylmDesc, &wsSize) != ACL_SUCCESS) {
        return false;
    }
    if (!qiji_sh_host::ComputeShYlmElementBytes(b, n, k, 3, inBytes)
        || !qiji_sh_host::ComputeShYlmElementBytes(b, n, k, ch, outBytes)) {
        return false;
    }
    void* dDir = nullptr;
    void* dYlm = nullptr;
    if (aclrtMalloc(&dDir, inBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMalloc(&dYlm, outBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        aclrtFree(dDir);
        return false;
    }
    bool ok = (aclrtMemcpy(
        dDir, inBytes, dirs.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    std::vector<float> got(static_cast<size_t>(b * n * k * ch), 0.0f);
    if (ok) {
        ok = ExecAndFetch(dDir, dirDesc, lmax, dYlm, ylmDesc, wsSize, outBytes, stream, got);
    }
    if (ok) {
        std::vector<float> ref(got.size(), 0.0f);
        qiji_sh_host::ComputeShYlmReferenceHost(dirs.data(), b * n * k, lmax, ref.data());
        ok = VerifyOutput(got, ref, 1e-4f);
    }
    aclrtFree(dDir);
    aclrtFree(dYlm);
    return ok;
}

struct ShExampleContext {
    int32_t devIndex = 0;
    aclrtStream execStream = nullptr;
    bool aclReady = false;
    bool devReady = false;

    bool Acquire(int32_t deviceId) {
        devIndex = deviceId;
        aclReady = (aclInit(nullptr) == ACL_SUCCESS);
        if (!aclReady) {
            return false;
        }
        devReady = (aclrtSetDevice(devIndex) == ACL_SUCCESS);
        if (!devReady) {
            return false;
        }
        return aclrtCreateStream(&execStream) == ACL_SUCCESS;
    }

    ~ShExampleContext() {
        if (execStream != nullptr) {
            aclrtDestroyStream(execStream);
        }
        if (devReady) {
            aclrtResetDevice(devIndex);
        }
        if (aclReady) {
            aclFinalize();
        }
    }
};

}

int main() {
    qiji_sh_ex::ShExampleContext ctx;
    if (!ctx.Acquire(0)) {
        return 1;
    }
    std::vector<float> sampleDirs = {
        0.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 0.0f,
        0.6f, 0.8f, 0.0f,
        0.26726124f, 0.53452248f, 0.80178373f
    };
    bool ok1 = qiji_sh_ex::RunExampleCase(sampleDirs, 1, 4, 1, 1, ctx.execStream);
    bool ok3 = qiji_sh_ex::RunExampleCase(sampleDirs, 1, 4, 1, 3, ctx.execStream);
    if (!ok1 || !ok3) {
        return 2;
    }
    std::cout << "Example SphericalHarmonicsYlm passed.\n";
    return 0;
}

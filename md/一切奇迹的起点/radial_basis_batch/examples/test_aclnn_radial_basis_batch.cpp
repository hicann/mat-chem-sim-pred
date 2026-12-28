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
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "radial_basis_batch_host.h"

namespace qiji_rb_ex {

struct ExAclGuard {
    int32_t devId = 0;
    aclrtStream stream = nullptr;
    void* dDev = nullptr;
    void* idxDev = nullptr;
    void* rbfDev = nullptr;
    bool aclReady = false;
    bool devReady = false;

    void Release()
    {
        if (rbfDev != nullptr) {
            aclrtFree(rbfDev);
            rbfDev = nullptr;
        }
        if (idxDev != nullptr) {
            aclrtFree(idxDev);
            idxDev = nullptr;
        }
        if (dDev != nullptr) {
            aclrtFree(dDev);
            dDev = nullptr;
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
        if (devReady) {
            aclrtResetDevice(devId);
            devReady = false;
        }
        if (aclReady) {
            aclFinalize();
            aclReady = false;
        }
    }

    ~ExAclGuard()
    {
        Release();
    }
};

static bool VerifyExampleResult(
    const std::vector<float>& dHost,
    const std::vector<int32_t>& idxHost,
    const std::vector<float>& actual,
    const qiji_rb_host::RbBatchShapeDesc& shape)
{
    constexpr double kPi = 3.14159265358979323846;
    const double rc = static_cast<double>(shape.rCut);
    const double rMin = static_cast<double>(shape.rMin);
    const double span = rc - rMin;
    if (span <= 0.0 || rc <= 0.0) {
        return false;
    }
    const double scale = std::sqrt(2.0 / span);
    double maxAbsErr = 0.0;
    for (size_t e = 0U; e < dHost.size(); ++e) {
        const bool masked = (idxHost[e] == -1);
        const double r = (static_cast<double>(dHost[e]) < rMin) ? rMin : static_cast<double>(dHost[e]);
        const bool cut = (r >= rc);
        const double env = (masked || cut) ? 0.0 : std::pow(1.0 - r / rc, static_cast<double>(shape.envOrder));
        const double delta = r - rMin;
        for (int64_t ch = 0; ch < shape.basisCount; ++ch) {
            const double k = static_cast<double>(ch + 1);
            const double basis = (delta > 0.0) ? (scale * std::sin(k * kPi * delta / span) / delta)
                                               : (scale * k * kPi / span);
            const double expect = (masked || cut) ? 0.0 : (basis * env);
            const double got = static_cast<double>(actual[e * static_cast<size_t>(shape.basisCount) + ch]);
            const double err = std::fabs(got - expect);
            if (!std::isfinite(got) || err > maxAbsErr) {
                maxAbsErr = err;
            }
        }
    }
    std::printf("RadialBasisBatch example maxAbsErr = %.6e\n", maxAbsErr);
    return maxAbsErr < 1.0e-4;
}

static bool InitExampleDevice(ExAclGuard& guard)
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return false;
    }
    guard.aclReady = true;
    if (aclrtSetDevice(guard.devId) != ACL_SUCCESS) {
        return false;
    }
    guard.devReady = true;
    return aclrtCreateStream(&guard.stream) == ACL_SUCCESS;
}

static int RunExample()
{
    ExAclGuard guard;
    if (!InitExampleDevice(guard)) {
        return 1;
    }

    const qiji_rb_host::RbBatchShapeDesc shape = {2, 16, 8, 8, 5, 5.0f, 0.5f, false};
    const size_t edges = 2U * 16U * 8U;
    std::vector<float> dHost(edges);
    std::vector<int32_t> idxHost(edges);
    for (size_t i = 0U; i < edges; ++i) {
        dHost[i] = 0.55f + static_cast<float>(i % 40U) * 0.11f;
        idxHost[i] = (i % 17U == 0U) ? -1 : static_cast<int32_t>(i % 16U);
    }
    const size_t inBytes = edges * sizeof(float);
    const size_t outBytes = edges * static_cast<size_t>(shape.basisCount) * sizeof(float);
    if (aclrtMalloc(&guard.dDev, inBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&guard.idxDev, inBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&guard.rbfDev, outBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return 1;
    }
    if (aclrtMemcpy(guard.dDev, inBytes, dHost.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(guard.idxDev, inBytes, idxHost.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return 1;
    }
    if (qiji_rb_host::aclnnRadialBasisBatch(guard.dDev, guard.idxDev, guard.rbfDev, shape, guard.stream) !=
        ACL_SUCCESS) {
        return 1;
    }
    if (aclrtSynchronizeStream(guard.stream) != ACL_SUCCESS) {
        return 1;
    }
    std::vector<float> outHost(edges * static_cast<size_t>(shape.basisCount), 0.0f);
    if (aclrtMemcpy(outHost.data(), outBytes, guard.rbfDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return 1;
    }
    return VerifyExampleResult(dHost, idxHost, outHost, shape) ? 0 : 1;
}

}

int main()
{
    return qiji_rb_ex::RunExample();
}

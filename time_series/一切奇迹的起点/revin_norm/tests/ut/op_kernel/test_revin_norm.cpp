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
#include <limits>
#include <vector>
#include "acl/acl.h"
#include "revin_norm_host.h"

namespace {

struct RnUtDevArena {
    void* devX = nullptr;
    void* devG = nullptr;
    void* devB = nullptr;
    void* devY = nullptr;
    void* devM = nullptr;
    void* devS = nullptr;
    void* devWs = nullptr;

    void Release()
    {
        void* ptrs[7] = {devWs, devX, devG, devB, devY, devM, devS};
        for (int i = 0; i < 7; ++i) {
            if (ptrs[i] != nullptr) {
                aclrtFree(ptrs[i]);
            }
        }
    }
};

bool RnUtHostRoutingChecks()
{
    qiji_rn_host::RnDispatchTiling t{};
    if (qiji_rn_host::RnBuildDispatchTiling(8, 1, 3, 1e-5f, false, 40, &t) != ACL_SUCCESS) {
        return false;
    }
    if (t.routeId != qiji_rn_host::RN_HOST_ROUTE_LEN1 || t.blockDim != 1u) {
        return false;
    }
    if (qiji_rn_host::RnBuildDispatchTiling(1, 2, 1, 1e-5f, false, 40, &t) != ACL_SUCCESS) {
        return false;
    }
    if (t.routeId != qiji_rn_host::RN_HOST_ROUTE_TINY_S23) {
        return false;
    }
    if (qiji_rn_host::RnBuildDispatchTiling(8, 512, 4, 1e-5f, false, 40, &t) != ACL_SUCCESS) {
        return false;
    }
    if (t.routeId != qiji_rn_host::RN_HOST_ROUTE_BATCH_C4_FUSED || t.blockDim != 4u) {
        return false;
    }
    if (qiji_rn_host::RnBuildDispatchTiling(4096, 512, 1, 1e-5f, false, 40, &t) != ACL_SUCCESS) {
        return false;
    }
    if (t.routeId != qiji_rn_host::RN_HOST_ROUTE_C1_ROWS512) {
        return false;
    }
    if (qiji_rn_host::RnBuildDispatchTiling(2, 4096, 64, 1e-5f, false, 40, &t) != ACL_SUCCESS) {
        return false;
    }
    if (t.routeId != qiji_rn_host::RN_HOST_ROUTE_LONGL_C64) {
        return false;
    }
    if (qiji_rn_host::RnBuildDispatchTiling(0, 16, 4, 1e-5f, false, 40, &t) == ACL_SUCCESS) {
        return false;
    }
    return qiji_rn_host::RnBuildDispatchTiling(2, 16, 4, -1.0f, false, 40, &t) != ACL_SUCCESS;
}

void RnUtUploadInputs(
    RnUtDevArena& arena, const std::vector<float>& xHost,
    const std::vector<float>& gHost, const std::vector<float>& bHost, size_t statBytes)
{
    size_t xBytes = xHost.size() * sizeof(float);
    size_t cBytes = gHost.size() * sizeof(float);
    aclrtMalloc(&arena.devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&arena.devG, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&arena.devB, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&arena.devY, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&arena.devM, statBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&arena.devS, statBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(arena.devX, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(arena.devG, cBytes, gHost.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(arena.devB, cBytes, bHost.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

bool RnUtRunDeviceCase(
    aclrtStream stream, int64_t cores, int64_t B, int64_t L, int64_t C,
    const std::vector<float>& xHost, const std::vector<float>& gHost, const std::vector<float>& bHost,
    bool affine, float eps, std::vector<float>& yOut, std::vector<float>& mOut, std::vector<float>& sOut)
{
    int64_t xShape[3] = {B, L, C};
    size_t xBytes = xHost.size() * sizeof(float);
    size_t statBytes = static_cast<size_t>(B * C) * sizeof(float);
    RnUtDevArena arena;
    RnUtUploadInputs(arena, xHost, gHost, bHost, statBytes);

    uint64_t wsBytes = 0;
    qiji_rn_host::RnDispatchTiling cfg{};
    aclError err = aclnnRevinNormGetWorkspaceSize(
        arena.devX, xShape, 3, arena.devG, arena.devB, eps, affine,
        arena.devY, arena.devM, arena.devS, cores, &wsBytes, &cfg);
    if (err == ACL_SUCCESS) {
        err = aclrtMalloc(&arena.devWs, static_cast<size_t>(wsBytes), ACL_MEM_MALLOC_HUGE_FIRST);
    }
    if (err == ACL_SUCCESS) {
        err = aclnnRevinNorm(
            arena.devWs, wsBytes, &cfg, arena.devX, arena.devG, arena.devB,
            arena.devY, arena.devM, arena.devS, stream);
    }
    if (err == ACL_SUCCESS) {
        err = aclrtSynchronizeStream(stream);
    }
    bool passed = (err == ACL_SUCCESS);
    if (passed) {
        yOut.assign(xHost.size(), 0.0f);
        mOut.assign(static_cast<size_t>(B * C), 0.0f);
        sOut.assign(static_cast<size_t>(B * C), 0.0f);
        aclrtMemcpy(yOut.data(), xBytes, arena.devY, xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(mOut.data(), statBytes, arena.devM, statBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(sOut.data(), statBytes, arena.devS, statBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }
    arena.Release();
    return passed;
}

bool RnUtVerifyBasicAndNan(aclrtStream stream, int64_t cores)
{
    std::vector<float> yOut;
    std::vector<float> mOut;
    std::vector<float> sOut;
    float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> x1 = {1.0f, 3.0f};
    std::vector<float> g1 = {1.0f};
    std::vector<float> b1 = {0.0f};
    if (!RnUtRunDeviceCase(stream, cores, 1, 2, 1, x1, g1, b1, false, 1e-5f, yOut, mOut, sOut)) {
        return false;
    }
    if (std::fabs(mOut[0] - 2.0f) > 1e-4f || std::fabs(sOut[0] - 1.0f) > 1e-4f) {
        return false;
    }
    std::vector<float> x2 = {1.0f, qnan, 3.0f};
    if (!RnUtRunDeviceCase(stream, cores, 1, 3, 1, x2, g1, b1, false, 1e-5f, yOut, mOut, sOut)) {
        return false;
    }
    return (std::fabs(mOut[0] - 2.0f) <= 1e-4f)
        && (std::fabs(sOut[0] - 1.0f) <= 1e-4f)
        && std::isnan(yOut[1]);
}

}

int main()
{
    if (!RnUtHostRoutingChecks()) {
        std::cerr << "UT host routing checks FAILED\n";
        return 1;
    }
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "UT ACL init FAILED\n";
        return 1;
    }
    aclrtStream stream = nullptr;
    int rc = 1;
    if (aclrtCreateStream(&stream) == ACL_SUCCESS) {
        int64_t cores = 20;
        if (aclrtGetDeviceInfo(0, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS || cores <= 0) {
            cores = 20;
        }
        rc = RnUtVerifyBasicAndNan(stream, cores) ? 0 : 1;
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(0);
    aclFinalize();
    std::cout << ((rc == 0) ? "RevinNorm UT PASSED\n" : "RevinNorm UT FAILED\n");
    return rc;
}

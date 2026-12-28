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
#include "acl/acl.h"
#include "sliding_window_gather_host.h"

namespace {

struct SwExampleBufs {
    void* devX = nullptr;
    void* devOut = nullptr;
    void* devIdx = nullptr;
    void* devWs = nullptr;
    aclrtStream stream = nullptr;
    bool devReady = false;
    bool aclReady = false;

    ~SwExampleBufs()
    {
        if (devWs != nullptr) {
            aclrtFree(devWs);
        }
        if (devIdx != nullptr) {
            aclrtFree(devIdx);
        }
        if (devOut != nullptr) {
            aclrtFree(devOut);
        }
        if (devX != nullptr) {
            aclrtFree(devX);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (devReady) {
            aclrtResetDevice(0);
        }
        if (aclReady) {
            aclFinalize();
        }
    }
};

bool SwVerifySample(
    const std::vector<float>& hostX, const std::vector<float>& hostOut,
    const std::vector<int32_t>& hostIdx, int64_t numWin, int64_t win, int64_t dimC,
    int64_t stride, int64_t dilation)
{
    for (int64_t p = 0; p < numWin; ++p) {
        for (int64_t w = 0; w < win; ++w) {
            const int64_t expectedRow = p * stride + w * dilation;
            const size_t idxPos = static_cast<size_t>(p * win + w);
            if (hostIdx[idxPos] != static_cast<int32_t>(expectedRow)) {
                return false;
            }
            for (int64_t c = 0; c < dimC; ++c) {
                const float got = hostOut[idxPos * static_cast<size_t>(dimC) + static_cast<size_t>(c)];
                const float ref = hostX[static_cast<size_t>(expectedRow * dimC + c)];
                if (std::fabs(got - ref) > 1e-6f) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool SwInitAcl(SwExampleBufs& env)
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return false;
    }
    env.aclReady = true;
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        return false;
    }
    env.devReady = true;
    return aclrtCreateStream(&env.stream) == ACL_SUCCESS;
}

bool SwLaunchDemo(
    SwExampleBufs& env, int64_t lenN, int64_t dimC, int64_t win,
    int64_t stride, int64_t dilation, int64_t numWin)
{
    qiji_sw_host::SwTensorView xView{env.devX, lenN, dimC, 0, 2, qiji_sw_host::SW_DTYPE_FP32};
    qiji_sw_host::SwTensorView outView{env.devOut, numWin, win, dimC, 3, qiji_sw_host::SW_DTYPE_FP32};
    qiji_sw_host::SwTensorView idxView{env.devIdx, numWin, win, 0, 2, qiji_sw_host::SW_DTYPE_FP32};
    uint64_t wsBytes = 0;
    qiji_sw_host::SwOpExecutor* exec = nullptr;
    if (aclnnSlidingWindowGatherGetWorkspaceSize(
            &xView, win, stride, dilation, &outView, &idxView, &wsBytes, &exec) != ACL_SUCCESS) {
        return false;
    }
    if (wsBytes > 0 && aclrtMalloc(&env.devWs, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        qiji_sw_host::SwDestroyExecutor(exec);
        return false;
    }
    if (aclnnSlidingWindowGather(env.devWs, wsBytes, exec, env.stream) != ACL_SUCCESS) {
        return false;
    }
    return aclrtSynchronizeStream(env.stream) == ACL_SUCCESS;
}

bool SwRunDemo(SwExampleBufs& env)
{
    constexpr int64_t lenN = 20;
    constexpr int64_t dimC = 2;
    constexpr int64_t win = 4;
    constexpr int64_t stride = 4;
    constexpr int64_t dilation = 1;
    constexpr int64_t numWin = 5;

    std::vector<float> hostX(static_cast<size_t>(lenN * dimC));
    for (size_t i = 0; i < hostX.size(); ++i) {
        hostX[i] = static_cast<float>(i) * 0.5f - 3.0f;
    }
    const size_t xBytes = hostX.size() * sizeof(float);
    const size_t outBytes = static_cast<size_t>(numWin * win * dimC) * sizeof(float);
    const size_t idxBytes = static_cast<size_t>(numWin * win) * sizeof(int32_t);
    if (aclrtMalloc(&env.devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&env.devOut, outBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&env.devIdx, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(env.devX, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    if (!SwLaunchDemo(env, lenN, dimC, win, stride, dilation, numWin)) {
        return false;
    }
    std::vector<float> hostOut(static_cast<size_t>(numWin * win * dimC), 0.0f);
    std::vector<int32_t> hostIdx(static_cast<size_t>(numWin * win), -1);
    if (aclrtMemcpy(hostOut.data(), outBytes, env.devOut, outBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        aclrtMemcpy(hostIdx.data(), idxBytes, env.devIdx, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    return SwVerifySample(hostX, hostOut, hostIdx, numWin, win, dimC, stride, dilation);
}

}

int main()
{
    SwExampleBufs env;
    if (!SwInitAcl(env)) {
        std::cerr << "ACL initialization failed" << std::endl;
        return 1;
    }
    if (!SwRunDemo(env)) {
        std::cerr << "SlidingWindowGather example failed" << std::endl;
        return 2;
    }
    std::cout << "SlidingWindowGather example passed" << std::endl;
    return 0;
}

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
#include "sliding_window_gather_host.h"

namespace {

struct SwUtCase {
    int64_t lenN;
    int64_t dimC;
    int64_t win;
    int64_t stride;
    int64_t dilation;
    int32_t expectedRoute;
};

struct SwUtBufGuard {
    void* dX = nullptr;
    void* dO = nullptr;
    void* dI = nullptr;
    void* dW = nullptr;

    ~SwUtBufGuard()
    {
        if (dW != nullptr) {
            aclrtFree(dW);
        }
        if (dI != nullptr) {
            aclrtFree(dI);
        }
        if (dO != nullptr) {
            aclrtFree(dO);
        }
        if (dX != nullptr) {
            aclrtFree(dX);
        }
    }
};

struct SwUtSession {
    aclrtStream stream = nullptr;
    bool devReady = false;
    bool aclReady = false;

    void Release()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
        if (devReady) {
            aclrtResetDevice(0);
            devReady = false;
        }
        if (aclReady) {
            aclFinalize();
            aclReady = false;
        }
    }

    ~SwUtSession() { Release(); }
};

bool SwCheckInvalidParams()
{
    qiji_sw_host::SwDispatchTiling t{};
    if (qiji_sw_host::SwPlanDispatch(10, 1, 0, 1, 1, 0, 40, true, true, true, &t) == ACL_SUCCESS) {
        return false;
    }
    if (qiji_sw_host::SwPlanDispatch(10, 1, 4, 0, 1, 0, 40, true, true, true, &t) == ACL_SUCCESS) {
        return false;
    }
    if (qiji_sw_host::SwPlanDispatch(10, 1, 4, 1, 0, 0, 40, true, true, true, &t) == ACL_SUCCESS) {
        return false;
    }
    const int64_t big = std::numeric_limits<int64_t>::max();
    if (qiji_sw_host::SwPlanDispatch(big, 1, big, 1, 2, 0, 40, true, true, true, &t) == ACL_SUCCESS) {
        return false;
    }
    if (qiji_sw_host::SwPlanDispatch(512, 1, 1024, 256, 1, 0, 40, true, true, true, &t) != ACL_SUCCESS) {
        return false;
    }
    return t.routeId == qiji_sw_host::SW_ROUTE_NOOP && t.numWin == 0;
}

bool SwCheckRouteSelection()
{
    const SwUtCase table[] = {
        {20, 2, 4, 4, 1, qiji_sw_host::SW_ROUTE_MIX_CPY},
        {32, 2, 4, 2, 1, qiji_sw_host::SW_ROUTE_MIX_G2D_W4},
        {10, 1, 3, 2, 4, qiji_sw_host::SW_ROUTE_MIX_G1D},
        {1000, 1, 8, 16, 1, qiji_sw_host::SW_ROUTE_MIX_SP8},
        {100000, 1, 8192, 8192, 1, qiji_sw_host::SW_ROUTE_CONTIG_2STG},
        {100000, 64, 256, 128, 1, qiji_sw_host::SW_ROUTE_HOV32K_3S},
        {1000, 13, 64, 32, 1, qiji_sw_host::SW_ROUTE_MED64_4C},
        {1000000, 1, 1024, 256, 1, qiji_sw_host::SW_ROUTE_OV4X_DBUF8},
        {128, 7, 5, 3, 2, qiji_sw_host::SW_ROUTE_FB_F32}
    };
    for (const SwUtCase& c : table) {
        qiji_sw_host::SwDispatchTiling t{};
        aclError err = qiji_sw_host::SwPlanDispatch(
            c.lenN, c.dimC, c.win, c.stride, c.dilation,
            qiji_sw_host::SW_DTYPE_FP32, 40, true, true, true, &t);
        if (err != ACL_SUCCESS || t.routeId != c.expectedRoute || t.blockDim < 1) {
            return false;
        }
    }
    qiji_sw_host::SwDispatchTiling fp16T{};
    aclError f16Err = qiji_sw_host::SwPlanDispatch(
        64, 4, 8, 4, 1, qiji_sw_host::SW_DTYPE_FP16, 40, true, true, true, &fp16T);
    return f16Err == ACL_SUCCESS && fp16T.routeId == qiji_sw_host::SW_ROUTE_FB_F16;
}

bool SwCompareHostResult(
    const SwUtCase& c, int64_t numWin,
    const std::vector<float>& hx, const std::vector<float>& ho, const std::vector<int32_t>& hi)
{
    for (int64_t p = 0; p < numWin; ++p) {
        for (int64_t w = 0; w < c.win; ++w) {
            const int64_t sr = p * c.stride + w * c.dilation;
            const size_t ip = static_cast<size_t>(p * c.win + w);
            if (hi[ip] != static_cast<int32_t>(sr)) {
                return false;
            }
            for (int64_t ch = 0; ch < c.dimC; ++ch) {
                const float g = ho[ip * static_cast<size_t>(c.dimC) + static_cast<size_t>(ch)];
                const float r = hx[static_cast<size_t>(sr * c.dimC + ch)];
                if (std::fabs(g - r) > 1e-6f) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool SwLaunchUtKernel(
    const SwUtCase& c, int64_t numWin, SwUtBufGuard& g, aclrtStream stream)
{
    qiji_sw_host::SwTensorView xv{g.dX, c.lenN, c.dimC, 0, 2, qiji_sw_host::SW_DTYPE_FP32};
    qiji_sw_host::SwTensorView ov{g.dO, numWin, c.win, c.dimC, 3, qiji_sw_host::SW_DTYPE_FP32};
    qiji_sw_host::SwTensorView iv{g.dI, numWin, c.win, 0, 2, qiji_sw_host::SW_DTYPE_FP32};
    uint64_t wsB = 0;
    qiji_sw_host::SwOpExecutor* ex = nullptr;
    if (aclnnSlidingWindowGatherGetWorkspaceSize(
            &xv, c.win, c.stride, c.dilation, &ov, &iv, &wsB, &ex) != ACL_SUCCESS) {
        return false;
    }
    if (wsB > 0 && aclrtMalloc(&g.dW, wsB, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        qiji_sw_host::SwDestroyExecutor(ex);
        return false;
    }
    if (aclnnSlidingWindowGather(g.dW, wsB, ex, stream) != ACL_SUCCESS) {
        return false;
    }
    return aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool SwVerifyCaseOnDevice(const SwUtCase& c, aclrtStream stream)
{
    const int64_t span = (c.win - 1) * c.dilation + 1;
    const int64_t numWin = (c.lenN >= span) ? ((c.lenN - span) / c.stride + 1) : 0;
    std::vector<float> hx(static_cast<size_t>(c.lenN * c.dimC));
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = static_cast<float>(static_cast<int64_t>(i % 97) - 48) * 0.25f;
    }
    const size_t xB = hx.size() * sizeof(float);
    const size_t oB = static_cast<size_t>(numWin * c.win * c.dimC) * sizeof(float);
    const size_t iB = static_cast<size_t>(numWin * c.win) * sizeof(int32_t);
    SwUtBufGuard g;
    if (aclrtMalloc(&g.dX, xB > 0 ? xB : 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&g.dO, oB > 0 ? oB : 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&g.dI, iB > 0 ? iB : 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (xB > 0 && aclrtMemcpy(g.dX, xB, hx.data(), xB, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    if (!SwLaunchUtKernel(c, numWin, g, stream)) {
        return false;
    }
    std::vector<float> ho(static_cast<size_t>(numWin * c.win * c.dimC), 0.0f);
    std::vector<int32_t> hi(static_cast<size_t>(numWin * c.win), -1);
    if (oB > 0) {
        if (aclrtMemcpy(ho.data(), oB, g.dO, oB, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            aclrtMemcpy(hi.data(), iB, g.dI, iB, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            return false;
        }
    }
    return SwCompareHostResult(c, numWin, hx, ho, hi);
}

}

int main()
{
    if (!SwCheckInvalidParams() || !SwCheckRouteSelection()) {
        std::cerr << "Host validation or route selection UT failed" << std::endl;
        return 1;
    }
    SwUtSession sess;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "ACL device init failed" << std::endl;
        return 2;
    }
    sess.aclReady = true;
    sess.devReady = true;
    if (aclrtCreateStream(&sess.stream) != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed" << std::endl;
        return 2;
    }
    const SwUtCase deviceCases[] = {
        {10, 1, 4, 3, 1, qiji_sw_host::SW_ROUTE_MIX_G1D},
        {20, 2, 4, 4, 1, qiji_sw_host::SW_ROUTE_MIX_CPY},
        {32, 2, 4, 2, 1, qiji_sw_host::SW_ROUTE_MIX_G2D_W4},
        {1000, 1, 8, 16, 1, qiji_sw_host::SW_ROUTE_MIX_SP8},
        {1000, 13, 64, 32, 1, qiji_sw_host::SW_ROUTE_MED64_4C},
        {512, 1, 1024, 256, 1, qiji_sw_host::SW_ROUTE_NOOP}
    };
    for (const SwUtCase& c : deviceCases) {
        if (!SwVerifyCaseOnDevice(c, sess.stream)) {
            std::cerr << "Device UT failed for N=" << c.lenN << " win=" << c.win << std::endl;
            return 3;
        }
    }
    std::cout << "All SlidingWindowGather C++ unit tests passed" << std::endl;
    return 0;
}

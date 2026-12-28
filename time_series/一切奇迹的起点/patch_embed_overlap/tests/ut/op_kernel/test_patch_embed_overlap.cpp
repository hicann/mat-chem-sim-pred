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
#include "patch_embed_overlap_host.h"

namespace {

struct UtRouteExpect {
    int64_t b;
    int64_t c;
    int64_t l;
    int64_t d;
    int64_t s;
    const char *pad;
    uint32_t expectRoute;
};

bool TestHostTilingRoutes()
{
    const UtRouteExpect cases[] = {
        {1, 1, 8, 4, 4, "zero", qiji_pe_host::PE_ROUTE_COPY_TINY},
        {1, 1, 2, 4, 2, "last", qiji_pe_host::PE_ROUTE_PAD_TINY},
        {2, 1, 10, 4, 3, "zero", qiji_pe_host::PE_ROUTE_GATHER_MICRO},
        {2, 1, 64, 8, 1, "zero", qiji_pe_host::PE_ROUTE_GATHER_SMALL},
        {8, 4, 512, 512, 512, "zero", qiji_pe_host::PE_ROUTE_COPY_QUAD4},
        {2048, 8, 336, 16, 8, "zero", qiji_pe_host::PE_ROUTE_RING_CYC},
        {64, 1, 2048, 32, 16, "zero", qiji_pe_host::PE_ROUTE_BAL2W},
        {5, 63, 97, 8, 3, "zero", qiji_pe_host::PE_ROUTE_PHASE_VRED},
        {3, 5, 37, 6, 4, "zero", qiji_pe_host::PE_ROUTE_GATHER_SMALL},
        {3, 5, 37, 5, 4, "zero", qiji_pe_host::PE_ROUTE_FALLBACK}
    };
    for (const auto &tc : cases) {
        qiji_pe_host::PeDispatchTiling td{};
        aclError rc = qiji_pe_host::ComputePeDispatchTiling(
            tc.b, tc.c, tc.l, tc.d, tc.s, tc.pad, 20, td);
        if (rc != ACL_SUCCESS || td.routeId != tc.expectRoute || td.blockDim == 0u) {
            std::cerr << "Route mismatch: got " << td.routeId
                      << " expected " << tc.expectRoute << "\n";
            return false;
        }
    }
    return true;
}

bool TestHostValidationGuards()
{
    qiji_pe_host::PeDispatchTiling td{};
    if (qiji_pe_host::ComputePeDispatchTiling(0, 1, 8, 4, 4, "zero", 20, td) == ACL_SUCCESS) {
        return false;
    }
    if (qiji_pe_host::ComputePeDispatchTiling(1, 1, 8, 0, 4, "zero", 20, td) == ACL_SUCCESS) {
        return false;
    }
    if (qiji_pe_host::ComputePeDispatchTiling(1, 1, 8, 4, 0, "zero", 20, td) == ACL_SUCCESS) {
        return false;
    }
    if (qiji_pe_host::ComputePeDispatchTiling(1, 1, 8, 4, 4, "bad", 20, td) == ACL_SUCCESS) {
        return false;
    }
    int64_t huge = std::numeric_limits<int64_t>::max() / 2;
    if (qiji_pe_host::ComputePeDispatchTiling(huge, huge, 8, 4, 4, "zero", 20, td) == ACL_SUCCESS) {
        return false;
    }
    return true;
}

bool VerifyDeviceOutput(
    const std::vector<float> &xHost, const std::vector<float> &zOut, const std::vector<int8_t> &mOut,
    int64_t rows, int64_t l, int64_t d, int64_t s, bool padLast)
{
    if (l < d) {
        for (int64_t r = 0; r < rows; ++r) {
            if (mOut[static_cast<size_t>(r)] != 0) {
                return false;
            }
            float fillVal = padLast ? xHost[static_cast<size_t>(r * l + l - 1)] : 0.0f;
            for (int64_t k = 0; k < d; ++k) {
                float ref = (k < l) ? xHost[static_cast<size_t>(r * l + k)] : fillVal;
                if (std::fabs(zOut[static_cast<size_t>(r * d + k)] - ref) > 1e-5f) {
                    return false;
                }
            }
        }
        return true;
    }
    if (s == 0 || s < 0) {
        return false;
    }
    int64_t numP = (s == 0) ? 0 : ((l - d) / s + 1);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t p = 0; p < numP; ++p) {
            if (mOut[static_cast<size_t>(r * numP + p)] != 1) {
                return false;
            }
            for (int64_t k = 0; k < d; ++k) {
                float ref = xHost[static_cast<size_t>(r * l + p * s + k)];
                if (std::fabs(zOut[static_cast<size_t>((r * numP + p) * d + k)] - ref) > 1e-5f) {
                    return false;
                }
            }
        }
    }
    return true;
}

struct UtDevBuf {
    void *addr = nullptr;
    ~UtDevBuf()
    {
        if (addr != nullptr) {
            aclrtFree(addr);
        }
    }
};

bool ExecUtKernel(
    aclrtStream stream,
    qiji_pe_host::PeTensorDesc &tx,
    qiji_pe_host::PeTensorDesc &tz,
    qiji_pe_host::PeTensorDesc &tm,
    int64_t d, int64_t s, const char *pad)
{
    uint64_t wsBytes = 0;
    qiji_pe_host::PeExecutor *exec = nullptr;
    if (aclnnPatchEmbedOverlapGetWorkspaceSize(&tx, d, s, pad, &tz, &tm, &wsBytes, &exec) != ACL_SUCCESS) {
        return false;
    }
    UtDevBuf dWs;
    if (aclrtMalloc(&dWs.addr, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        aclnnPatchEmbedOverlapDestroyExecutor(exec);
        return false;
    }
    aclError st = aclnnPatchEmbedOverlap(dWs.addr, wsBytes, exec, stream);
    aclnnPatchEmbedOverlapDestroyExecutor(exec);
    return st == ACL_SUCCESS && aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool RunDeviceUtCase(
    aclrtStream stream,
    int64_t b, int64_t c, int64_t l, int64_t d, int64_t s, const char *pad)
{
    if (s == 0 || s < 0 || d <= 0) {
        return false;
    }
    int64_t numP = (l < d) ? 1 : (((s == 0) ? 0 : (l - d) / s) + 1);
    size_t xLen = static_cast<size_t>(b * c * l);
    size_t zLen = static_cast<size_t>(b * c * numP * d);
    size_t mLen = static_cast<size_t>(b * c * numP);
    std::vector<float> xHost(xLen);
    for (size_t i = 0; i < xLen; ++i) {
        xHost[i] = static_cast<float>(static_cast<int64_t>(i) % 31) * 0.125f - 1.0f;
    }
    UtDevBuf dX;
    UtDevBuf dZ;
    UtDevBuf dM;
    if (aclrtMalloc(&dX.addr, xLen * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&dZ.addr, zLen * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&dM.addr, mLen * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(dX.addr, xLen * sizeof(float), xHost.data(),
                    xLen * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    qiji_pe_host::PeTensorDesc tx{dX.addr, {b, c, l, 0}, 3, 0};
    qiji_pe_host::PeTensorDesc tz{dZ.addr, {b, c, numP, d}, 4, 0};
    qiji_pe_host::PeTensorDesc tm{dM.addr, {b, c, numP, 0}, 3, 3};
    if (!ExecUtKernel(stream, tx, tz, tm, d, s, pad)) {
        return false;
    }
    std::vector<float> zOut(zLen, 0.0f);
    std::vector<int8_t> mOut(mLen, -1);
    if (aclrtMemcpy(zOut.data(), zLen * sizeof(float), dZ.addr,
                    zLen * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        aclrtMemcpy(mOut.data(), mLen * sizeof(int8_t), dM.addr,
                    mLen * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    return VerifyDeviceOutput(xHost, zOut, mOut, b * c, l, d, s, pad[0] == 'l');
}

}

int main()
{
    if (!TestHostTilingRoutes() || !TestHostValidationGuards()) {
        std::cerr << "Host tiling/validation UT FAILED\n";
        return 1;
    }
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "ACL init FAILED\n";
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }
    bool ok = RunDeviceUtCase(stream, 1, 1, 8, 4, 4, "zero") &&
        RunDeviceUtCase(stream, 2, 1, 10, 4, 3, "zero") &&
        RunDeviceUtCase(stream, 1, 1, 2, 4, 2, "last") &&
        RunDeviceUtCase(stream, 1, 1, 3, 8, 2, "zero") &&
        RunDeviceUtCase(stream, 3, 5, 37, 6, 4, "zero") &&
        RunDeviceUtCase(stream, 5, 63, 97, 8, 3, "zero") &&
        RunDeviceUtCase(stream, 8, 4, 512, 512, 512, "zero");
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (!ok) {
        std::cerr << "Device UT FAILED\n";
        return 1;
    }
    std::cout << "PatchEmbedOverlap UT PASSED\n";
    return 0;
}

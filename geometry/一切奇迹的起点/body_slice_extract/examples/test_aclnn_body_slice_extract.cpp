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
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "body_slice_extract_host.h"
#include "body_slice_extract_tiling.h"

namespace {

struct AclRuntimeGuard {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    bool inited = false;
    bool devSet = false;
    std::vector<void*> ptrs;

    bool Start(int32_t dev)
    {
        deviceId = dev;
        if (aclInit(nullptr) != ACL_SUCCESS) {
            return false;
        }
        inited = true;
        if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
            return false;
        }
        devSet = true;
        return aclrtCreateStream(&stream) == ACL_SUCCESS;
    }

    void* Alloc(size_t bytes)
    {
        void* p = nullptr;
        size_t req = (bytes == 0U) ? 1U : bytes;
        if (aclrtMalloc(&p, req, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return nullptr;
        }
        ptrs.push_back(p);
        return p;
    }

    ~AclRuntimeGuard()
    {
        for (void* p : ptrs) {
            aclrtFree(p);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (devSet) {
            aclrtResetDevice(deviceId);
        }
        if (inited) {
            aclFinalize();
        }
    }
};

template <typename T>
void* UploadVec(AclRuntimeGuard& rt, const std::vector<T>& host)
{
    const size_t bytes = host.size() * sizeof(T);
    void* dev = rt.Alloc(bytes);
    if (dev == nullptr) {
        return nullptr;
    }
    if (aclrtMemcpy(dev, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return nullptr;
    }
    return dev;
}

bool CheckClose(const std::vector<float>& actual, const std::vector<float>& expected)
{
    if (actual.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0U; i < actual.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1e-5F) {
            return false;
        }
    }
    return true;
}

bool RunDirectExample(AclRuntimeGuard& rt)
{
    std::vector<float> xHost(64U, 0.0F);
    for (size_t i = 0U; i < xHost.size(); ++i) {
        xHost[i] = static_cast<float>(i);
    }
    const std::vector<int32_t> startsHost = {1, 1, 1};
    const std::vector<int32_t> sizesHost = {2, 2, 2};
    const std::vector<int32_t> stepsHost = {1, 1, 1};
    void* xDev = UploadVec(rt, xHost);
    void* stDev = UploadVec(rt, startsHost);
    void* szDev = UploadVec(rt, sizesHost);
    void* spDev = UploadVec(rt, stepsHost);
    void* yDev = rt.Alloc(8U * sizeof(float));
    const uint64_t wsSize = aclnnBodySliceExtractGetWorkspaceSize(1, 4, 4, 4, 2, 2, 2);
    void* wsDev = rt.Alloc(static_cast<size_t>(wsSize));
    if (xDev == nullptr || stDev == nullptr || szDev == nullptr || spDev == nullptr) {
        return false;
    }
    if (yDev == nullptr || wsDev == nullptr) {
        return false;
    }
    int32_t ret = aclnnBodySliceExtract(
        xDev, stDev, szDev, spDev, yDev,
        1, 4, 4, 4, 2, 2, 2,
        bs_tiling::kBsDtypeFp32, "crop", 0.0F, wsDev, wsSize, rt.stream);
    if (ret != ACL_SUCCESS || aclrtSynchronizeStream(rt.stream) != ACL_SUCCESS) {
        return false;
    }
    std::vector<float> yHost(8U, 0.0F);
    if (aclrtMemcpy(yHost.data(), yHost.size() * sizeof(float), yDev,
                    yHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    const std::vector<float> expected = {21.0F, 22.0F, 25.0F, 26.0F, 37.0F, 38.0F, 41.0F, 42.0F};
    return CheckClose(yHost, expected);
}

}

int main(int argc, char** argv)
{
    int32_t devId = 0;
    if (argc >= 2) {
        devId = std::atoi(argv[1]);
        if (devId < 0) {
            return 1;
        }
    }
    AclRuntimeGuard rt;
    if (!rt.Start(devId) || !RunDirectExample(rt)) {
        std::fprintf(stderr, "BodySliceExtract example failed\n");
        return 1;
    }
    std::puts("BodySliceExtract example passed");
    return 0;
}

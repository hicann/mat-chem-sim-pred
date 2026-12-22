/*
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
#include <vector>

#include "acl/acl.h"
#include "../op_host/gated_deltanet_chunk_scan_host.h"

namespace {
struct DeviceBuffers {
    void* ptrs[8]{nullptr};

    bool Allocate(const size_t byteSizes[8])
    {
        for (int i = 0; i < 8; ++i) {
            if (aclrtMalloc(&ptrs[i], byteSizes[i], ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                return false;
            }
        }
        return true;
    }

    ~DeviceBuffers()
    {
        for (int i = 0; i < 8; ++i) {
            if (ptrs[i] != nullptr) {
                aclrtFree(ptrs[i]);
            }
        }
    }
};

int RunSmokeOnStream(aclrtStream stream)
{
    const int64_t b = 1, h = 1, l = 2, d = 8;
    std::vector<float> hQ(b * h * l * d, 0.0f), hK(b * h * l * d, 0.0f);
    std::vector<float> hV(b * h * l * d, 1.5f), hAlpha(b * h * l, 1.0f), hBeta(b * h * l, 1.0f);
    std::vector<float> hInit(b * h * d * d, 0.0f), hOut(b * h * l * d, 0.0f), hFinal(b * h * d * d, 0.0f);
    hQ[0] = 1.0f;
    hK[0] = 1.0f;
    hQ[d] = 1.0f;
    hK[d] = 1.0f;

    const size_t bytes[8] = {
        hQ.size() * sizeof(float), hK.size() * sizeof(float), hV.size() * sizeof(float),
        hAlpha.size() * sizeof(float), hBeta.size() * sizeof(float), hInit.size() * sizeof(float),
        hOut.size() * sizeof(float), hFinal.size() * sizeof(float)};
    DeviceBuffers dev;
    if (!dev.Allocate(bytes)) {
        return 1;
    }
    const float* hostIn[6] = {hQ.data(), hK.data(), hV.data(), hAlpha.data(), hBeta.data(), hInit.data()};
    for (int i = 0; i < 6; ++i) {
        aclrtMemcpy(dev.ptrs[i], bytes[i], hostIn[i], bytes[i], ACL_MEMCPY_HOST_TO_DEVICE);
    }
    const int32_t ret = aclnnGatedDeltanetChunkScan(
        dev.ptrs[0], dev.ptrs[1], dev.ptrs[2], dev.ptrs[3], dev.ptrs[4], dev.ptrs[5],
        dev.ptrs[6], dev.ptrs[7], b, h, l, d, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hOut.data(), bytes[6], dev.ptrs[6], bytes[6], ACL_MEMCPY_DEVICE_TO_HOST);
    return (ret == ACL_SUCCESS && std::fabs(hOut[0] - 1.5f) < 1e-4f) ? 0 : 1;
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    int32_t deviceId = 0;
    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }
    const int status = RunSmokeOnStream(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return status;
}

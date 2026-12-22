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
#include "../op_host/moirai2_partial_rotary_qk_fused_host.h"

namespace {

bool RunSmokeCase(aclrtStream stream)
{
    const int64_t b = 1, h = 1, l = 1, d = 16, r = 8, t = 4;
    std::vector<float> hQuery(16, 1.0f);
    std::vector<float> hKey(16, 2.0f);
    std::vector<float> hCos(t * r, 0.0f);
    std::vector<float> hSin(t * r, 1.0f);
    std::vector<int64_t> hSeq = {2};
    std::vector<float> hQueryOut(16, 0.0f);
    std::vector<float> hKeyOut(16, 0.0f);

    void *dQ = nullptr, *dK = nullptr, *dCos = nullptr, *dSin = nullptr;
    void *dSeq = nullptr, *dQOut = nullptr, *dKOut = nullptr;
    aclrtMalloc(&dQ, hQuery.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dK, hKey.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dCos, hCos.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dSin, hSin.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dSeq, hSeq.size() * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dQOut, hQueryOut.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dKOut, hKeyOut.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(dQ, 64, hQuery.data(), 64, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dK, 64, hKey.data(), 64, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dCos, 128, hCos.data(), 128, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dSin, 128, hSin.data(), 128, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dSeq, 8, hSeq.data(), 8, ACL_MEMCPY_HOST_TO_DEVICE);

    const int32_t ret = aclnnMoirai2PartialRotaryQkFused(
        dQ, dK, dCos, dSin, dSeq, dQOut, dKOut, b, h, l, d, r, t, nullptr, 0ULL, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hQueryOut.data(), 64, dQOut, 64, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hKeyOut.data(), 64, dKOut, 64, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dQ); aclrtFree(dK); aclrtFree(dCos); aclrtFree(dSin);
    aclrtFree(dSeq); aclrtFree(dQOut); aclrtFree(dKOut);
    return (ret == ACL_SUCCESS) && (std::fabs(hQueryOut[0] + 1.0f) < 1e-5f) &&
           (std::fabs(hQueryOut[1] - 1.0f) < 1e-5f) && (std::fabs(hQueryOut[12] - 1.0f) < 1e-5f) &&
           (std::fabs(hKeyOut[0] + 2.0f) < 1e-5f);
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    const int32_t deviceId = 0;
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
    const bool ok = RunSmokeCase(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ok ? 0 : 1;
}

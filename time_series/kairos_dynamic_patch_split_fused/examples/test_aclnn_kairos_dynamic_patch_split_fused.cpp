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
#include "../op_host/kairos_dynamic_patch_split_fused_host.h"

namespace {

struct SmokeBuffers {
    void* x = nullptr;
    void* mask = nullptr;
    void* size = nullptr;
    void* weights = nullptr;
    void* indices = nullptr;
    void* divide = nullptr;
    void* xOut = nullptr;
    void* maskOut = nullptr;
    void* sizeOut = nullptr;
    void* weightsOut = nullptr;
    void* indicesOut = nullptr;
};

void AllocateBuffers(SmokeBuffers& buf)
{
    aclrtMalloc(&buf.x, 2 * 8 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.mask, 2 * 8 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.size, 2 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.weights, 2 * 3 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.indices, 2 * 3 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.divide, 2 * sizeof(uint8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.xOut, 3 * 8 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.maskOut, 3 * 8 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.sizeOut, 3 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.weightsOut, 3 * 3 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.indicesOut, 3 * 3 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
}

void FreeBuffers(SmokeBuffers& buf)
{
    aclrtFree(buf.x); aclrtFree(buf.mask); aclrtFree(buf.size);
    aclrtFree(buf.weights); aclrtFree(buf.indices); aclrtFree(buf.divide);
    aclrtFree(buf.xOut); aclrtFree(buf.maskOut); aclrtFree(buf.sizeOut);
    aclrtFree(buf.weightsOut); aclrtFree(buf.indicesOut);
}

bool RunSmokeCase(aclrtStream stream)
{
    std::vector<float> hX(16, 1.0f), hMask(16, 1.0f), hW(6, 0.5f);
    std::vector<int64_t> hSize = {8, 8}, hIdx = {0, 1, 2, 2, 1, 0}, hSizeOut(3, -1);
    std::vector<uint8_t> hDiv = {1, 0};
    for (int i = 0; i < 16; ++i) {
        hX[i] = static_cast<float>(i + 1);
    }

    SmokeBuffers buf;
    AllocateBuffers(buf);
    aclrtMemcpy(buf.x, 64, hX.data(), 64, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.mask, 64, hMask.data(), 64, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.size, 16, hSize.data(), 16, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.weights, 24, hW.data(), 24, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.indices, 48, hIdx.data(), 48, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.divide, 2, hDiv.data(), 2, ACL_MEMCPY_HOST_TO_DEVICE);

    const int32_t ret = aclnnKairosDynamicPatchSplitFused(
        buf.x, buf.mask, buf.size, buf.weights, buf.indices, buf.divide,
        buf.xOut, buf.maskOut, buf.sizeOut, buf.weightsOut, buf.indicesOut,
        1, 2, 3, 8, 3, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hSizeOut.data(), 24, buf.sizeOut, 24, ACL_MEMCPY_DEVICE_TO_HOST);
    FreeBuffers(buf);
    return (ret == ACL_SUCCESS) && (hSizeOut[0] == 4) && (hSizeOut[1] == 4) && (hSizeOut[2] == 8);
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

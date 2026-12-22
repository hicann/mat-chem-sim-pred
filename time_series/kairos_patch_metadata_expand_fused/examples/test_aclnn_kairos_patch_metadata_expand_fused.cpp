/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "../op_host/kairos_patch_metadata_expand_fused_host.h"

namespace {

struct SmokeBuffers {
    void* parent = nullptr;
    void* pos = nullptr;
    void* routing = nullptr;
    void* divide = nullptr;
    void* outParent = nullptr;
    void* outPos = nullptr;
    void* outRouting = nullptr;
};

void AllocateBuffers(SmokeBuffers& buf)
{
    aclrtMalloc(&buf.parent, 2 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.pos, 4 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.routing, 2 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.divide, 2 * sizeof(uint8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.outParent, 4 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.outPos, 8 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.outRouting, 4 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
}

void FreeBuffers(SmokeBuffers& buf)
{
    aclrtFree(buf.parent); aclrtFree(buf.pos); aclrtFree(buf.routing);
    aclrtFree(buf.divide); aclrtFree(buf.outParent);
    aclrtFree(buf.outPos); aclrtFree(buf.outRouting);
}

bool RunSmokeCase(aclrtStream stream)
{
    std::vector<int64_t> hParent = {0, 1}, hPos = {0, 128, 0, 128}, hRout = {2, 0};
    std::vector<uint8_t> hDiv = {1, 0};
    std::vector<int64_t> hOutParent(4, 0), hOutPos(8, -1);

    SmokeBuffers buf;
    AllocateBuffers(buf);
    aclrtMemcpy(buf.parent, 16, hParent.data(), 16, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.pos, 32, hPos.data(), 32, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.routing, 16, hRout.data(), 16, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.divide, 2, hDiv.data(), 2, ACL_MEMCPY_HOST_TO_DEVICE);

    const int32_t ret = aclnnKairosPatchMetadataExpandFused(
        buf.parent, buf.pos, buf.routing, buf.divide,
        buf.outParent, buf.outPos, buf.outRouting, 1, 2, 4, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hOutParent.data(), 32, buf.outParent, 32, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hOutPos.data(), 64, buf.outPos, 64, ACL_MEMCPY_DEVICE_TO_HOST);
    FreeBuffers(buf);
    return (ret == ACL_SUCCESS) && (hOutParent[0] == 0) && (hOutParent[1] == 0) &&
           (hOutParent[2] == 1) && (hOutParent[3] == -1) && (hOutPos[1] == 64);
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

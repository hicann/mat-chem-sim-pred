/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "patch_embed_overlap_host.h"

#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
struct SmokeResources
{
    aclrtStream stream = nullptr;
    void* devX = nullptr;
    void* devZ = nullptr;
    void* devM = nullptr;
    bool devSet = false;

    bool Init()
    {
        if (aclrtSetDevice(0) != ACL_SUCCESS)
        {
            return false;
        }
        devSet = true;
        if (aclrtCreateStream(&stream) != ACL_SUCCESS)
        {
            return false;
        }
        const bool allocOk = (aclrtMalloc(&devX, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
                             (aclrtMalloc(&devZ, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
                             (aclrtMalloc(&devM, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
        return allocOk;
    }

    void Cleanup()
    {
        if (devM != nullptr)
        {
            aclrtFree(devM);
        }
        if (devZ != nullptr)
        {
            aclrtFree(devZ);
        }
        if (devX != nullptr)
        {
            aclrtFree(devX);
        }
        if (stream != nullptr)
        {
            aclrtDestroyStream(stream);
        }
        if (devSet)
        {
            aclrtResetDevice(0);
        }
    }
};

bool VerifySmokeOutput(const std::vector<float>& hostX, const std::vector<float>& hostZ,
                       const std::vector<uint8_t>& hostM)
{
    for (size_t i = 0; i < 8; ++i)
    {
        if (hostZ[i] != hostX[i])
        {
            return false;
        }
    }
    return hostM[0] == 1U && hostM[1] == 1U;
}

int RunSmokeTest()
{
    SmokeResources res{};
    std::vector<float> hostX{0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F};
    std::vector<float> hostZ(8, -1.0F);
    std::vector<uint8_t> hostM(2, 0U);
    int status = 1;

    const bool ready = res.Init() &&
                       (aclrtMemcpy(res.devX, 32, hostX.data(), 32, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                       (aclnnPatchEmbedOverlapDirect(res.devX, res.devZ, res.devM, 1, 1, 8, 4, 4, 0, res.stream) ==
                        ACL_SUCCESS) &&
                       (aclrtSynchronizeStream(res.stream) == ACL_SUCCESS);
    if (ready)
    {
        const bool copyBack = (aclrtMemcpy(hostZ.data(), 32, res.devZ, 32, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
                              (aclrtMemcpy(hostM.data(), 2, res.devM, 2, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        if (copyBack && VerifySmokeOutput(hostX, hostZ, hostM))
        {
            status = 0;
            std::puts("PASS: patch_embed_overlap direct smoke passed");
        }
    }
    res.Cleanup();
    return status;
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    const int status = RunSmokeTest();
    aclFinalize();
    return status;
}

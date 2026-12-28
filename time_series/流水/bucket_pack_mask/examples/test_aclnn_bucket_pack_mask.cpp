/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bucket_pack_mask_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct DirectSmokeEnv
{
    aclrtStream stream = nullptr;
    void* dS = nullptr;
    void* dO = nullptr;
    void* dP = nullptr;
    void* dM = nullptr;
    void* dI = nullptr;
    void* dC = nullptr;
    bool devSet = false;
};

static bool AllocDeviceBuffers(DirectSmokeEnv& env)
{
    const bool ok0 = (aclrtMalloc(&env.dS, 64, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
                     (aclrtMalloc(&env.dO, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
                     (aclrtMalloc(&env.dP, 128, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    const bool ok1 = (aclrtMalloc(&env.dM, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
                     (aclrtMalloc(&env.dI, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
                     (aclrtMalloc(&env.dC, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    return ok0 && ok1;
}

static void CleanupEnv(DirectSmokeEnv& env)
{
    void* bufs[6] = {env.dC, env.dI, env.dM, env.dP, env.dO, env.dS};
    for (void* ptr : bufs)
    {
        if (ptr != nullptr)
        {
            aclrtFree(ptr);
        }
    }
    if (env.stream != nullptr)
    {
        aclrtDestroyStream(env.stream);
    }
    if (env.devSet)
    {
        aclrtResetDevice(0);
    }
}

static int RunDirectSmoke(DirectSmokeEnv& env)
{
    std::vector<float> hS(16);
    for (int i = 0; i < 16; ++i)
    {
        hS[static_cast<size_t>(i)] = static_cast<float>(i + 1);
    }
    std::vector<int32_t> hO{0, 3, 8, 10, 16};
    std::vector<int32_t> hC(2, 0);
    std::vector<int64_t> bounds{4, 8};

    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        return 1;
    }
    env.devSet = true;
    if (aclrtCreateStream(&env.stream) != ACL_SUCCESS || !AllocDeviceBuffers(env))
    {
        return 1;
    }
    const bool copyInOk =
        (aclrtMemcpy(env.dS, 64, hS.data(), 64, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
        (aclrtMemcpy(env.dO, 20, hO.data(), 20, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    if (!copyInOk)
    {
        return 1;
    }
    const int32_t rc = aclnnBucketPackMaskDirect(
        env.dS, env.dO, env.dP, env.dM, env.dI, env.dC,
        16, 1, 4, 2, 11, false, bounds.data(), 2, 0.0F, env.stream);
    if (rc != ACL_SUCCESS || aclrtSynchronizeStream(env.stream) != ACL_SUCCESS)
    {
        return 1;
    }
    if (aclrtMemcpy(hC.data(), 8, env.dC, 8, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return 1;
    }
    if (hC[0] == 5 && hC[1] == 11)
    {
        std::puts("PASS: bucket_pack_mask direct smoke passed");
        return 0;
    }
    return 1;
}

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    DirectSmokeEnv env{};
    const int status = RunDirectSmoke(env);
    CleanupEnv(env);
    aclFinalize();
    return status;
}

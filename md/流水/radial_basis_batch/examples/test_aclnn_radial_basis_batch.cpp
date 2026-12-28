/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_host.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <acl/acl.h>

namespace
{
struct RbfSmokeCtx
{
    bool devSet = false;
    aclrtStream stream = nullptr;
    void* dd = nullptr;
    void* di = nullptr;
    void* doBuf = nullptr;
};

bool InitSmokeBuffers(RbfSmokeCtx& res)
{
    std::vector<float> hd{1.0F, 5.5F, 2.0F, 0.2F};
    std::vector<int32_t> hi{0, 1, -1, 2};
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        return false;
    }
    res.devSet = true;
    if (aclrtCreateStream(&res.stream) != ACL_SUCCESS)
    {
        return false;
    }
    const bool allocOk =
        aclrtMalloc(&res.dd, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&res.di, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&res.doBuf, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (!allocOk)
    {
        return false;
    }
    const bool copyOk =
        aclrtMemcpy(res.dd, 16, hd.data(), 16, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(res.di, 16, hi.data(), 16, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    return copyOk;
}

bool ExecuteAndVerifySmoke(const RbfSmokeCtx& res)
{
    if (aclnnRadialBasisBatchDirect(res.dd, res.di, res.doBuf, 4, 5.0F, 0.5F, 2, 5, 0U, res.stream) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtSynchronizeStream(res.stream) != ACL_SUCCESS)
    {
        return false;
    }
    std::vector<float> ho(4 * 2, -1.0F);
    if (aclrtMemcpy(ho.data(), 32, res.doBuf, 32, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool maskedZero = (ho[2] == 0.0F && ho[3] == 0.0F && ho[4] == 0.0F && ho[5] == 0.0F);
    return maskedZero && std::isfinite(ho[0]);
}

void CleanupSmoke(RbfSmokeCtx& res)
{
    if (res.doBuf != nullptr)
    {
        aclrtFree(res.doBuf);
    }
    if (res.di != nullptr)
    {
        aclrtFree(res.di);
    }
    if (res.dd != nullptr)
    {
        aclrtFree(res.dd);
    }
    if (res.stream != nullptr)
    {
        aclrtDestroyStream(res.stream);
    }
    if (res.devSet)
    {
        aclrtResetDevice(0);
    }
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    int status = 1;
    RbfSmokeCtx res;
    if (InitSmokeBuffers(res) && ExecuteAndVerifySmoke(res))
    {
        status = 0;
        std::puts("PASS: radial_basis_batch direct smoke passed");
    }
    CleanupSmoke(res);
    aclFinalize();
    return status;
}

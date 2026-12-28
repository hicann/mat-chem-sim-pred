/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
struct SmokeResources
{
    aclrtStream stream = nullptr;
    void* da = nullptr;
    void* db = nullptr;
    void* dw = nullptr;
    void* dp = nullptr;
    void* doBuf = nullptr;
    bool devSet = false;
};

bool AllocAndUploadInputs(SmokeResources& r, const std::vector<float>& ha, const std::vector<float>& hb,
                          const std::vector<float>& hw, const std::vector<int32_t>& hp)
{
    if (aclrtMalloc(&r.da, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&r.db, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&r.dw, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtMalloc(&r.dp, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&r.doBuf, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtMemcpy(r.da, 4, ha.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(r.db, 4, hb.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtMemcpy(r.dw, 4, hw.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(r.dp, 16, hp.data(), 16, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
    {
        return false;
    }
    return true;
}

void CleanupSmokeResources(SmokeResources& r)
{
    if (r.doBuf != nullptr) aclrtFree(r.doBuf);
    if (r.dp != nullptr) aclrtFree(r.dp);
    if (r.dw != nullptr) aclrtFree(r.dw);
    if (r.db != nullptr) aclrtFree(r.db);
    if (r.da != nullptr) aclrtFree(r.da);
    if (r.stream != nullptr) aclrtDestroyStream(r.stream);
    if (r.devSet) aclrtResetDevice(0);
}

int RunDirectSmoke(SmokeResources& r)
{
    std::vector<float> ha{3.0F};
    std::vector<float> hb{4.0F};
    std::vector<float> hw{2.0F};
    std::vector<float> ho(1, 0.0F);
    std::vector<int32_t> hp{0, 0, 0, 0};

    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    r.devSet = true;
    if (aclrtCreateStream(&r.stream) != ACL_SUCCESS) return 1;
    if (!AllocAndUploadInputs(r, ha, hb, hw, hp)) return 1;
    if (aclnnCgTensorProductDirect(r.da, r.db, r.dw, r.dp, r.doBuf, 1, 1, 1, 1, 1, 1, 0, 0, r.stream) != ACL_SUCCESS)
    {
        return 1;
    }
    if (aclrtSynchronizeStream(r.stream) != ACL_SUCCESS) return 1;
    if (aclrtMemcpy(ho.data(), 4, r.doBuf, 4, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) return 1;
    if (std::fabs(ho[0] - 24.0F) < 1e-4F)
    {
        std::puts("PASS: cg_tensor_product direct smoke passed");
        return 0;
    }
    return 1;
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    SmokeResources res;
    const int status = RunDirectSmoke(res);
    CleanupSmokeResources(res);
    aclFinalize();
    return status;
}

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
#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "revin_norm_host.h"

namespace
{

bool RunBasicCheck(aclrtStream stream)
{
    const std::vector<float> hostX = {1.0F, 3.0F};
    void* xDev = nullptr;
    void* yDev = nullptr;
    void* mDev = nullptr;
    void* sDev = nullptr;
    bool ok = aclrtMalloc(&xDev, 8U, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&yDev, 8U, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&mDev, 4U, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&sDev, 4U, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok)
    {
        ok = aclrtMemcpy(xDev, 8U, hostX.data(), 8U, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclnnRevinNorm(xDev, nullptr, nullptr, 1, 2, 1, yDev, mDev, sDev, 1e-5F, false, stream) == ACL_SUCCESS;
    }
    std::vector<float> y(2, 0.0F);
    float meanVal = 0.0F;
    float stdVal = 0.0F;
    if (ok)
    {
        ok = aclrtMemcpy(y.data(), 8U, yDev, 8U, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
             aclrtMemcpy(&meanVal, 4U, mDev, 4U, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
             aclrtMemcpy(&stdVal, 4U, sDev, 4U, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    (void)aclrtFree(xDev);
    (void)aclrtFree(yDev);
    (void)aclrtFree(mDev);
    (void)aclrtFree(sDev);
    const float expectY0 = -1.0F / (1.0F + 1e-5F);
    const float expectY1 = 1.0F / (1.0F + 1e-5F);
    return ok && std::fabs(meanVal - 2.0F) < 1e-6F && std::fabs(stdVal - 1.0F) < 1e-6F &&
           std::fabs(y[0] - expectY0) < 1e-5F && std::fabs(y[1] - expectY1) < 1e-5F;
}

}  // namespace

int main(int argc, char** argv)
{
    const int32_t deviceId = (argc > 1) ? static_cast<int32_t>(std::strtol(argv[1], nullptr, 10)) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS)
    {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }
    const bool ok = RunBasicCheck(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: revin_norm direct example failed\n";
        return 1;
    }
    std::cout << "PASS: revin_norm direct example matched reference\n";
    return 0;
}

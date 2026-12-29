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
#include "spherical_harmonics_ylm_host.h"

namespace
{

bool RunDemoCase(aclrtStream stream)
{
    const std::vector<float> dirs = {0.8F, 0.6F, 0.0F};
    void* dDev = nullptr;
    void* yDev = nullptr;
    bool ok = aclrtMalloc(&dDev, dirs.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&yDev, 4U * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok)
    {
        ok = aclrtMemcpy(dDev, dirs.size() * sizeof(float), dirs.data(), dirs.size() * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclnnSphericalHarmonicsYlm(dDev, 1, 1, yDev, stream) == ACL_SUCCESS;
    }
    std::vector<float> got(4, 0.0F);
    if (ok)
    {
        ok = aclrtMemcpy(got.data(), got.size() * sizeof(float), yDev, got.size() * sizeof(float),
                         ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    if (dDev != nullptr) (void)aclrtFree(dDev);
    if (yDev != nullptr) (void)aclrtFree(yDev);
    return ok && std::fabs(got[0] - 0.2820948F) < 1e-5F && std::fabs(got[1] - 0.2931615F) < 1e-5F &&
           std::fabs(got[2]) < 1e-5F && std::fabs(got[3] - 0.3908820F) < 1e-5F;
}

}  // namespace

int main(int argc, char** argv)
{
    const int32_t deviceId = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS)
    {
        std::cerr << "Failed to initialize ACL device " << deviceId << '\n';
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }
    const bool ok = RunDemoCase(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: SphericalHarmonicsYlm example mismatch\n";
        return 1;
    }
    std::cout << "PASS: SphericalHarmonicsYlm example matched reference\n";
    return 0;
}

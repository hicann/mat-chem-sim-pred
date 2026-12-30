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
#include "cg_tensor_product_host.h"

namespace
{

bool RunDemoCase(aclrtStream stream)
{
    const std::vector<float> a = {1.0F, 2.0F, 3.0F};
    const std::vector<float> b = {0.5F};
    const std::vector<float> w = {1.0F, 0.0F, 0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 0.0F, 3.0F,
                                  1.0F, 0.0F, 0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 0.0F, 3.0F};
    const std::vector<int32_t> path = {1, 0, 0, 0, 1, 0, 0, 0};
    void* aDev = nullptr;
    void* bDev = nullptr;
    void* wDev = nullptr;
    void* pDev = nullptr;
    void* oDev = nullptr;
    bool ok = aclrtMalloc(&aDev, a.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&bDev, b.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&wDev, w.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&pDev, path.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&oDev, 3U * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok)
    {
        ok = aclrtMemcpy(aDev, a.size() * sizeof(float), a.data(), a.size() * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclrtMemcpy(bDev, b.size() * sizeof(float), b.data(), b.size() * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclrtMemcpy(wDev, w.size() * sizeof(float), w.data(), w.size() * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclrtMemcpy(pDev, path.size() * sizeof(int32_t), path.data(), path.size() * sizeof(int32_t),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclnnCgTensorProduct(aDev, bDev, wDev, pDev, 1, 2, 3, 1, 0, 3, 1, 3, oDev, stream) == ACL_SUCCESS;
    }
    std::vector<float> got(3, 0.0F);
    if (ok)
    {
        ok = aclrtMemcpy(got.data(), got.size() * sizeof(float), oDev, got.size() * sizeof(float),
                         ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    if (aDev != nullptr) (void)aclrtFree(aDev);
    if (bDev != nullptr) (void)aclrtFree(bDev);
    if (wDev != nullptr) (void)aclrtFree(wDev);
    if (pDev != nullptr) (void)aclrtFree(pDev);
    if (oDev != nullptr) (void)aclrtFree(oDev);
    return ok && std::fabs(got[0] - 1.0F) < 1e-5F && std::fabs(got[1] - 4.0F) < 1e-5F &&
           std::fabs(got[2] - 9.0F) < 1e-5F;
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
        std::cerr << "FAIL: CgTensorProduct example mismatch\n";
        return 1;
    }
    std::cout << "PASS: CgTensorProduct example matched reference\n";
    return 0;
}

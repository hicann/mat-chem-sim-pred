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
#include "radial_basis_batch_host.h"

namespace
{

bool RunDemoCase(aclrtStream stream)
{
    const std::vector<float> hostD = {0.5F, 2.0F, 5.2F, 1.5F};
    const std::vector<int32_t> hostIdx = {0, 1, 2, -1};
    void* dDev = nullptr;
    void* idxDev = nullptr;
    void* rbfDev = nullptr;
    bool ok = aclrtMalloc(&dDev, hostD.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&idxDev, hostIdx.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&rbfDev, hostD.size() * 2U * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok)
    {
        ok = aclrtMemcpy(dDev, hostD.size() * sizeof(float), hostD.data(), hostD.size() * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclrtMemcpy(idxDev, hostIdx.size() * sizeof(int32_t), hostIdx.data(), hostIdx.size() * sizeof(int32_t),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclnnRadialBasisBatch(dDev, idxDev, 4, 5.0F, 0.5F, 2, 5, false, rbfDev, stream) == ACL_SUCCESS;
    }
    std::vector<float> got(8, -1.0F);
    if (ok)
    {
        ok = aclrtMemcpy(got.data(), got.size() * sizeof(float), rbfDev, got.size() * sizeof(float),
                         ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    if (dDev != nullptr) (void)aclrtFree(dDev);
    if (idxDev != nullptr) (void)aclrtFree(idxDev);
    if (rbfDev != nullptr) (void)aclrtFree(rbfDev);
    return ok && std::fabs(got[0] - 0.274826F) < 1e-4F && std::fabs(got[2] - 0.029932F) < 1e-4F && got[4] == 0.0F &&
           got[6] == 0.0F;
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
        std::cerr << "FAIL: RadialBasisBatch example mismatch\n";
        return 1;
    }
    std::cout << "PASS: RadialBasisBatch example matched reference\n";
    return 0;
}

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
#include "quant_scale_calib_host.h"

namespace
{

bool RunDemoCase(aclrtStream stream)
{
    const std::vector<float> hostX = {-2.0F, 0.0F, 2.0F};
    void* xDev = nullptr;
    void* sDev = nullptr;
    void* zDev = nullptr;
    void* qDev = nullptr;
    bool ok = aclrtMalloc(&xDev, hostX.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&sDev, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&zDev, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&qDev, hostX.size(), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok)
    {
        ok = aclrtMemcpy(xDev, hostX.size() * sizeof(float), hostX.data(), hostX.size() * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclnnQuantScaleCalib(xDev, 3, 1, 0, -128, 127, 99.99F, sDev, zDev, qDev, stream) == ACL_SUCCESS;
    }
    float gotS = 0.0F;
    int32_t gotZ = -1;
    std::vector<int8_t> gotQ(3, 0);
    if (ok)
    {
        ok = aclrtMemcpy(&gotS, sizeof(float), sDev, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
             aclrtMemcpy(&gotZ, sizeof(int32_t), zDev, sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
             aclrtMemcpy(gotQ.data(), gotQ.size(), qDev, gotQ.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    if (xDev != nullptr) (void)aclrtFree(xDev);
    if (sDev != nullptr) (void)aclrtFree(sDev);
    if (zDev != nullptr) (void)aclrtFree(zDev);
    if (qDev != nullptr) (void)aclrtFree(qDev);
    const std::vector<int8_t> expectQ = {-127, 0, 127};
    const bool matched = ok && std::fabs(gotS - (2.0F / 127.0F)) < 1e-6F && gotZ == 0 && gotQ == expectQ;
    if (!matched)
    {
        std::cerr << "DBG gotS=" << gotS << " gotZ=" << gotZ << " gotQ=[" << static_cast<int>(gotQ[0]) << ","
                  << static_cast<int>(gotQ[1]) << "," << static_cast<int>(gotQ[2]) << "]\n";
    }
    return matched;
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
        std::cerr << "FAIL: QuantScaleCalib example mismatch\n";
        return 1;
    }
    std::cout << "PASS: QuantScaleCalib example matched reference\n";
    return 0;
}

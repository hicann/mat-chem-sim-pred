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
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "fft3d_batch_complex_host.h"

namespace
{

struct DevBuf
{
    void* ptr = nullptr;

    bool Alloc(size_t bytes, const void* init)
    {
        if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        return (init == nullptr) || (aclrtMemcpy(ptr, bytes, init, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    }

    ~DevBuf()
    {
        if (ptr != nullptr)
        {
            (void)aclrtFree(ptr);
        }
    }
};

bool RunDemo4pt(aclrtStream stream)
{
    const std::vector<float> x = {1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F};
    const std::vector<float> expY = {2.0F, 0.0F, 0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 0.0F};
    const uint64_t wsBytes = aclnnFft3dBatchComplexGetWorkspaceSize(1, 4, 1, 1, false, 0, 7);
    DevBuf xD, yD, wsD;
    bool ok = (wsBytes > 0ULL) && xD.Alloc(32, x.data()) && yD.Alloc(32, nullptr) && wsD.Alloc(wsBytes, nullptr);
    ok = ok && (aclnnFft3dBatchComplex(xD.ptr, yD.ptr, 1, 4, 1, 1, false, 0, 7, wsD.ptr, wsBytes, stream) == 0);
    std::vector<float> got(8, 0.0F);
    ok = ok && (aclrtSynchronizeStream(stream) == ACL_SUCCESS) &&
         (aclrtMemcpy(got.data(), 32, yD.ptr, 32, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    for (size_t i = 0; ok && i < 8U; ++i)
    {
        ok = std::fabs(got[i] - expY[i]) <= 1e-5F;
    }
    return ok;
}

}  // namespace

int main()
{
    aclrtStream stream = nullptr;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS || aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        return 1;
    }
    const bool ok = RunDemo4pt(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: fft3d_batch_complex demo mismatch\n";
        return 1;
    }
    std::cout << "PASS: fft3d_batch_complex direct example\n";
    return 0;
}

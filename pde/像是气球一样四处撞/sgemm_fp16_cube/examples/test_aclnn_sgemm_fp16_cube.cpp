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
#include "sgemm_fp16_cube_host.h"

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

bool RunSplitDemo(aclrtStream stream)
{
    const float aVal = 1.0F + std::ldexp(1.0F, -12);
    const float bVal = 1.0F;
    const uint64_t wsBytes = aclnnSgemmFp16CubeGetWorkspaceSize(1, 1, 1, 1, 11, 11, false, false);
    DevBuf aD, bD, cD, wsD;
    bool ok = (wsBytes > 0ULL) && aD.Alloc(4, &aVal) && bD.Alloc(4, &bVal) && cD.Alloc(4, nullptr) &&
              wsD.Alloc(wsBytes, nullptr);
    ok = ok && (aclnnSgemmFp16Cube(aD.ptr, bD.ptr, cD.ptr, 1, 1, 1, 1, 11, 11, false, false, wsD.ptr, wsBytes,
                                   stream) == 0);
    float got = 0.0F;
    ok = ok && (aclrtSynchronizeStream(stream) == ACL_SUCCESS) &&
         (aclrtMemcpy(&got, 4, cD.ptr, 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    return ok && (std::fabs(got - aVal) <= 1e-6F);
}

}  // namespace

int main()
{
    aclrtStream stream = nullptr;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS || aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        return 1;
    }
    const bool ok = RunSplitDemo(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: sgemm_fp16_cube demo mismatch\n";
        return 1;
    }
    std::cout << "PASS: sgemm_fp16_cube direct example\n";
    return 0;
}

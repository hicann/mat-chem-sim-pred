/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft3d_batch_complex_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdio>
#include <vector>

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    int status = 1;
    aclrtStream stream = nullptr;
    void *dx = nullptr, *dy = nullptr;
    bool devSet = false;
    std::vector<float> hx{1, 0, 2, 0, 3, 0, 4, 0}, hy(8, 0.0F);
    if (aclrtSetDevice(0) != ACL_SUCCESS) goto cleanup;
    devSet = true;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) goto cleanup;
    if (aclrtMalloc(&dx, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&dy, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) goto cleanup;
    if (aclrtMemcpy(dx, 32, hx.data(), 32, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) goto cleanup;
    if (aclnnFft3dBatchComplexDirect(dx, dy, 1, 4, 1, 1, false, 0, 7, stream) != ACL_SUCCESS) goto cleanup;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) goto cleanup;
    if (aclrtMemcpy(hy.data(), 32, dy, 32, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) goto cleanup;
    if (std::fabs(hy[0] - 10.0F) < 1e-4F && std::fabs(hy[1]) < 1e-4F)
    {
        status = 0;
        std::puts("PASS: fft3d_batch_complex direct smoke passed");
    }
cleanup:
    if (dy) aclrtFree(dy);
    if (dx) aclrtFree(dx);
    if (stream) aclrtDestroyStream(stream);
    if (devSet) aclrtResetDevice(0);
    aclFinalize();
    return status;
}

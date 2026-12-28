/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdio>
#include <vector>

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    int status = 1;
    aclrtStream stream = nullptr;
    void *dd = nullptr, *do_ = nullptr;
    bool devSet = false;
    std::vector<float> hd{0.0F, 0.0F, 1.0F};
    std::vector<float> ho(4, 0.0F);
    if (aclrtSetDevice(0) != ACL_SUCCESS) goto cleanup;
    devSet = true;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) goto cleanup;
    if (aclrtMalloc(&dd, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&do_, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) goto cleanup;
    if (aclrtMemcpy(dd, 12, hd.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) goto cleanup;
    if (aclnnSphericalHarmonicsYlmDirect(dd, do_, 1, 1, stream) != ACL_SUCCESS) goto cleanup;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) goto cleanup;
    if (aclrtMemcpy(ho.data(), 16, do_, 16, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) goto cleanup;
    if (std::fabs(ho[0] - 0.28209479F) < 1e-4F && std::fabs(ho[2] - 0.48860251F) < 1e-4F)
    {
        status = 0;
        std::puts("PASS: spherical_harmonics_ylm direct smoke passed");
    }
cleanup:
    if (do_) aclrtFree(do_);
    if (dd) aclrtFree(dd);
    if (stream) aclrtDestroyStream(stream);
    if (devSet) aclrtResetDevice(0);
    aclFinalize();
    return status;
}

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

#include "acl/acl.h"
#include "sgemm_fp16_cube_host.h"

namespace {

void SgemmTestRequireAcl(aclError status, const char* tag)
{
    if (status != ACL_SUCCESS) {
        std::cerr << "[sgemm_fp16_cube] " << tag << " error=" << status << "\n";
        std::exit(1);
    }
}

void SgemmTestAllocAndUpload(void** devPtr, float value, const char* tag)
{
    SgemmTestRequireAcl(aclrtMalloc(devPtr, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), tag);
    SgemmTestRequireAcl(aclrtMemcpy(*devPtr, sizeof(float), &value, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), tag);
}

int SgemmTestRunSmoke(int devId)
{
    const float hostA = 1.0f + std::ldexp(1.0f, -12);
    const float hostB = 1.0f;
    float hostC = 0.0f;
    aclrtStream stream = nullptr;
    void* devA = nullptr;
    void* devB = nullptr;
    void* devC = nullptr;

    SgemmTestRequireAcl(aclInit(nullptr), "aclInit");
    SgemmTestRequireAcl(aclrtSetDevice(devId), "aclrtSetDevice");
    SgemmTestRequireAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
    SgemmTestAllocAndUpload(&devA, hostA, "upload_a");
    SgemmTestAllocAndUpload(&devB, hostB, "upload_b");
    SgemmTestRequireAcl(aclrtMalloc(&devC, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "malloc_c");

    const int32_t ret = aclnnSgemmFp16Cube(devA, devB, devC, 1, 1, 1, 1, 11, 11, false, false, 20, stream);
    SgemmTestRequireAcl(aclrtSynchronizeStream(stream), "sync");
    SgemmTestRequireAcl(aclrtMemcpy(&hostC, sizeof(float), devC, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "d2h_c");

    (void)aclrtFree(devA);
    (void)aclrtFree(devB);
    (void)aclrtFree(devC);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(devId);
    (void)aclFinalize();

    if (ret != ACL_SUCCESS || std::fabs(hostC - hostA) > 1e-6f) {
        std::cerr << "SgemmFp16Cube smoke failed: ret=" << ret << " c=" << hostC << "\n";
        return 1;
    }
    std::cout << "SgemmFp16Cube ACL smoke OK, c=" << hostC << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    const int devId = argc > 1 ? std::atoi(argv[1]) : 0;
    return SgemmTestRunSmoke(devId);
}

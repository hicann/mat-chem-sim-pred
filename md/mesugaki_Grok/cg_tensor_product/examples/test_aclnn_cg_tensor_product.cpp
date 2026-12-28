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

namespace {

struct CgtpTestBuffers {
    void* devA = nullptr;
    void* devB = nullptr;
    void* devW = nullptr;
    void* devPath = nullptr;
    void* devOut = nullptr;
};

void CgtpTestVerifyAcl(aclError code, const char* tag)
{
    if (code != ACL_SUCCESS) {
        std::cerr << "[CGTP] " << tag << " failed, code=" << code << std::endl;
        std::exit(1);
    }
}

void CgtpTestUpload(void** devPtr, const void* hostPtr, size_t nbytes, const char* tag)
{
    CgtpTestVerifyAcl(aclrtMalloc(devPtr, nbytes, ACL_MEM_MALLOC_HUGE_FIRST), tag);
    if (hostPtr != nullptr) {
        CgtpTestVerifyAcl(aclrtMemcpy(*devPtr, nbytes, hostPtr, nbytes, ACL_MEMCPY_HOST_TO_DEVICE), tag);
    }
}

void CgtpTestRelease(CgtpTestBuffers& bufs, aclrtStream st, int devId)
{
    (void)aclrtFree(bufs.devA);
    (void)aclrtFree(bufs.devB);
    (void)aclrtFree(bufs.devW);
    (void)aclrtFree(bufs.devPath);
    (void)aclrtFree(bufs.devOut);
    (void)aclrtDestroyStream(st);
    (void)aclrtResetDevice(devId);
    (void)aclFinalize();
}

}  // namespace

int main(int argc, char** argv)
{
    const int devId = argc > 1 ? std::atoi(argv[1]) : 0;
    const float hostA = 3.0f;
    const float hostB = 4.0f;
    const float hostW = 2.0f;
    const std::vector<int32_t> hostPath = {0, 0, 0, 0};
    float hostOut = 0.0f;

    CgtpTestVerifyAcl(aclInit(nullptr), "aclInit");
    CgtpTestVerifyAcl(aclrtSetDevice(devId), "aclrtSetDevice");
    aclrtStream cgtpStream = nullptr;
    CgtpTestVerifyAcl(aclrtCreateStream(&cgtpStream), "aclrtCreateStream");

    CgtpTestBuffers bufs;
    CgtpTestUpload(&bufs.devA, &hostA, sizeof(float), "uploadA");
    CgtpTestUpload(&bufs.devB, &hostB, sizeof(float), "uploadB");
    CgtpTestUpload(&bufs.devW, &hostW, sizeof(float), "uploadW");
    CgtpTestUpload(&bufs.devPath, hostPath.data(), hostPath.size() * sizeof(int32_t), "uploadPath");
    CgtpTestUpload(&bufs.devOut, nullptr, sizeof(float), "allocOut");

    const int32_t rc = aclnnCgTensorProduct(
        bufs.devA, bufs.devB, bufs.devW, bufs.devPath, bufs.devOut, 1, 1, 0, 0, 1, 1, 20, cgtpStream);
    if (rc != ACL_SUCCESS) {
        std::cerr << "aclnnCgTensorProduct failed, ret=" << rc << std::endl;
        CgtpTestRelease(bufs, cgtpStream, devId);
        return 1;
    }
    CgtpTestVerifyAcl(aclrtSynchronizeStream(cgtpStream), "syncStream");
    CgtpTestVerifyAcl(aclrtMemcpy(&hostOut, sizeof(float), bufs.devOut, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "copyOut");
    CgtpTestRelease(bufs, cgtpStream, devId);

    if (std::fabs(hostOut - 24.0f) > 1e-5f) {
        std::cerr << "cg_tensor_product smoke mismatch: got " << hostOut << " expected 24.0" << std::endl;
        return 1;
    }
    std::cout << "CgTensorProduct ACL smoke OK, out=" << hostOut << std::endl;
    return 0;
}

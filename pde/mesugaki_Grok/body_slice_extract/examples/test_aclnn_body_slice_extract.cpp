/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "body_slice_extract_host.h"

namespace {

void BseTestRequireAcl(aclError errCode, const char* callSite)
{
    if (errCode != ACL_SUCCESS) {
        std::cerr << "[BodySliceExtract] " << callSite << " error=" << errCode << "\n";
        std::exit(EXIT_FAILURE);
    }
}

template <typename T>
void* BseTestUploadVec(const std::vector<T>& hostVec, const char* tag)
{
    void* devPtr = nullptr;
    const size_t nBytes = hostVec.size() * sizeof(T);
    BseTestRequireAcl(aclrtMalloc(&devPtr, nBytes, ACL_MEM_MALLOC_HUGE_FIRST), tag);
    BseTestRequireAcl(aclrtMemcpy(devPtr, nBytes, hostVec.data(), nBytes, ACL_MEMCPY_HOST_TO_DEVICE), tag);
    return devPtr;
}

bool BseTestCheckOutput(const std::vector<float>& out)
{
    return out.size() == 4U && out[0] == 1.0f && out[1] == 1.0f && out[2] == -1.0f && out[3] == -1.0f;
}

}  // namespace

int main(int argc, char** argv)
{
    const int devId = (argc > 1) ? std::atoi(argv[1]) : 0;
    const std::vector<float> volume(1000U, 1.0f);
    const std::vector<int32_t> sliceStarts = {8, 0, 0};
    const std::vector<int32_t> sliceSizes = {4, 1, 1};
    const std::vector<int32_t> sliceSteps = {1, 1, 1};
    std::vector<float> extracted(4U, 0.0f);

    BseTestRequireAcl(aclInit(nullptr), "aclInit");
    BseTestRequireAcl(aclrtSetDevice(devId), "aclrtSetDevice");
    aclrtStream execStream = nullptr;
    BseTestRequireAcl(aclrtCreateStream(&execStream), "aclrtCreateStream");

    void* devX = BseTestUploadVec(volume, "upload_x");
    void* devStarts = BseTestUploadVec(sliceStarts, "upload_starts");
    void* devSizes = BseTestUploadVec(sliceSizes, "upload_sizes");
    void* devSteps = BseTestUploadVec(sliceSteps, "upload_steps");
    void* devY = nullptr;
    const size_t outBytes = extracted.size() * sizeof(float);
    BseTestRequireAcl(aclrtMalloc(&devY, outBytes, ACL_MEM_MALLOC_HUGE_FIRST), "alloc_y");

    const int32_t rc = aclnnBodySliceExtract(
        devX, devStarts, devSizes, devSteps, devY, 1, 10, 10, 10, 4, 1, 1, false, "pad", -1.0f, 20, execStream);
    BseTestRequireAcl(static_cast<aclError>(rc), "aclnnBodySliceExtract");
    BseTestRequireAcl(aclrtSynchronizeStream(execStream), "aclrtSynchronizeStream");
    BseTestRequireAcl(aclrtMemcpy(extracted.data(), outBytes, devY, outBytes, ACL_MEMCPY_DEVICE_TO_HOST), "download_y");

    const bool matched = BseTestCheckOutput(extracted);
    (void)aclrtFree(devX);
    (void)aclrtFree(devStarts);
    (void)aclrtFree(devSizes);
    (void)aclrtFree(devSteps);
    (void)aclrtFree(devY);
    (void)aclrtDestroyStream(execStream);
    (void)aclrtResetDevice(devId);
    (void)aclFinalize();
    if (!matched) {
        std::cerr << "BodySliceExtract smoke mismatch\n";
        return EXIT_FAILURE;
    }
    std::cout << "BodySliceExtract ACL smoke OK.\n";
    return EXIT_SUCCESS;
}

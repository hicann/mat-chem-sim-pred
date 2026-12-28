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
#include "edge_index_coalesce_host.h"

namespace {

void EicTestMustOk(aclError st, const char* step)
{
    if (st != ACL_SUCCESS) {
        std::cerr << "[EdgeIndexCoalesce] " << step << " failed rc=" << st << "\n";
        std::exit(EXIT_FAILURE);
    }
}

template <typename ElemT>
void* EicTestAllocCopy(const std::vector<ElemT>& hBuf, const char* label)
{
    void* dPtr = nullptr;
    const size_t bytes = hBuf.size() * sizeof(ElemT);
    EicTestMustOk(aclrtMalloc(&dPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), label);
    EicTestMustOk(aclrtMemcpy(dPtr, bytes, hBuf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), label);
    return dPtr;
}

void* EicTestAllocOut(size_t bytes, const char* label)
{
    void* dPtr = nullptr;
    EicTestMustOk(aclrtMalloc(&dPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), label);
    return dPtr;
}

}  // namespace

int main(int argc, char** argv)
{
    const int devIdx = (argc > 1) ? std::atoi(argv[1]) : 0;
    const std::vector<int32_t> edgeSrc = {0, 0, 3};
    const std::vector<int32_t> edgeDst = {1, 1, 2};
    const std::vector<float> edgeAttr = {1.0f, 2.0f, 5.0f};
    std::vector<float> outAttrHost(2U, 0.0f);

    EicTestMustOk(aclInit(nullptr), "aclInit");
    EicTestMustOk(aclrtSetDevice(devIdx), "aclrtSetDevice");
    aclrtStream runStream = nullptr;
    EicTestMustOk(aclrtCreateStream(&runStream), "aclrtCreateStream");

    void* devSrc = EicTestAllocCopy(edgeSrc, "src");
    void* devDst = EicTestAllocCopy(edgeDst, "dst");
    void* devAttr = EicTestAllocCopy(edgeAttr, "attr");
    void* devOutSrc = EicTestAllocOut(2U * sizeof(int32_t), "outSrc");
    void* devOutDst = EicTestAllocOut(2U * sizeof(int32_t), "outDst");
    void* devOutAttr = EicTestAllocOut(2U * sizeof(float), "outAttr");
    void* devInv = EicTestAllocOut(3U * sizeof(int32_t), "inv");

    const int32_t rc = aclnnEdgeIndexCoalesce(
        devSrc, devDst, devAttr, devOutSrc, devOutDst, devOutAttr, devInv, 3, 2, 1, 4, 20, runStream);
    EicTestMustOk(static_cast<aclError>(rc), "aclnnEdgeIndexCoalesce");
    EicTestMustOk(aclrtSynchronizeStream(runStream), "aclrtSynchronizeStream");
    EicTestMustOk(aclrtMemcpy(outAttrHost.data(), 2U * sizeof(float), devOutAttr,
                              2U * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "download_outAttr");

    const bool ok = (std::fabs(outAttrHost[0] - 3.0f) <= 1e-5f) &&
                    (std::fabs(outAttrHost[1] - 5.0f) <= 1e-5f);
    (void)aclrtFree(devSrc); (void)aclrtFree(devDst); (void)aclrtFree(devAttr);
    (void)aclrtFree(devOutSrc); (void)aclrtFree(devOutDst); (void)aclrtFree(devOutAttr);
    (void)aclrtFree(devInv);
    (void)aclrtDestroyStream(runStream);
    (void)aclrtResetDevice(devIdx);
    (void)aclFinalize();
    if (!ok) {
        std::cerr << "EdgeIndexCoalesce smoke mismatch\n";
        return EXIT_FAILURE;
    }
    std::cout << "EdgeIndexCoalesce ACL smoke OK.\n";
    return EXIT_SUCCESS;
}

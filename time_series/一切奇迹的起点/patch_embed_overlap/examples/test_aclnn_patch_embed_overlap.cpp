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
#include "patch_embed_overlap_host.h"

namespace {

struct ExBufGuard {
    void *ptr = nullptr;
    ~ExBufGuard()
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

bool DispatchExampleAcl(
    aclrtStream stream,
    qiji_pe_host::PeTensorDesc &xDesc,
    qiji_pe_host::PeTensorDesc &zDesc,
    qiji_pe_host::PeTensorDesc &mDesc,
    int64_t patchLen, int64_t stride, const char *pad)
{
    uint64_t wsBytes = 0;
    qiji_pe_host::PeExecutor *exec = nullptr;
    if (aclnnPatchEmbedOverlapGetWorkspaceSize(
            &xDesc, patchLen, stride, pad, &zDesc, &mDesc, &wsBytes, &exec) != ACL_SUCCESS) {
        return false;
    }
    ExBufGuard wsDev;
    if (aclrtMalloc(&wsDev.ptr, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        aclnnPatchEmbedOverlapDestroyExecutor(exec);
        return false;
    }
    aclError status = aclnnPatchEmbedOverlap(wsDev.ptr, wsBytes, exec, stream);
    aclnnPatchEmbedOverlapDestroyExecutor(exec);
    return status == ACL_SUCCESS && aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool CheckExampleMask(void *mDevPtr, size_t mCount, int8_t expectMask)
{
    std::vector<int8_t> mHost(mCount, -1);
    if (aclrtMemcpy(mHost.data(), mCount * sizeof(int8_t), mDevPtr,
                    mCount * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    for (size_t i = 0; i < mCount; ++i) {
        if (mHost[i] != expectMask) {
            return false;
        }
    }
    return true;
}

bool RunExampleCase(
    aclrtStream stream,
    int64_t b, int64_t c, int64_t l, int64_t patchLen, int64_t stride, const char *pad)
{
    if (stride == 0 || stride < 0 || patchLen <= 0) {
        return false;
    }
    int64_t numP = (l < patchLen) ? 1 : (((stride == 0) ? 0 : (l - patchLen) / stride) + 1);
    size_t xCount = static_cast<size_t>(b * c * l);
    size_t zCount = static_cast<size_t>(b * c * numP * patchLen);
    size_t mCount = static_cast<size_t>(b * c * numP);
    std::vector<float> xHost(xCount);
    for (size_t i = 0; i < xCount; ++i) {
        xHost[i] = static_cast<float>(i) * 0.5f;
    }
    ExBufGuard xDev;
    ExBufGuard zDev;
    ExBufGuard mDev;
    if (aclrtMalloc(&xDev.ptr, xCount * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&zDev.ptr, zCount * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&mDev.ptr, mCount * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(
            xDev.ptr, xCount * sizeof(float), xHost.data(),
            xCount * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    qiji_pe_host::PeTensorDesc xDesc{xDev.ptr, {b, c, l, 0}, 3, 0};
    qiji_pe_host::PeTensorDesc zDesc{zDev.ptr, {b, c, numP, patchLen}, 4, 0};
    qiji_pe_host::PeTensorDesc mDesc{mDev.ptr, {b, c, numP, 0}, 3, 3};
    if (!DispatchExampleAcl(stream, xDesc, zDesc, mDesc, patchLen, stride, pad)) {
        return false;
    }
    std::vector<float> zHost(zCount, 0.0f);
    if (aclrtMemcpy(zHost.data(), zCount * sizeof(float), zDev.ptr,
                    zCount * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    return CheckExampleMask(mDev.ptr, mCount, (l < patchLen) ? 0 : 1);
}

}

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }
    bool passed = RunExampleCase(stream, 2, 4, 32, 8, 4, "zero") &&
        RunExampleCase(stream, 1, 2, 3, 8, 2, "last");
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (!passed) {
        std::cerr << "Example failed\n";
        return 1;
    }
    std::cout << "Example passed\n";
    return 0;
}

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
#include "cg_tensor_product_host.h"

namespace qiji_cg_ex {

struct ExMem {
    void* dA = nullptr;
    void* dB = nullptr;
    void* dW = nullptr;
    void* dPath = nullptr;
    void* dOut = nullptr;
};

static void FreeExMem(ExMem& mem) {
    if (mem.dOut != nullptr) {
        aclrtFree(mem.dOut);
    }
    if (mem.dPath != nullptr) {
        aclrtFree(mem.dPath);
    }
    if (mem.dW != nullptr) {
        aclrtFree(mem.dW);
    }
    if (mem.dB != nullptr) {
        aclrtFree(mem.dB);
    }
    if (mem.dA != nullptr) {
        aclrtFree(mem.dA);
    }
}

template <typename T>
static bool UploadVec(const std::vector<T>& src, void*& dst) {
    const size_t nBytes = src.size() * sizeof(T);
    if (aclrtMalloc(&dst, nBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(dst, nBytes, src.data(), nBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        aclrtFree(dst);
        dst = nullptr;
        return false;
    }
    return true;
}

static bool UploadExampleInputs(ExMem& mem) {
    const std::vector<float> hA = {1.0f, 2.0f, 3.0f};
    const std::vector<float> hB = {4.0f, 5.0f, 6.0f};
    std::vector<float> hW(27, 0.0f);
    hW[0 * 9 + 0 * 3 + 0] = 1.0f;
    hW[1 * 9 + 1 * 3 + 1] = 1.0f;
    hW[2 * 9 + 2 * 3 + 2] = 1.0f;
    const std::vector<int32_t> hPath = {1, 0, 0, 0};
    const std::vector<float> hOutZero(3, 0.0f);
    if (!UploadVec(hA, mem.dA) || !UploadVec(hB, mem.dB) || !UploadVec(hW, mem.dW)) {
        return false;
    }
    return UploadVec(hPath, mem.dPath) && UploadVec(hOutZero, mem.dOut);
}

static int RunExampleCase(int64_t cores, aclrtStream stream) {
    ExMem mem;
    if (!UploadExampleInputs(mem)) {
        FreeExMem(mem);
        return 1;
    }
    const int64_t aDims[2] = {1, 3};
    const int64_t bDims[2] = {1, 3};
    const int64_t wDims[4] = {1, 3, 3, 3};
    const int64_t pDims[2] = {1, 4};
    const int64_t oDims[2] = {1, 3};
    const qiji_cg_host::CgTensorDesc aDesc = {mem.dA, aDims, 2};
    const qiji_cg_host::CgTensorDesc bDesc = {mem.dB, bDims, 2};
    const qiji_cg_host::CgTensorDesc wDesc = {mem.dW, wDims, 4};
    const qiji_cg_host::CgTensorDesc pDesc = {mem.dPath, pDims, 2};
    const qiji_cg_host::CgTensorDesc oDesc = {mem.dOut, oDims, 2};

    const aclError runErr = qiji_cg_host::aclnnCgTensorProduct(
        aDesc, bDesc, wDesc, pDesc, 1, 1, oDesc, cores, stream);
    if (runErr != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        FreeExMem(mem);
        return 2;
    }
    std::vector<float> hOut(3, 0.0f);
    if (aclrtMemcpy(hOut.data(), 12, mem.dOut, 12, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        FreeExMem(mem);
        return 3;
    }
    const float expect[3] = {4.0f, 10.0f, 18.0f};
    int rc = 0;
    for (int i = 0; i < 3; ++i) {
        if (std::fabs(hOut[static_cast<size_t>(i)] - expect[i]) > 1e-4f) {
            rc = 4;
        }
    }
    FreeExMem(mem);
    return rc;
}

}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }
    int64_t cores = 20;
    const int rc = qiji_cg_ex::RunExampleCase(cores, stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (rc == 0) {
        std::cout << "cg_tensor_product example PASSED\n";
    } else {
        std::cerr << "cg_tensor_product example FAILED: " << rc << "\n";
    }
    return rc;
}

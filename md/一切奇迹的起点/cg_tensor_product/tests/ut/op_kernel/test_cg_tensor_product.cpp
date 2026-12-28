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

namespace qiji_cg_ut {

static bool TestTilingRouteSelection() {
    qiji_cg_host::CgProdTilingCfg cfg;
    if (!qiji_cg_host::ComputeCgProdTiling(1, 1, 1, 1, 1, 1, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteS1 || cfg.blockDim != 1u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(1, 3, 1, 2, 3, 3, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteBn1 || cfg.blockDim != 1u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(8, 3, 3, 2, 1, 1, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteW1 || cfg.blockDim != 1u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(16, 3, 3, 2, 5, 6, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteR8 || cfg.blockDim != 1u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(64, 3, 3, 4, 5, 9, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteVec64 || cfg.blockDim != 1u) {
        return false;
    }
    return true;
}

static bool TestLargeTilingRoutes() {
    qiji_cg_host::CgProdTilingCfg cfg;
    if (!qiji_cg_host::ComputeCgProdTiling(177, 3, 3, 13, 5, 9, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteC13 || cfg.blockDim != 2u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(32768, 7, 7, 128, 9, 25, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteC14Fast || cfg.blockDim != 20u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(1000000, 7, 7, 128, 9, 25, 20, cfg)) {
        return false;
    }
    if (cfg.routeMode != qiji_cg_host::kCgRouteC14Cube || cfg.blockDim != 20u) {
        return false;
    }
    if (!qiji_cg_host::ComputeCgProdTiling(64, 5, 5, 8, 7, 16, 20, cfg)) {
        return false;
    }
    return (cfg.routeMode == qiji_cg_host::kCgRouteGeneral && cfg.blockDim == 2u);
}

static bool TestValidationGuards() {
    const int64_t aDims[2] = {4, 3};
    const int64_t bDims[2] = {4, 3};
    const int64_t wDims[4] = {2, 5, 3, 3};
    const int64_t pDims[2] = {2, 4};
    const int64_t oDims[2] = {4, 9};
    const qiji_cg_host::CgTensorDesc aDesc = {nullptr, aDims, 2};
    const qiji_cg_host::CgTensorDesc bDesc = {nullptr, bDims, 2};
    const qiji_cg_host::CgTensorDesc wDesc = {nullptr, wDims, 4};
    const qiji_cg_host::CgTensorDesc pDesc = {nullptr, pDims, 2};
    const qiji_cg_host::CgTensorDesc oDesc = {nullptr, oDims, 2};
    if (qiji_cg_host::ValidateCgTensorDescs(aDesc, bDesc, wDesc, pDesc, oDesc, 1, 1) != ACL_SUCCESS) {
        return false;
    }
    if (qiji_cg_host::ValidateCgTensorDescs(aDesc, bDesc, wDesc, pDesc, oDesc, -1, 1) == ACL_SUCCESS) {
        return false;
    }
    const int64_t badWDims[4] = {2, 5, 5, 3};
    const qiji_cg_host::CgTensorDesc badW = {nullptr, badWDims, 4};
    return (qiji_cg_host::ValidateCgTensorDescs(aDesc, bDesc, badW, pDesc, oDesc, 1, 1) != ACL_SUCCESS);
}

static void FreeUtPtrs(void* dA, void* dB, void* dW, void* dPath, void* dOut) {
    if (dOut != nullptr) {
        aclrtFree(dOut);
    }
    if (dPath != nullptr) {
        aclrtFree(dPath);
    }
    if (dW != nullptr) {
        aclrtFree(dW);
    }
    if (dB != nullptr) {
        aclrtFree(dB);
    }
    if (dA != nullptr) {
        aclrtFree(dA);
    }
}

static bool RunScalarAclKernelTest(aclrtStream stream) {
    const float hA = 3.0f;
    const float hB = 4.0f;
    const float hW = 2.0f;
    const int32_t hPath[4] = {0, 0, 0, 0};
    void* dA = nullptr;
    void* dB = nullptr;
    void* dW = nullptr;
    void* dPath = nullptr;
    void* dOut = nullptr;
    bool ok = (aclrtMalloc(&dA, 4, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&dB, 4, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&dW, 4, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&dPath, 16, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&dOut, 4, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    if (ok) {
        aclrtMemcpy(dA, 4, &hA, 4, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dB, 4, &hB, 4, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dW, 4, &hW, 4, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dPath, 16, hPath, 16, ACL_MEMCPY_HOST_TO_DEVICE);
        const int64_t s2[2] = {1, 1};
        const int64_t s4[4] = {1, 1, 1, 1};
        const int64_t sp[2] = {1, 4};
        const qiji_cg_host::CgTensorDesc aD = {dA, s2, 2};
        const qiji_cg_host::CgTensorDesc bD = {dB, s2, 2};
        const qiji_cg_host::CgTensorDesc wD = {dW, s4, 4};
        const qiji_cg_host::CgTensorDesc pD = {dPath, sp, 2};
        const qiji_cg_host::CgTensorDesc oD = {dOut, s2, 2};
        ok = (qiji_cg_host::aclnnCgTensorProduct(aD, bD, wD, pD, 0, 0, oD, 1, stream) == ACL_SUCCESS);
        ok = ok && (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
        float outVal = 0.0f;
        ok = ok && (aclrtMemcpy(&outVal, 4, dOut, 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        ok = ok && (std::fabs(outVal - 24.0f) <= 1e-5f);
    }
    FreeUtPtrs(dA, dB, dW, dPath, dOut);
    return ok;
}

}

int main() {
    if (!qiji_cg_ut::TestTilingRouteSelection() || !qiji_cg_ut::TestLargeTilingRoutes()) {
        std::cerr << "UT tiling route check FAILED\n";
        return 1;
    }
    if (!qiji_cg_ut::TestValidationGuards()) {
        std::cerr << "UT validation guard check FAILED\n";
        return 2;
    }
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 3;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        aclFinalize();
        return 3;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(0);
        aclFinalize();
        return 3;
    }
    const bool devOk = qiji_cg_ut::RunScalarAclKernelTest(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (!devOk) {
        std::cerr << "UT ACL scalar test FAILED\n";
        return 4;
    }
    std::cout << "cg_tensor_product UT PASSED\n";
    return 0;
}

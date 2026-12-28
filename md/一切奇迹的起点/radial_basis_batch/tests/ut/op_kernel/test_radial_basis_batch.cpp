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
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "radial_basis_batch_host.h"

namespace qiji_rb_ut {

static bool ExpectDispatchMode(
    const qiji_rb_host::RbBatchShapeDesc& shape,
    uint32_t expectedMode)
{
    qiji_rb_host::RbBatchTilingDesc tiling;
    return qiji_rb_host::ComputeRbBatchTiling(shape, 40U, tiling) &&
           (tiling.dispatchMode == expectedMode);
}

static bool TestHostTilingDispatch()
{
    const qiji_rb_host::RbBatchShapeDesc s1 = {1, 8, 8, 1, 5, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc s2 = {1, 4, 4, 2, 5, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc s3 = {1, 8, 8, 8, 4, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc s4 = {2, 16, 8, 8, 5, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc s5 = {3, 7, 13, 13, 5, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc s6 = {2, 16, 8, 16, 5, 8.0f, 0.5f, true};
    const qiji_rb_host::RbBatchShapeDesc s7 = {16, 32, 16, 8, 5, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc s8 = {1, 8, 8, 5, 3, 5.0f, 0.5f, false};
    const bool leafOk = ExpectDispatchMode(s1, qiji_rb_host::kRbHostLeafF32Nb1) &&
                        ExpectDispatchMode(s2, qiji_rb_host::kRbHostLeafF32Nb2) &&
                        ExpectDispatchMode(s3, qiji_rb_host::kRbHostTinyF32Nb8) &&
                        ExpectDispatchMode(s4, qiji_rb_host::kRbHostMedF32Nb8);
    const bool wideOk = ExpectDispatchMode(s5, qiji_rb_host::kRbHostLeafF32Nb9To16) &&
                        ExpectDispatchMode(s6, qiji_rb_host::kRbHostLeafF16Nb16) &&
                        ExpectDispatchMode(s7, qiji_rb_host::kRbHostStreamF32Nb8) &&
                        ExpectDispatchMode(s8, qiji_rb_host::kRbHostGeneralStrided);
    return leafOk && wideOk;
}

static bool TestInvalidInputsRejected()
{
    qiji_rb_host::RbBatchTilingDesc tiling;
    const qiji_rb_host::RbBatchShapeDesc badCut = {1, 4, 4, 8, 5, 0.5f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc badNb = {1, 4, 4, 0, 5, 5.0f, 0.5f, false};
    const qiji_rb_host::RbBatchShapeDesc badOrder = {1, 4, 4, 8, 0, 5.0f, 0.5f, false};
    if (qiji_rb_host::ComputeRbBatchTiling(badCut, 8U, tiling)) {
        return false;
    }
    if (qiji_rb_host::ComputeRbBatchTiling(badNb, 8U, tiling)) {
        return false;
    }
    if (qiji_rb_host::ComputeRbBatchTiling(badOrder, 8U, tiling)) {
        return false;
    }
    int64_t dims[4] = {0, 0, 0, 0};
    const qiji_rb_host::RbBatchShapeDesc good = {2, 3, 4, 6, 5, 5.0f, 0.5f, false};
    if (!qiji_rb_host::InferRbBatchOutputDims(good, dims)) {
        return false;
    }
    return (dims[0] == 2) && (dims[1] == 3) && (dims[2] == 4) && (dims[3] == 6);
}

static bool CheckUtOutputMaskAndFinite(
    const std::vector<float>& dHost,
    const std::vector<int32_t>& idxHost,
    const std::vector<float>& actual,
    const qiji_rb_host::RbBatchShapeDesc& shape)
{
    for (size_t e = 0U; e < dHost.size(); ++e) {
        const bool expectZero = (idxHost[e] == -1) || (dHost[e] >= shape.rCut);
        for (int64_t c = 0; c < shape.basisCount; ++c) {
            const float v = actual[e * static_cast<size_t>(shape.basisCount) + static_cast<size_t>(c)];
            if (!std::isfinite(v) || (expectZero && std::fabs(v) > 1.0e-6f)) {
                return false;
            }
        }
    }
    return true;
}

static void FreeUtDevicePtrs(void* dDev, void* idxDev, void* rbfDev)
{
    if (rbfDev != nullptr) {
        aclrtFree(rbfDev);
    }
    if (idxDev != nullptr) {
        aclrtFree(idxDev);
    }
    if (dDev != nullptr) {
        aclrtFree(dDev);
    }
}

static bool RunSingleDeviceCase(
    aclrtStream stream,
    const qiji_rb_host::RbBatchShapeDesc& shape,
    const std::vector<float>& dHost,
    const std::vector<int32_t>& idxHost)
{
    const size_t edges = dHost.size();
    const size_t inBytes = edges * sizeof(float);
    const size_t outElems = edges * static_cast<size_t>(shape.basisCount);
    const size_t outBytes = outElems * sizeof(float);

    void* dDev = nullptr;
    void* idxDev = nullptr;
    void* rbfDev = nullptr;
    bool ok = (aclrtMalloc(&dDev, inBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
              (aclrtMalloc(&idxDev, inBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
              (aclrtMalloc(&rbfDev, outBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    if (ok) {
        ok = (aclrtMemcpy(dDev, inBytes, dHost.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
             (aclrtMemcpy(idxDev, inBytes, idxHost.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
             (qiji_rb_host::aclnnRadialBasisBatch(dDev, idxDev, rbfDev, shape, stream) == ACL_SUCCESS) &&
             (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    }
    std::vector<float> actual(outElems, 0.0f);
    if (ok) {
        ok = (aclrtMemcpy(actual.data(), outBytes, rbfDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    }
    FreeUtDevicePtrs(dDev, idxDev, rbfDev);
    return ok && CheckUtOutputMaskAndFinite(dHost, idxHost, actual, shape);
}

static int RunAllTests()
{
    if (!TestHostTilingDispatch() || !TestInvalidInputsRejected()) {
        std::fprintf(stderr, "Host tiling unit tests failed\n");
        return 1;
    }
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    int status = 1;
    aclrtStream stream = nullptr;
    if (aclrtSetDevice(0) == ACL_SUCCESS && aclrtCreateStream(&stream) == ACL_SUCCESS) {
        const std::vector<float> dVals = {0.1f, 0.5f, 1.4f, 2.8f, 4.6f, 5.0f, 6.2f, 2.0f};
        const std::vector<int32_t> idxVals = {0, 1, 2, 3, 0, 1, 2, -1};
        const qiji_rb_host::RbBatchShapeDesc sA = {1, 2, 4, 8, 5, 5.0f, 0.5f, false};
        const qiji_rb_host::RbBatchShapeDesc sB = {1, 2, 4, 13, 4, 5.0f, 0.5f, false};
        const qiji_rb_host::RbBatchShapeDesc sC = {1, 2, 4, 1, 5, 5.0f, 0.5f, false};
        const qiji_rb_host::RbBatchShapeDesc sD = {1, 2, 4, 2, 5, 5.0f, 0.5f, false};
        if (RunSingleDeviceCase(stream, sA, dVals, idxVals) &&
            RunSingleDeviceCase(stream, sB, dVals, idxVals) &&
            RunSingleDeviceCase(stream, sC, dVals, idxVals) &&
            RunSingleDeviceCase(stream, sD, dVals, idxVals)) {
            status = 0;
        }
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(0);
    aclFinalize();
    return status;
}

}

int main()
{
    return qiji_rb_ut::RunAllTests();
}

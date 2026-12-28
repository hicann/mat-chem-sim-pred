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
#include "radial_basis_batch_host.h"

namespace {

struct RbbSmokeContext {
    int devId = 0;
    aclrtStream stream = nullptr;
    void* devDist = nullptr;
    void* devIdx = nullptr;
    void* devRbf = nullptr;

    static void AssertOk(aclError code, const char* tag)
    {
        if (code != ACL_SUCCESS) {
            std::cerr << "[RBB] " << tag << " failed: " << code << "\n";
            std::exit(1);
        }
    }

    void Init(int targetDev, const std::vector<float>& dist, const std::vector<int32_t>& idx, size_t rbfCount)
    {
        devId = targetDev;
        AssertOk(aclInit(nullptr), "aclInit");
        AssertOk(aclrtSetDevice(devId), "aclrtSetDevice");
        AssertOk(aclrtCreateStream(&stream), "aclrtCreateStream");
        const size_t dBytes = dist.size() * sizeof(float);
        const size_t iBytes = idx.size() * sizeof(int32_t);
        AssertOk(aclrtMalloc(&devDist, dBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc_d");
        AssertOk(aclrtMalloc(&devIdx, iBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc_idx");
        AssertOk(aclrtMalloc(&devRbf, rbfCount * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "malloc_rbf");
        AssertOk(aclrtMemcpy(devDist, dBytes, dist.data(), dBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d_d");
        AssertOk(aclrtMemcpy(devIdx, iBytes, idx.data(), iBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d_idx");
    }

    ~RbbSmokeContext()
    {
        if (devDist != nullptr) (void)aclrtFree(devDist);
        if (devIdx != nullptr) (void)aclrtFree(devIdx);
        if (devRbf != nullptr) (void)aclrtFree(devRbf);
        if (stream != nullptr) (void)aclrtDestroyStream(stream);
        (void)aclrtResetDevice(devId);
        (void)aclFinalize();
    }
};

}  // namespace

int main(int argc, char** argv)
{
    const int devId = (argc > 1) ? std::atoi(argv[1]) : 0;
    const std::vector<float> hostDist = {0.5f, 5.2f};
    const std::vector<int32_t> hostIdx = {0, 1};
    std::vector<float> hostRbf(4, 0.0f);

    RbbSmokeContext ctx;
    ctx.Init(devId, hostDist, hostIdx, hostRbf.size());
    const int32_t status = aclnnRadialBasisBatch(
        ctx.devDist, ctx.devIdx, ctx.devRbf, 1, 1, 2, ACL_FLOAT, 5.0f, 0.5f, 2, 5, 20, ctx.stream);
    if (status != ACL_SUCCESS) {
        std::cerr << "aclnnRadialBasisBatch failed, ret=" << status << "\n";
        return 1;
    }
    RbbSmokeContext::AssertOk(aclrtSynchronizeStream(ctx.stream), "sync");
    const size_t outBytes = hostRbf.size() * sizeof(float);
    RbbSmokeContext::AssertOk(
        aclrtMemcpy(hostRbf.data(), outBytes, ctx.devRbf, outBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h_rbf");

    if (std::fabs(hostRbf[0] - 0.274824f) > 1e-4f || hostRbf[2] != 0.0f || hostRbf[3] != 0.0f) {
        std::cerr << "radial basis smoke mismatch: rbf[0]=" << hostRbf[0] << " rbf[2]=" << hostRbf[2] << "\n";
        return 1;
    }
    std::cout << "RadialBasisBatch ACL smoke OK, rbf[0]=" << hostRbf[0] << "\n";
    return 0;
}

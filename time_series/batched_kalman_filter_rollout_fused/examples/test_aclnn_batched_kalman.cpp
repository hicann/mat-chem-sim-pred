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
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "batched_kalman_filter_rollout_host.h"

namespace {

void CheckAcl(aclError ret, const char* expr)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << expr << " failed, ret=" << ret << std::endl;
        std::exit(1);
    }
}

#define CHECK_ACL(expr) CheckAcl((expr), #expr)

void* MallocDevice(size_t bytes)
{
    void* ptr = nullptr;
    CHECK_ACL(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    return ptr;
}

void* CopyToDevice(const std::vector<float>& host)
{
    const size_t bytes = host.size() * sizeof(float);
    void* device = MallocDevice(bytes);
    CHECK_ACL(aclrtMemcpy(device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return device;
}

bool VerifyOutput(const std::vector<float>& output)
{
    const float expected = 2.0f / (2.0f + 1e-6f);
    const float error = std::fabs(output[0] - expected);
    if (error > 1e-4f) {
        std::cerr << "xOut mismatch max_abs=" << error << " got=" << output[0] << std::endl;
        return false;
    }
    std::cout << "Kalman ACL smoke OK, max_abs_diff=" << error << std::endl;
    return true;
}

void FreeBuffers(std::initializer_list<void*> buffers)
{
    for (void* buffer : buffers) {
        aclrtFree(buffer);
    }
}

}  // namespace

/**
 * Minimal ACL smoke: B=1,T=1,Dx=1,Dz=1,Du=0.
 * Checks Host returns success and state moves toward observation.
 */
int main(int argc, char** argv)
{
    const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
    constexpr int64_t B = 1;
    constexpr int64_t T = 1;
    constexpr int64_t Dx = 1;
    constexpr int64_t Dz = 1;
    constexpr int64_t Du = 0;

    const std::vector<float> z{2.0f};
    const std::vector<float> x0{0.0f};
    const std::vector<float> P0{1.0f};
    const std::vector<float> F{1.0f};
    const std::vector<float> H{1.0f};
    const std::vector<float> Q{0.0f};
    const std::vector<float> R{1.0f};
    std::vector<float> xOut(static_cast<size_t>(B * T * Dx), 0.0f);
    std::vector<float> POut(static_cast<size_t>(B * T * Dx * Dx), 0.0f);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void* d_z = CopyToDevice(z);
    void* d_x0 = CopyToDevice(x0);
    void* d_P0 = CopyToDevice(P0);
    void* d_F = CopyToDevice(F);
    void* d_H = CopyToDevice(H);
    void* d_Q = CopyToDevice(Q);
    void* d_R = CopyToDevice(R);
    void* d_x = MallocDevice(xOut.size() * sizeof(float));
    void* d_P = MallocDevice(POut.size() * sizeof(float));

    const int32_t ret = aclnnBatchedKalmanFilterRollout(
        d_z, nullptr, d_x0, d_P0, d_F, nullptr, d_H, d_Q, d_R, d_x, d_P,
        B, T, Dx, Dz, Du, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnBatchedKalmanFilterRollout failed, ret=" << ret << std::endl;
        return 1;
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(xOut.data(), xOut.size() * sizeof(float), d_x,
                          xOut.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));

    if (!VerifyOutput(xOut)) {
        return 1;
    }

    FreeBuffers({d_z, d_x0, d_P0, d_F, d_H, d_Q, d_R, d_x, d_P});
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 0;
}

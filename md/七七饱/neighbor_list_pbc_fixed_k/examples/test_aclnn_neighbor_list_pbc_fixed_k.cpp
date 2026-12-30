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
#include "neighbor_list_pbc_fixed_k_host.h"

namespace
{

struct DemoBufs
{
    void* pos = nullptr;
    void* box = nullptr;
    void* idx = nullptr;
    void* dist = nullptr;
    void* num = nullptr;

    ~DemoBufs()
    {
        if (pos != nullptr) (void)aclrtFree(pos);
        if (box != nullptr) (void)aclrtFree(box);
        if (idx != nullptr) (void)aclrtFree(idx);
        if (dist != nullptr) (void)aclrtFree(dist);
        if (num != nullptr) (void)aclrtFree(num);
    }
};

bool CheckDemoResult(const DemoBufs& b)
{
    std::vector<int32_t> gotIdx(8, 0);
    std::vector<float> gotDist(8, 0.0F);
    std::vector<int32_t> gotNum(2, 0);
    const bool dlOk =
        aclrtMemcpy(gotIdx.data(), 8U * sizeof(int32_t), b.idx, 8U * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS &&
        aclrtMemcpy(gotDist.data(), 8U * sizeof(float), b.dist, 8U * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS &&
        aclrtMemcpy(gotNum.data(), 2U * sizeof(int32_t), b.num, 2U * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS;
    return dlOk && gotNum[0] == 1 && gotNum[1] == 1 && gotIdx[0] == 1 && gotIdx[1] == -1 &&
           std::fabs(gotDist[0] - 2.0F) < 1e-5F && std::isinf(gotDist[1]);
}

bool RunDemoCase(aclrtStream stream)
{
    const std::vector<float> pos = {1.0F, 1.0F, 1.0F, 9.0F, 1.0F, 1.0F};
    const std::vector<float> box = {10.0F, 0.0F, 0.0F, 0.0F, 10.0F, 0.0F, 0.0F, 0.0F, 10.0F};
    DemoBufs b;
    const bool allocOk =
        aclrtMalloc(&b.pos, pos.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b.box, box.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b.idx, 8U * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b.dist, 8U * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b.num, 2U * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (!allocOk)
    {
        return false;
    }
    if (aclrtMemcpy(b.pos, pos.size() * sizeof(float), pos.data(), pos.size() * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(b.box, box.size() * sizeof(float), box.data(), box.size() * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclnnNeighborListPbcFixedK(b.pos, b.box, 1, 2, 4, 3.0F, b.idx, b.dist, b.num, stream) != ACL_SUCCESS)
    {
        return false;
    }
    return CheckDemoResult(b);
}

}  // namespace

int main(int argc, char** argv)
{
    const int32_t deviceId = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS)
    {
        std::cerr << "Failed to initialize ACL device " << deviceId << '\n';
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }
    const bool ok = RunDemoCase(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: NeighborListPbcFixedK example mismatch\n";
        return 1;
    }
    std::cout << "PASS: NeighborListPbcFixedK example matched reference\n";
    return 0;
}

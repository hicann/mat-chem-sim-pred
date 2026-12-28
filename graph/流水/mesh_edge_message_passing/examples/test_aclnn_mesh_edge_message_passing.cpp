/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mesh_edge_message_passing_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
struct MeshSmokeBuffers
{
    void* bufs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

bool AllocSmokeBuffers(MeshSmokeBuffers& dev)
{
    for (int i = 0; i < 9; ++i)
    {
        if (aclrtMalloc(&dev.bufs[i], 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
    }
    return true;
}

void FreeSmokeBuffers(MeshSmokeBuffers& dev)
{
    for (int i = 8; i >= 0; --i)
    {
        if (dev.bufs[i] != nullptr)
        {
            aclrtFree(dev.bufs[i]);
            dev.bufs[i] = nullptr;
        }
    }
}

bool UploadSmokeInputs(MeshSmokeBuffers& dev)
{
    std::vector<float> hN{1.0F, 2.0F};
    std::vector<int32_t> hEi{0, 1};
    std::vector<float> hEa{0.5F};
    std::vector<float> hWe{1.0F, 1.0F, 1.0F};
    std::vector<float> hBe{0.0F};
    std::vector<float> hWn{1.0F, 1.0F};
    std::vector<float> hBn{0.0F};
    const void* srcPtrs[7] = { hN.data(), hEi.data(), hEa.data(), hWe.data(), hBe.data(), hWn.data(), hBn.data() };
    const size_t sizes[7] = { 8, 8, 4, 12, 4, 8, 4 };
    for (int i = 0; i < 7; ++i)
    {
        if (aclrtMemcpy(dev.bufs[i], sizes[i], srcPtrs[i], sizes[i], ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return false;
        }
    }
    return true;
}

bool RunAndVerifySmoke(MeshSmokeBuffers& dev, aclrtStream stream)
{
    if (!UploadSmokeInputs(dev))
    {
        return false;
    }
    const int32_t rc = aclnnMeshEdgeMessagePassingDirect(
        dev.bufs[0], dev.bufs[1], dev.bufs[2], dev.bufs[3], dev.bufs[4], dev.bufs[5], dev.bufs[6],
        dev.bufs[7], dev.bufs[8], 2, 1, 1, 1, 0, true, stream);
    if (rc != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return false;
    }
    std::vector<float> hNo(2, 0.0F);
    std::vector<float> hEo(1, 0.0F);
    const bool d2hOk =
        (aclrtMemcpy(hNo.data(), 8, dev.bufs[7], 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
        (aclrtMemcpy(hEo.data(), 4, dev.bufs[8], 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    return d2hOk && (std::fabs(hEo[0] - 3.5F) < 1e-4F) && (std::fabs(hNo[1] - 7.5F) < 1e-4F);
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    int status = 1;
    aclrtStream stream = nullptr;
    MeshSmokeBuffers dev{};
    if (aclrtSetDevice(0) == ACL_SUCCESS)
    {
        if (aclrtCreateStream(&stream) == ACL_SUCCESS && AllocSmokeBuffers(dev) && RunAndVerifySmoke(dev, stream))
        {
            status = 0;
            std::puts("PASS: mesh_edge_message_passing direct smoke passed");
        }
        FreeSmokeBuffers(dev);
        if (stream != nullptr)
        {
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(0);
    }
    aclFinalize();
    return status;
}

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "edge_index_coalesce_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
struct SmokeDeviceBuffers
{
    void* bufs[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

bool AllocSmokeBuffers(SmokeDeviceBuffers& dev)
{
    for (int i = 0; i < 7; ++i)
    {
        if (aclrtMalloc(&dev.bufs[i], 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
    }
    return true;
}

void FreeSmokeBuffers(SmokeDeviceBuffers& dev)
{
    for (int i = 6; i >= 0; --i)
    {
        if (dev.bufs[i] != nullptr)
        {
            aclrtFree(dev.bufs[i]);
            dev.bufs[i] = nullptr;
        }
    }
}

bool CopyAndRunSmoke(SmokeDeviceBuffers& dev, aclrtStream stream)
{
    std::vector<int32_t> hS{2, 0, 2};
    std::vector<int32_t> hD{1, 3, 1};
    std::vector<float> hA{1.5F, 2.0F, 3.5F};
    std::vector<int32_t> hOS(2, 0);
    std::vector<int32_t> hOD(2, 0);
    std::vector<float> hOA(2, 0.0F);
    std::vector<int32_t> hI(3, 0);

    const bool h2dOk =
        (aclrtMemcpy(dev.bufs[0], 12, hS.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
        (aclrtMemcpy(dev.bufs[1], 12, hD.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
        (aclrtMemcpy(dev.bufs[2], 12, hA.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    if (!h2dOk)
    {
        return false;
    }
    const int32_t rc = aclnnEdgeIndexCoalesceDirect(
        dev.bufs[0], dev.bufs[1], dev.bufs[2], dev.bufs[3], dev.bufs[4], dev.bufs[5], dev.bufs[6],
        3, 2, 1, 4, stream);
    if (rc != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return false;
    }
    const bool d2hA =
        (aclrtMemcpy(hOS.data(), 8, dev.bufs[3], 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
        (aclrtMemcpy(hOD.data(), 8, dev.bufs[4], 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    const bool d2hB =
        (aclrtMemcpy(hOA.data(), 8, dev.bufs[5], 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
        (aclrtMemcpy(hI.data(), 12, dev.bufs[6], 12, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    if (!d2hA || !d2hB)
    {
        return false;
    }
    const bool edgesOk = (hOS[0] == 0) && (hOS[1] == 2) && (std::fabs(hOA[1] - 5.0F) < 1e-4F);
    const bool invOk = (hI[0] == 1) && (hI[1] == 0) && (hI[2] == 1);
    return edgesOk && invOk;
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) { return 1; }
    int rc = 1;
    if (aclrtSetDevice(0) == ACL_SUCCESS)
    {
        aclrtStream st = nullptr;
        SmokeDeviceBuffers buffers{};
        const bool ready = (aclrtCreateStream(&st) == ACL_SUCCESS) && AllocSmokeBuffers(buffers);
        if (ready && CopyAndRunSmoke(buffers, st))
        {
            rc = 0;
            std::puts("PASS: edge_index_coalesce direct smoke passed");
        }
        FreeSmokeBuffers(buffers);
        if (st != nullptr) { aclrtDestroyStream(st); }
        aclrtResetDevice(0);
    }
    aclFinalize();
    return rc;
}

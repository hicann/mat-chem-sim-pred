/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_list_pbc_fixed_k_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct SmokeDevBufs
{
    void* dPos = nullptr;
    void* dBox = nullptr;
    void* dIdx = nullptr;
    void* dDist = nullptr;
    void* dNum = nullptr;
};

static bool AllocSmokeBufs(SmokeDevBufs& bufs)
{
    const bool okPos = aclrtMalloc(&bufs.dPos, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    const bool okBox = aclrtMalloc(&bufs.dBox, 64, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    const bool okIdx = aclrtMalloc(&bufs.dIdx, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    const bool okDist = aclrtMalloc(&bufs.dDist, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    const bool okNum = aclrtMalloc(&bufs.dNum, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    return okPos && okBox && okIdx && okDist && okNum;
}

static void FreeSmokeBufs(const SmokeDevBufs& bufs)
{
    if (bufs.dNum != nullptr)
    {
        (void)aclrtFree(bufs.dNum);
    }
    if (bufs.dDist != nullptr)
    {
        (void)aclrtFree(bufs.dDist);
    }
    if (bufs.dIdx != nullptr)
    {
        (void)aclrtFree(bufs.dIdx);
    }
    if (bufs.dBox != nullptr)
    {
        (void)aclrtFree(bufs.dBox);
    }
    if (bufs.dPos != nullptr)
    {
        (void)aclrtFree(bufs.dPos);
    }
}

static bool RunDirectSmoke(aclrtStream stream, const SmokeDevBufs& bufs)
{
    const std::vector<float> hPos{1.0F, 1.0F, 1.0F, 9.0F, 1.0F, 1.0F};
    const std::vector<float> hBox{10, 0, 0, 0, 10, 0, 0, 0, 10};
    std::vector<int32_t> hIdx(4, 0);
    std::vector<int32_t> hNum(2, 0);
    std::vector<float> hDist(4, 0.0F);
    const bool h2dOk =
        aclrtMemcpy(bufs.dPos, 24, hPos.data(), 24, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(bufs.dBox, 36, hBox.data(), 36, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    if (!h2dOk)
    {
        return false;
    }
    const int32_t launchRet = aclnnNeighborListPbcFixedKDirect(
        bufs.dPos, bufs.dBox, bufs.dIdx, bufs.dDist, bufs.dNum, 1, 2, 2, 3.0F, stream);
    if (launchRet != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return false;
    }
    const bool d2hOk =
        aclrtMemcpy(hIdx.data(), 16, bufs.dIdx, 16, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        aclrtMemcpy(hDist.data(), 16, bufs.dDist, 16, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        aclrtMemcpy(hNum.data(), 8, bufs.dNum, 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    if (!d2hOk)
    {
        return false;
    }
    const bool matchNbr = (hNum[0] == 1) && (hIdx[0] == 1) && (std::fabs(hDist[0] - 2.0F) < 1e-4F);
    const bool matchPad = (hIdx[1] == -1) && std::isinf(hDist[1]);
    return matchNbr && matchPad;
}

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    int status = 1;
    aclrtStream stream = nullptr;
    SmokeDevBufs bufs{};
    const bool devSet = (aclrtSetDevice(0) == ACL_SUCCESS);
    if (devSet && aclrtCreateStream(&stream) == ACL_SUCCESS && AllocSmokeBufs(bufs))
    {
        if (RunDirectSmoke(stream, bufs))
        {
            status = 0;
            std::puts("PASS: neighbor_list_pbc_fixed_k direct smoke passed");
        }
    }
    FreeSmokeBufs(bufs);
    if (stream != nullptr)
    {
        (void)aclrtDestroyStream(stream);
    }
    if (devSet)
    {
        (void)aclrtResetDevice(0);
    }
    (void)aclFinalize();
    return status;
}

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "revin_norm_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdio>
#include <vector>

struct SmokeContext
{
    aclrtStream stream = nullptr;
    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    bool devSet = false;
};

static bool AllocSmokeDeviceBufs(SmokeContext& ctx)
{
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        return false;
    }
    ctx.devSet = true;
    if (aclrtCreateStream(&ctx.stream) != ACL_SUCCESS)
    {
        return false;
    }
    for (int i = 0; i < 6; ++i)
    {
        if (aclrtMalloc(&ctx.bufs[i], 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
    }
    return true;
}

static bool RunSmokeKernel(SmokeContext& ctx, std::vector<float>& hy,
                           std::vector<float>& hm, std::vector<float>& hs)
{
    std::vector<float> hx{1.0F, 3.0F};
    std::vector<float> hg{1.0F};
    std::vector<float> hb{0.0F};
    const bool h2dOk =
        aclrtMemcpy(ctx.bufs[0], 8, hx.data(), 8, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(ctx.bufs[1], 4, hg.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(ctx.bufs[2], 4, hb.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    if (!h2dOk)
    {
        return false;
    }
    const int32_t rc = aclnnRevINNormDirect(
        ctx.bufs[0], ctx.bufs[1], ctx.bufs[2], ctx.bufs[3], ctx.bufs[4], ctx.bufs[5],
        1, 2, 1, 1e-5F, false, ctx.stream);
    if (rc != ACL_SUCCESS || aclrtSynchronizeStream(ctx.stream) != ACL_SUCCESS)
    {
        return false;
    }
    const bool d2hOk =
        aclrtMemcpy(hy.data(), 8, ctx.bufs[3], 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        aclrtMemcpy(hm.data(), 4, ctx.bufs[4], 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        aclrtMemcpy(hs.data(), 4, ctx.bufs[5], 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    return d2hOk;
}

static void CleanupSmoke(SmokeContext& ctx)
{
    for (int i = 5; i >= 0; --i)
    {
        if (ctx.bufs[i] != nullptr)
        {
            aclrtFree(ctx.bufs[i]);
        }
    }
    if (ctx.stream != nullptr)
    {
        aclrtDestroyStream(ctx.stream);
    }
    if (ctx.devSet)
    {
        aclrtResetDevice(0);
    }
    aclFinalize();
}

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    SmokeContext ctx;
    int status = 1;
    std::vector<float> hy(2, 0.0F);
    std::vector<float> hm(1, 0.0F);
    std::vector<float> hs(1, 0.0F);
    if (AllocSmokeDeviceBufs(ctx) && RunSmokeKernel(ctx, hy, hm, hs))
    {
        const bool statOk = std::fabs(hm[0] - 2.0F) < 1e-4F && std::fabs(hs[0] - 1.0F) < 1e-4F;
        const bool outOk = std::fabs(hy[0] + 1.0F) < 1e-4F && std::fabs(hy[1] - 1.0F) < 1e-4F;
        if (statOk && outOk)
        {
            status = 0;
            std::puts("PASS: revin_norm direct smoke passed");
        }
    }
    CleanupSmoke(ctx);
    return status;
}

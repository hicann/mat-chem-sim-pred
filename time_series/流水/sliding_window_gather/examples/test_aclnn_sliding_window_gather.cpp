/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{

struct DirectContext
{
    aclrtStream stream = nullptr;
    void* devX = nullptr;
    void* devOut = nullptr;
    void* devIdx = nullptr;
    bool devSet = false;
};

struct SmokeConfig
{
    int64_t n = 10;
    int64_t c = 1;
    int64_t win = 4;
    int64_t stride = 3;
    int64_t dilation = 1;
    int64_t p = 3;
};

void ReleaseContext(DirectContext& ctx)
{
    if (ctx.devIdx != nullptr)
    {
        aclrtFree(ctx.devIdx);
    }
    if (ctx.devOut != nullptr)
    {
        aclrtFree(ctx.devOut);
    }
    if (ctx.devX != nullptr)
    {
        aclrtFree(ctx.devX);
    }
    if (ctx.stream != nullptr)
    {
        aclrtDestroyStream(ctx.stream);
    }
    if (ctx.devSet)
    {
        aclrtResetDevice(0);
    }
}

bool InitDeviceAndBuffers(DirectContext& ctx, const std::vector<float>& hostX, size_t outBytes, size_t idxBytes)
{
    const size_t xBytes = hostX.size() * sizeof(float);
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        return false;
    }
    ctx.devSet = true;
    if (aclrtCreateStream(&ctx.stream) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtMalloc(&ctx.devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtMalloc(&ctx.devOut, outBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    if (aclrtMalloc(&ctx.devIdx, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    return aclrtMemcpy(ctx.devX, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

bool ExecuteAndFetch(const DirectContext& ctx, const SmokeConfig& cfg, std::vector<float>& hostOut,
                     std::vector<int32_t>& hostIdx)
{
    const size_t outBytes = hostOut.size() * sizeof(float);
    const size_t idxBytes = hostIdx.size() * sizeof(int32_t);
    const int32_t ret = aclnnSlidingWindowGatherDirect(ctx.devX, ctx.devOut, ctx.devIdx, cfg.n, cfg.c, cfg.win,
                                                       cfg.stride, cfg.dilation, 0U, ctx.stream);
    if (ret != ACL_SUCCESS || aclrtSynchronizeStream(ctx.stream) != ACL_SUCCESS)
    {
        return false;
    }
    const aclError outCopy = aclrtMemcpy(hostOut.data(), outBytes, ctx.devOut, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    const aclError idxCopy = aclrtMemcpy(hostIdx.data(), idxBytes, ctx.devIdx, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    return (outCopy == ACL_SUCCESS) && (idxCopy == ACL_SUCCESS);
}

int VerifySmokeOutput(const SmokeConfig& cfg, const std::vector<float>& hostOut, const std::vector<int32_t>& hostIdx)
{
    int status = 0;
    for (int64_t w = 0; w < cfg.p; ++w)
    {
        for (int64_t j = 0; j < cfg.win; ++j)
        {
            const int32_t expected = static_cast<int32_t>(w * cfg.stride + j * cfg.dilation);
            const size_t pos = static_cast<size_t>(w * cfg.win + j);
            if (hostIdx[pos] != expected || hostOut[pos] != static_cast<float>(expected))
            {
                std::fprintf(stderr, "mismatch at %zu: out=%f idx=%d expected=%d\n", pos, hostOut[pos], hostIdx[pos],
                             expected);
                status = 1;
            }
        }
    }
    return status;
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        std::fprintf(stderr, "aclInit failed\n");
        return 1;
    }
    const SmokeConfig cfg{};
    std::vector<float> hostX(static_cast<size_t>(cfg.n * cfg.c));
    for (int64_t i = 0; i < cfg.n * cfg.c; ++i)
    {
        hostX[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    std::vector<float> hostOut(static_cast<size_t>(cfg.p * cfg.win * cfg.c), -1.0F);
    std::vector<int32_t> hostIdx(static_cast<size_t>(cfg.p * cfg.win), -1);

    DirectContext ctx{};
    int status = 1;
    const size_t outBytes = hostOut.size() * sizeof(float);
    const size_t idxBytes = hostIdx.size() * sizeof(int32_t);
    if (InitDeviceAndBuffers(ctx, hostX, outBytes, idxBytes) && ExecuteAndFetch(ctx, cfg, hostOut, hostIdx))
    {
        status = VerifySmokeOutput(cfg, hostOut, hostIdx);
    }
    if (status == 0)
    {
        std::puts("PASS: sliding_window_gather direct smoke passed");
    }
    ReleaseContext(ctx);
    aclFinalize();
    return status;
}

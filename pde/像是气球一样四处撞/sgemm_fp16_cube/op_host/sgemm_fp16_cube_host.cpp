/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sgemm_fp16_cube_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "sgemm_fp16_cube_tiling.h"

extern "C" void sgemm_fp16_cube_do(uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* c,
                                   uint8_t* workspace, uint8_t* tiling);

namespace
{

constexpr uint64_t kTilingRegionBytes = 256ULL;

}  // namespace

extern "C" uint64_t aclnnSgemmFp16CubeGetWorkspaceSize(int64_t b, int64_t m, int64_t n, int64_t k, int64_t sA,
                                                       int64_t sB, bool transA, bool transB)
{
    sgemm_fp16_cube::SgemmFp16CubeTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!sgemm_fp16_cube::PlanSgemmFp16Cube(b, m, n, k, sA, sB, transA, transB, &plan, &userWs))
    {
        return 0ULL;
    }
    return userWs + kTilingRegionBytes;
}

extern "C" int32_t aclnnSgemmFp16Cube(void* a, void* b, void* c, int64_t batch, int64_t m, int64_t n, int64_t k,
                                      int64_t sA, int64_t sB, bool transA, bool transB, void* workspace,
                                      uint64_t workspaceSize, void* stream)
{
    if (a == nullptr || b == nullptr || c == nullptr || workspace == nullptr)
    {
        return -1;
    }
    sgemm_fp16_cube::SgemmFp16CubeTilingPlan plan{};
    uint64_t userWs = 0ULL;
    if (!sgemm_fp16_cube::PlanSgemmFp16Cube(batch, m, n, k, sA, sB, transA, transB, &plan, &userWs))
    {
        return -1;
    }
    if (workspaceSize < userWs + kTilingRegionBytes)
    {
        return -1;
    }
    auto* wsBytes = static_cast<uint8_t*>(workspace);
    uint8_t* devTiling = wsBytes + userWs;
    const aclError cpRet = aclrtMemcpyAsync(devTiling, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE,
                                            static_cast<aclrtStream>(stream));
    if (cpRet != ACL_SUCCESS || aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) != ACL_SUCCESS)
    {
        return -1;
    }
    sgemm_fp16_cube_do(plan.blockDim, stream, static_cast<uint8_t*>(a), static_cast<uint8_t*>(b),
                       static_cast<uint8_t*>(c), wsBytes, devTiling);
    return 0;
}

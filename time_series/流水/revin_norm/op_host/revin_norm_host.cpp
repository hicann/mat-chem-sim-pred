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
#include "revin_norm_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_revin_norm_mix_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, RevINNormTiling*);
extern "C" uint32_t aclrtlaunch_revin_norm_aiv_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, RevINNormTiling*);

extern "C" int32_t aclnnRevINNormDirect(
    void* x, void* gamma, void* beta, void* y, void* mean, void* stdOut,
    int64_t batch, int64_t horizon, int64_t channels, float eps, bool affine, void* stream)
{
    if (!x || !y || !mean || !stdOut || !stream)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (affine && (!gamma || !beta))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t devId = 0;
    int64_t hwVec = 0;
    const bool hasDev = (aclrtGetDevice(&devId) == ACL_SUCCESS) &&
                        (aclrtGetDeviceInfo(static_cast<uint32_t>(devId),
                                            ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwVec) == ACL_SUCCESS);
    const int64_t vecCores = (hasDev && hwVec > 0) ? hwVec : 40;
    RevINNormTiling tiling{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = revin_host_plan::kTilingKeyMix;
    if (!revin_host_plan::BuildPlan(batch, horizon, channels, eps, affine, vecCores, tiling, blockDim, tilingKey))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    uint32_t res = 0U;
    if (tilingKey == revin_host_plan::kTilingKeyAiv)
    {
        res = aclrtlaunch_revin_norm_aiv_kernel(
            blockDim, reinterpret_cast<aclrtStream>(stream), x, y, mean, stdOut, &tiling);
    }
    else
    {
        res = aclrtlaunch_revin_norm_mix_kernel(
            blockDim, reinterpret_cast<aclrtStream>(stream), x, gamma, beta, y, mean, stdOut, &tiling);
    }
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

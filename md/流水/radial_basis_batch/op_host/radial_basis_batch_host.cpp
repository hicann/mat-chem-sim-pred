/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_host.h"
#include "radial_basis_batch_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_radial_basis_batch_kernel(
    uint32_t, aclrtStream, void*, void*, void*, RadialBasisBatchTiling*);

extern "C" int32_t aclnnRadialBasisBatchDirect(
    void* d, void* idx, void* rbf, uint64_t nEdges, float rC, float rMin,
    int64_t nB, int64_t p, uint32_t isFp16, void* stream)
{
    if (!d || !idx || !rbf || !stream)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t vecCores = 40;
    int32_t devId = 0;
    int64_t hwVec = 0;
    const bool devOk = (aclrtGetDevice(&devId) == ACL_SUCCESS) &&
        (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwVec) == ACL_SUCCESS);
    if (devOk && hwVec > 0) {
        vecCores = hwVec;
    }
    RadialBasisBatchTiling tiling{};
    uint32_t blockDim = 1U;
    if (!rbf_host_plan::BuildPlan(nEdges, rC, rMin, nB, p, isFp16, vecCores, tiling, blockDim))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t res = aclrtlaunch_radial_basis_batch_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream), d, idx, rbf, &tiling);
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

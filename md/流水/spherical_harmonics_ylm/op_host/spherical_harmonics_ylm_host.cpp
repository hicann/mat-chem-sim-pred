/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_host.h"
#include "spherical_harmonics_ylm_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_spherical_harmonics_ylm_kernel(
    uint32_t, aclrtStream, void*, void*, SphericalHarmonicsYlmTiling*);

extern "C" int32_t aclnnSphericalHarmonicsYlmDirect(
    void* direction, void* ylm, int64_t total, int64_t lmax, void* stream)
{
    if (!direction || !ylm || !stream)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t device = 0;
    int64_t detected = 0;
    int64_t vecCores = 40;
    if (aclrtGetDevice(&device) == ACL_SUCCESS) {
        const auto attr = ACL_DEV_ATTR_VECTOR_CORE_NUM;
        if (aclrtGetDeviceInfo(static_cast<uint32_t>(device), attr, &detected) == ACL_SUCCESS && detected > 0) {
            vecCores = detected;
        }
    }
    SphericalHarmonicsYlmTiling tiling{};
    uint32_t blockDim = 1U;
    if (!ylm_host_plan::BuildPlan(total, lmax, vecCores, tiling, blockDim))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t res = aclrtlaunch_spherical_harmonics_ylm_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream), direction, ylm, &tiling);
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

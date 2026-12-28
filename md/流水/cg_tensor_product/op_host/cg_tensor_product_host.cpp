/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_host.h"
#include "cg_tensor_product_tiling.h"

#include "acl/acl.h"

extern "C" uint32_t aclrtlaunch_cg_tensor_product_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, CgTensorProductTiling*);

extern "C" int32_t aclnnCgTensorProductDirect(
    void* a, void* b, void* w, void* path, void* out,
    int64_t bn, int64_t w1, int64_t w2, int64_t p, int64_t lo, int64_t outWidth,
    int64_t l1, int64_t l2, void* stream)
{
    const bool missingInput = (!a || !b || !w);
    const bool missingOutput = (!path || !out || !stream);
    if (missingInput || missingOutput)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    int32_t devIdx = 0;
    int64_t queriedAic = 0;
    int64_t aicCores = 20;
    if (aclrtGetDevice(&devIdx) == ACL_SUCCESS) {
        const auto attr = ACL_DEV_ATTR_AICORE_CORE_NUM;
        if (aclrtGetDeviceInfo(static_cast<uint32_t>(devIdx), attr, &queriedAic) == ACL_SUCCESS && queriedAic > 0) {
            aicCores = queriedAic;
        }
    }
    CgTensorProductTiling tiling{};
    uint32_t blockDim = 1U;
    size_t wsBytes = 0U;
    if (!cgtp_host_plan::BuildPlan(bn, w1, w2, p, lo, outWidth, l1, l2, aicCores, tiling, blockDim, wsBytes))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* ws = nullptr;
    if (wsBytes > 0U)
    {
        const aclError allocRet = aclrtMalloc(&ws, wsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (allocRet != ACL_SUCCESS)
        {
            return static_cast<int32_t>(allocRet);
        }
    }
    const uint32_t res = aclrtlaunch_cg_tensor_product_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream), a, b, w, path, out, ws, &tiling);
    if (ws != nullptr)
    {
        (void)aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream));
        (void)aclrtFree(ws);
    }
    return res == 0U ? ACL_SUCCESS : static_cast<int32_t>(res);
}

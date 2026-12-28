/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "body_slice_extract_host.h"

#include <cstdint>

#include "acl/acl.h"
#include "body_slice_extract_tiling.h"

extern "C" uint32_t aclrtlaunch_body_slice_extract_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* x, void* starts, void* sizes, void* steps, void* y,
    void* workspace, void* tiling);

namespace {

bool CheckLaunchPointers(void* x, void* starts, void* sizes, void* steps,
                         void* y, void* workspace, void* stream, bool emptyOut)
{
    if (x == nullptr || starts == nullptr || sizes == nullptr || steps == nullptr) {
        return false;
    }
    if (workspace == nullptr || stream == nullptr) {
        return false;
    }
    if (!emptyOut && y == nullptr) {
        return false;
    }
    return true;
}

uint32_t QueryAvailableAivCores()
{
    int32_t devId = 0;
    int64_t vecCores = 0LL;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS) {
        if (aclrtGetDeviceInfo(devId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vecCores) == ACL_SUCCESS && vecCores > 0LL) {
            return static_cast<uint32_t>(vecCores);
        }
    }
    return bs_tiling::kBsMaxAivCores;
}

}

extern "C" uint64_t aclnnBodySliceExtractGetWorkspaceSize(
    int64_t batch, int64_t inD0, int64_t inD1, int64_t inD2,
    int64_t outS0, int64_t outS1, int64_t outS2)
{
    (void)batch;
    (void)inD0;
    (void)inD1;
    (void)inD2;
    (void)outS0;
    (void)outS1;
    (void)outS2;
    return bs_tiling::BsAlignedTilingWorkspace();
}

extern "C" int32_t aclnnBodySliceExtract(
    void* x, void* starts, void* sizes, void* steps, void* y,
    int64_t batch, int64_t inD0, int64_t inD1, int64_t inD2,
    int64_t outS0, int64_t outS1, int64_t outS2,
    int32_t dtypeCode, const char* mode, float padValue,
    void* workspace, uint64_t workspaceSize, void* stream)
{
    const uint64_t required = bs_tiling::BsAlignedTilingWorkspace();
    if (workspaceSize < required) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (dtypeCode != bs_tiling::kBsDtypeFp32 && dtypeCode != bs_tiling::kBsDtypeFp16) {
        return ACL_ERROR_INVALID_PARAM;
    }
    bool isPad = false;
    if (!bs_tiling::BsParseMode(mode, isPad)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int64_t inDims[3] = {inD0, inD1, inD2};
    const int64_t outDims[3] = {outS0, outS1, outS2};
    const bool emptyOut = (outS0 == 0LL || outS1 == 0LL || outS2 == 0LL);
    if (!CheckLaunchPointers(x, starts, sizes, steps, y, workspace, stream, emptyOut)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    bs_tiling::BsTilingParams tiling{};
    const uint32_t aivCores = QueryAvailableAivCores();
    const bool isFp16 = (dtypeCode == bs_tiling::kBsDtypeFp16);
    if (!bs_tiling::BsBuildTilingPlan(batch, inDims, outDims, isPad, isFp16, padValue, aivCores, tiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (tiling.dispatchMode == bs_tiling::kBsModeNoop) {
        return ACL_SUCCESS;
    }
    const int32_t copyRet = aclrtMemcpy(workspace, sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE);
    if (copyRet != ACL_SUCCESS) {
        return copyRet;
    }
    const uint32_t launchRet = aclrtlaunch_body_slice_extract_kernel(
        tiling.blockDim, reinterpret_cast<aclrtStream>(stream),
        x, starts, sizes, steps, y, workspace, workspace);
    return (launchRet == 0U) ? ACL_SUCCESS : static_cast<int32_t>(launchRet);
}

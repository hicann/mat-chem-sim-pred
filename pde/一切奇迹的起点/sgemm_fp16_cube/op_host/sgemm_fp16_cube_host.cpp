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
#include <limits>

#include "acl/acl.h"
#include "sgemm_fp16_cube_tiling.h"

namespace {

constexpr int64_t kInt32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
constexpr uint64_t kTilingAlign = 256ULL;
constexpr int32_t kDefaultAicCores = 20;

uint64_t AlignTilingHeader()
{
    return (sizeof(SgemmFp16CubeTiling) + kTilingAlign - 1ULL) / kTilingAlign * kTilingAlign;
}

bool ValidPositiveDim(int64_t v)
{
    return v > 0 && v <= kInt32Max;
}

bool ValidExponent(int64_t s)
{
    return s >= -32 && s <= 32;
}

bool CheckTensorFits(int64_t batch, int64_t d0, int64_t d1)
{
    int64_t inner = 0;
    int64_t elems = 0;
    if (__builtin_mul_overflow(d0, d1, &inner)) {
        return false;
    }
    if (__builtin_mul_overflow(batch, inner, &elems)) {
        return false;
    }
    uint64_t bytes = 0ULL;
    return !__builtin_mul_overflow(static_cast<uint64_t>(elems), static_cast<uint64_t>(sizeof(float)), &bytes);
}

int32_t QueryAicCoreCount()
{
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS) {
        return kDefaultAicCores;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) != ACL_SUCCESS) {
        return kDefaultAicCores;
    }
    if (cores <= 0 || cores > 256) {
        return kDefaultAicCores;
    }
    return static_cast<int32_t>(cores);
}

bool ValidateLaunchInputs(
    void* a, void* b, void* c, void* workspace, void* stream,
    int64_t batch, int64_t m, int64_t n, int64_t k, int64_t sA, int64_t sB)
{
    if (a == nullptr || b == nullptr || c == nullptr || workspace == nullptr) {
        return false;
    }
    if (stream == nullptr || !ValidExponent(sA) || !ValidExponent(sB)) {
        return false;
    }
    if (!ValidPositiveDim(batch) || !ValidPositiveDim(m) || !ValidPositiveDim(n) || !ValidPositiveDim(k)) {
        return false;
    }
    return CheckTensorFits(batch, m, k) && CheckTensorFits(batch, k, n) && CheckTensorFits(batch, m, n);
}

}

extern "C" uint32_t aclrtlaunch_sgemm_fp16_cube_kernel(
    uint32_t blockDim, aclrtStream stream, void* a, void* b, void* c, void* workspace, void* tiling);

extern "C" uint64_t aclnnSgemmFp16CubeGetWorkspaceSize(
    int64_t batch, int64_t m, int64_t n, int64_t k, bool transpose_a, bool transpose_b)
{
    const uint64_t hdrBytes = AlignTilingHeader();
    if (!ValidPositiveDim(batch) || !ValidPositiveDim(m) || !ValidPositiveDim(n) || !ValidPositiveDim(k)) {
        return hdrBytes;
    }
    SgemmFp16CubeTiling plan{};
    sg_tiling::BuildSgemmTilingPlan(
        static_cast<int32_t>(batch), static_cast<int32_t>(m),
        static_cast<int32_t>(n), static_cast<int32_t>(k),
        11, 11, transpose_a, transpose_b, QueryAicCoreCount(), plan);
    return hdrBytes + plan.workspaceBytes;
}

extern "C" int32_t aclnnSgemmFp16Cube(
    void* a, void* b, void* c,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t s_a, int64_t s_b, bool transpose_a, bool transpose_b,
    void* workspace, uint64_t workspace_size, void* stream)
{
    if (!ValidateLaunchInputs(a, b, c, workspace, stream, batch, m, n, k, s_a, s_b)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    SgemmFp16CubeTiling plan{};
    sg_tiling::BuildSgemmTilingPlan(
        static_cast<int32_t>(batch), static_cast<int32_t>(m),
        static_cast<int32_t>(n), static_cast<int32_t>(k),
        static_cast<int32_t>(s_a), static_cast<int32_t>(s_b),
        transpose_a, transpose_b, QueryAicCoreCount(), plan);
    const uint64_t hdrBytes = AlignTilingHeader();
    if (workspace_size < hdrBytes + plan.workspaceBytes) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int32_t copyRet = aclrtMemcpy(
        workspace, sizeof(plan), &plan, sizeof(plan), ACL_MEMCPY_HOST_TO_DEVICE);
    if (copyRet != ACL_SUCCESS) {
        return copyRet;
    }
    void* scratch = static_cast<uint8_t*>(workspace) + hdrBytes;
    const uint32_t ret = aclrtlaunch_sgemm_fp16_cube_kernel(
        plan.blockDim, reinterpret_cast<aclrtStream>(stream), a, b, c, scratch, workspace);
    return (ret == 0U) ? ACL_SUCCESS : static_cast<int32_t>(ret);
}

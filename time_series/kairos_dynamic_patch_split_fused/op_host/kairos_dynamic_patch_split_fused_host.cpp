/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kairos_dynamic_patch_split_fused_host.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "acl/acl.h"
#include "kairos_dynamic_patch_split_fused_tiling.h"

namespace {

constexpr uint32_t kMaxAiVectorCores = 40U;
constexpr int64_t kMaxBatch = 4096;
constexpr int64_t kMaxInputPatches = 512;
constexpr int64_t kMaxPatchSize = 256;
constexpr int64_t kMaxExperts = 8;

bool AreNonNull(std::initializer_list<const void*> pointers)
{
    for (const void* ptr : pointers) {
        if (ptr == nullptr) {
            return false;
        }
    }
    return true;
}

bool InBounds(int64_t value, int64_t minValue, int64_t maxValue)
{
    return value >= minValue && value <= maxValue;
}

bool ArePatchDimsValid(int64_t inputPatches, int64_t outputPatches, int64_t patchSize)
{
    if (!InBounds(inputPatches, 1, kMaxInputPatches)) {
        return false;
    }
    if (!InBounds(outputPatches, inputPatches, 2 * inputPatches)) {
        return false;
    }
    return InBounds(patchSize, 8, kMaxPatchSize) && (patchSize % 8 == 0);
}

bool HasValidContract(
    int64_t batch,
    int64_t inputPatches,
    int64_t outputPatches,
    int64_t patchSize,
    int64_t experts)
{
    if (!InBounds(batch, 1, kMaxBatch) || !InBounds(experts, 1, kMaxExperts)) {
        return false;
    }
    if (!ArePatchDimsValid(inputPatches, outputPatches, patchSize)) {
        return false;
    }
    const int64_t maxElems = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    return batch <= (maxElems / (outputPatches * patchSize));
}

}  // namespace

extern "C" uint32_t aclrtlaunch_kairos_dynamic_patch_split_fused_kernel(
    uint32_t blockDim,
    aclrtStream stream,
    void* x,
    void* mask,
    void* size,
    void* weights,
    void* indices,
    void* toDivide,
    void* xOutput,
    void* maskOutput,
    void* sizeOutput,
    void* weightsOutput,
    void* indicesOutput,
    KairosDynamicPatchSplitFusedTiling* tiling);

extern "C" int32_t aclnnKairosDynamicPatchSplitFused(
    void* x,
    void* mask,
    void* size,
    void* weights,
    void* indices,
    void* to_divide,
    void* x_output,
    void* mask_output,
    void* size_output,
    void* weights_output,
    void* indices_output,
    int64_t batch,
    int64_t input_patches,
    int64_t output_patches,
    int64_t patch_size,
    int64_t experts,
    void* stream)
{
    const bool ptrsOk = AreNonNull({
        x, mask, size, weights, indices, to_divide,
        x_output, mask_output, size_output, weights_output, indices_output, stream});
    if (!ptrsOk ||
        !HasValidContract(batch, input_patches, output_patches, patch_size, experts)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    KairosDynamicPatchSplitFusedTiling tiling{
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(input_patches),
        static_cast<uint32_t>(output_patches),
        static_cast<uint32_t>(patch_size),
        static_cast<uint32_t>(experts)};

    const uint32_t blocks = std::min<uint32_t>(
        kMaxAiVectorCores, std::max<uint32_t>(1U, tiling.batch));
    const uint32_t rc = aclrtlaunch_kairos_dynamic_patch_split_fused_kernel(
        blocks,
        reinterpret_cast<aclrtStream>(stream),
        x,
        mask,
        size,
        weights,
        indices,
        to_divide,
        x_output,
        mask_output,
        size_output,
        weights_output,
        indices_output,
        &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

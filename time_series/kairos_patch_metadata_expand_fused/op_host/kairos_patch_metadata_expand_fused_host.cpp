/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kairos_patch_metadata_expand_fused_host.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "acl/acl.h"
#include "kairos_patch_metadata_expand_fused_tiling.h"

namespace {

constexpr uint32_t kMaxAiVectorCores = 40U;
constexpr int64_t kMaxBatch = 4096;
constexpr int64_t kMaxInputPatches = 256;
constexpr int64_t kMaxOutputPatches = 512;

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

bool HasValidContract(int64_t batch, int64_t inputPatches, int64_t outputPatches)
{
    if (!InBounds(batch, 1, kMaxBatch) || !InBounds(inputPatches, 1, kMaxInputPatches)) {
        return false;
    }
    const int64_t upperOut = std::min<int64_t>(2 * inputPatches, kMaxOutputPatches);
    if (!InBounds(outputPatches, inputPatches, upperOut)) {
        return false;
    }
    const int64_t maxElems = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    return batch <= (maxElems / (outputPatches * 2));
}

}  // namespace

extern "C" uint32_t aclrtlaunch_kairos_patch_metadata_expand_fused_kernel(
    uint32_t blockDim,
    aclrtStream stream,
    void* parentMapping,
    void* positionMapping,
    void* routingLevels,
    void* toDivide,
    void* outputParent,
    void* outputPosition,
    void* outputRouting,
    KairosPatchMetadataExpandFusedTiling* tiling);

extern "C" int32_t aclnnKairosPatchMetadataExpandFused(
    void* parent_mapping,
    void* position_mapping,
    void* routing_levels,
    void* to_divide,
    void* output_parent,
    void* output_position,
    void* output_routing,
    int64_t batch,
    int64_t input_patches,
    int64_t output_patches,
    void* stream)
{
    const bool ptrsOk = AreNonNull({
        parent_mapping, position_mapping, routing_levels, to_divide,
        output_parent, output_position, output_routing, stream});
    if (!ptrsOk || !HasValidContract(batch, input_patches, output_patches)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    KairosPatchMetadataExpandFusedTiling tiling{
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(input_patches),
        static_cast<uint32_t>(output_patches)};

    const uint32_t blocks = std::min<uint32_t>(
        kMaxAiVectorCores, std::max<uint32_t>(1U, tiling.batch));
    const uint32_t rc = aclrtlaunch_kairos_patch_metadata_expand_fused_kernel(
        blocks,
        reinterpret_cast<aclrtStream>(stream),
        parent_mapping,
        position_mapping,
        routing_levels,
        to_divide,
        output_parent,
        output_position,
        output_routing,
        &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

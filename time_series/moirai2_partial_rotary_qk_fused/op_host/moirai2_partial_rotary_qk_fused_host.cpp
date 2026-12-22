/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "moirai2_partial_rotary_qk_fused_host.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "acl/acl.h"
#include "moirai2_partial_rotary_qk_fused_tiling.h"

namespace {

constexpr uint32_t kMaxAiVectorCores = 40U;
constexpr int64_t kMaxBatch = 65536;
constexpr int64_t kMaxHeads = 256;
constexpr int64_t kMaxSequenceLength = 4096;
constexpr int64_t kMaxHeadDim = 256;
constexpr int64_t kMaxTableLength = 65536;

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

bool AreRotaryDimsValid(int64_t headDim, int64_t rotaryDim, int64_t tableLength)
{
    if (!InBounds(headDim, 8, kMaxHeadDim) || (headDim % 8 != 0)) {
        return false;
    }
    if (!InBounds(rotaryDim, 8, headDim) || (rotaryDim % 8 != 0)) {
        return false;
    }
    return InBounds(tableLength, 1, kMaxTableLength);
}

bool HasValidContract(
    int64_t batch,
    int64_t heads,
    int64_t sequenceLength,
    int64_t headDim,
    int64_t rotaryDim,
    int64_t tableLength)
{
    const bool seqOk = InBounds(batch, 1, kMaxBatch) &&
                       InBounds(heads, 1, kMaxHeads) &&
                       InBounds(sequenceLength, 1, kMaxSequenceLength);
    if (!seqOk || !AreRotaryDimsValid(headDim, rotaryDim, tableLength)) {
        return false;
    }
    const int64_t maxElems = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const int64_t perBatch = heads * sequenceLength * headDim;
    return batch <= (maxElems / perBatch);
}

}  // namespace

extern "C" uint32_t aclrtlaunch_moirai2_partial_rotary_qk_fused_kernel(
    uint32_t blockDim,
    aclrtStream stream,
    void* query,
    void* key,
    void* cosine,
    void* sine,
    void* sequenceId,
    void* queryOutput,
    void* keyOutput,
    Moirai2PartialRotaryQkFusedTiling* tiling);

extern "C" int32_t aclnnMoirai2PartialRotaryQkFused(
    void* query,
    void* key,
    void* cosine,
    void* sine,
    void* sequence_id,
    void* query_output,
    void* key_output,
    int64_t batch,
    int64_t heads,
    int64_t sequence_length,
    int64_t head_dim,
    int64_t rotary_dim,
    int64_t table_length,
    void* workspace,
    uint64_t workspace_size,
    void* stream)
{
    const bool ptrsOk = AreNonNull(
        {query, key, cosine, sine, sequence_id, query_output, key_output, stream});
    const bool wsOk = (workspace_size == 0ULL) || (workspace != nullptr);
    if (!ptrsOk || !wsOk ||
        !HasValidContract(batch, heads, sequence_length, head_dim, rotary_dim, table_length)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    Moirai2PartialRotaryQkFusedTiling tiling{
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(heads),
        static_cast<uint32_t>(sequence_length),
        static_cast<uint32_t>(head_dim),
        static_cast<uint32_t>(rotary_dim),
        static_cast<uint32_t>(table_length)};

    const uint64_t units = (batch >= 16)
                               ? static_cast<uint64_t>(batch)
                               : static_cast<uint64_t>(batch) * static_cast<uint64_t>(heads);
    const uint32_t blocks = static_cast<uint32_t>(
        std::min<uint64_t>(kMaxAiVectorCores, std::max<uint64_t>(1ULL, units)));
    const uint32_t rc = aclrtlaunch_moirai2_partial_rotary_qk_fused_kernel(
        blocks,
        reinterpret_cast<aclrtStream>(stream),
        query,
        key,
        cosine,
        sine,
        sequence_id,
        query_output,
        key_output,
        &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

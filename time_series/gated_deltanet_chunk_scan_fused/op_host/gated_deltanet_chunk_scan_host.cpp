/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Host launch shim for Gated DeltaNet matrix-memory recurrence scan.
 */

#include <algorithm>
#include <cstdint>

#include "acl/acl.h"
#include "gated_deltanet_chunk_scan_host.h"
#include "gated_deltanet_chunk_scan_tiling.h"

namespace {
constexpr uint32_t kMaxBlocks = 64U;
constexpr uint32_t kDefaultTileLen = 32U;
constexpr int64_t kMaxBatch = 256;
constexpr int64_t kMaxHeads = 32;
constexpr int64_t kMaxSeqLen = 4096;
constexpr int64_t kMinHeadDim = 8;
constexpr int64_t kMaxHeadDim = 64;

bool AreInputPointersValid(
    const void* q, const void* k, const void* v,
    const void* alpha, const void* beta)
{
    const bool qkvOk = (q != nullptr) && (k != nullptr) && (v != nullptr);
    const bool gateOk = (alpha != nullptr) && (beta != nullptr);
    return qkvOk && gateOk;
}

bool AreStateAndOutputPointersValid(
    const void* initState, const void* out,
    const void* finalState, const void* stream)
{
    const bool stateOk = (initState != nullptr) && (finalState != nullptr);
    const bool outOk = (out != nullptr) && (stream != nullptr);
    return stateOk && outOk;
}

bool IsInBounds(int64_t value, int64_t minVal, int64_t maxVal)
{
    return (value >= minVal) && (value <= maxVal);
}

bool AreDimensionsValid(
    int64_t batchSize, int64_t numHeads, int64_t seqLen, int64_t headDim)
{
    const bool bhOk = IsInBounds(batchSize, 1, kMaxBatch) &&
                      IsInBounds(numHeads, 1, kMaxHeads);
    const bool ldOk = IsInBounds(seqLen, 1, kMaxSeqLen) &&
                      IsInBounds(headDim, kMinHeadDim, kMaxHeadDim);
    return bhOk && ldOk && ((headDim % 8) == 0);
}
}  // namespace

extern "C" uint32_t aclrtlaunch_gated_deltanet_chunk_scan_kernel(
    uint32_t numBlocks, void* stream,
    void* q, void* k, void* v, void* alpha, void* beta, void* initState,
    void* out, void* finalState,
    GatedDeltanetChunkScanTiling* tiling);

extern "C" int32_t aclnnGatedDeltanetChunkScan(
    void* q, void* k, void* v,
    void* alpha, void* beta, void* initState,
    void* out, void* finalState,
    int64_t batch_size, int64_t num_heads, int64_t seq_len, int64_t head_dim,
    void* stream)
{
    if (!AreInputPointersValid(q, k, v, alpha, beta) ||
        !AreStateAndOutputPointersValid(initState, out, finalState, stream) ||
        !AreDimensionsValid(batch_size, num_heads, seq_len, head_dim)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    GatedDeltanetChunkScanTiling tiling{
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(num_heads),
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(head_dim),
        kDefaultTileLen};

    const uint32_t totalHeads =
        static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(num_heads);
    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, totalHeads));
    const uint32_t result = aclrtlaunch_gated_deltanet_chunk_scan_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        q, k, v, alpha, beta, initState, out, finalState, &tiling);
    return result == 0U ? ACL_SUCCESS : static_cast<int32_t>(result);
}

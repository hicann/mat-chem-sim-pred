/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <limits>
#include "acl/acl.h"
#include "batched_kalman_filter_rollout_tiling.h"

namespace {
constexpr uint32_t kMaxBlocks = 40U;
}

extern "C" uint32_t aclrtlaunch_batched_kalman_filter_rollout_kernel(
    uint32_t numBlocks, void* stream,
    void* z, void* u, void* x0, void* P0,
    void* FMat, void* BMat, void* HMat, void* QMat, void* RMat,
    void* xOut, void* POut,
    BatchedKalmanFilterRolloutTiling* tiling);

extern "C" int32_t aclnnBatchedKalmanFilterRollout(
    void* z, void* u, void* x0, void* P0,
    void* FMat, void* BMat, void* HMat, void* QMat, void* RMat,
    void* xOut, void* POut,
    int64_t batch_size, int64_t seq_len,
    int64_t d_x, int64_t d_z, int64_t d_u,
    void* stream)
{
    const void* required[] = {z, x0, P0, FMat, HMat, QMat, RMat, xOut, POut, stream};
    for (const void* ptr : required) {
        if (ptr == nullptr) {
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    if (batch_size <= 0 || seq_len <= 0 || d_x <= 0 || d_x > 4 ||
        d_z <= 0 || d_z > 2 || d_u < 0 || d_u > 2 ||
        batch_size > std::numeric_limits<int32_t>::max() ||
        seq_len > std::numeric_limits<int32_t>::max() ||
        (d_u > 0 && (!u || !BMat))) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t steps = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(seq_len);
    const uint64_t pBytesPerStep = sizeof(float) * static_cast<uint64_t>(d_x) * static_cast<uint64_t>(d_x);
    if (steps > std::numeric_limits<uint64_t>::max() / pBytesPerStep) {
        return ACL_ERROR_INVALID_PARAM;
    }

    BatchedKalmanFilterRolloutTiling tiling{
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(d_x),
        static_cast<uint32_t>(d_z),
        static_cast<uint32_t>(d_u)
    };

    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, static_cast<uint32_t>(batch_size)));
    const uint32_t result = aclrtlaunch_batched_kalman_filter_rollout_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        z, u, x0, P0, FMat, BMat, HMat, QMat, RMat, xOut, POut, &tiling);

    return result == 0U ? ACL_SUCCESS : static_cast<int32_t>(result);
}

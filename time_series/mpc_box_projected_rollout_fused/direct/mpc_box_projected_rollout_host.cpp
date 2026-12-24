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
#include <cmath>
#include <limits>
#include "acl/acl.h"
#include "mpc_box_projected_rollout_tiling.h"

// Direct launch only: the generated OPP host must not link against aclrtlaunch_*.
namespace {
constexpr uint32_t kMaxBlocks = 40U;
}

extern "C" uint32_t aclrtlaunch_mpc_box_projected_rollout_kernel(
    uint32_t, aclrtStream,
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    MpcBoxProjectedRolloutTiling*);

extern "C" int32_t aclnnMpcBoxProjectedRollout(
    void* x0, void* uInit, void* A, void* BMat, void* xRef,
    void* qDiag, void* rDiag, void* uMin, void* uMax,
    void* uOpt, void* u0Cmd,
    int64_t batch, int64_t horizon, int64_t nx, int64_t nu,
    int32_t num_iters, float step_size, void* stream)
{
    const void* required[] = {x0, uInit, A, BMat, xRef, qDiag, rDiag, uMin, uMax, uOpt, u0Cmd, stream};
    for (const void* ptr : required) {
        if (ptr == nullptr) {
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    if (batch <= 0 || batch > std::numeric_limits<int32_t>::max() ||
        horizon <= 0 || horizon > 32 || nx <= 0 || nx > 8 || nu <= 0 || nu > 4 ||
        num_iters <= 0 || num_iters > kMpcMaxIters ||
        !std::isfinite(step_size) || step_size <= 0.0f) {
        return ACL_ERROR_INVALID_PARAM;
    }

    MpcBoxProjectedRolloutTiling tiling{
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(horizon),
        static_cast<uint32_t>(nx),
        static_cast<uint32_t>(nu),
        static_cast<uint32_t>(num_iters),
        step_size
    };

    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, static_cast<uint32_t>(batch)));
    const uint32_t result = aclrtlaunch_mpc_box_projected_rollout_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        x0, uInit, A, BMat, xRef, qDiag, rDiag, uMin, uMax, uOpt, u0Cmd, &tiling);
    return result == 0U ? ACL_SUCCESS : static_cast<int32_t>(result);
}

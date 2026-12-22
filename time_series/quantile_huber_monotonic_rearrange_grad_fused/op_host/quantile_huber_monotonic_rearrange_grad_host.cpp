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
#include <cstdint>

#include "acl/acl.h"
#include "quantile_huber_monotonic_rearrange_grad_host.h"
#include "quantile_huber_monotonic_rearrange_grad_tiling.h"

namespace {

constexpr uint32_t kMaxBlocks = 48U;
constexpr uint32_t kRowTile = 128U;
constexpr int64_t kMaxRows = 262144;
constexpr int64_t kMaxQuantiles = 32;
constexpr float kMinKappa = 1.0e-6f;

bool HasNonNullBuffers(
    const void* rawQuantiles, const void* targets, const void* quantileLevels,
    const void* rearrangedOut, const void* gradRawOut, const void* rowLossOut,
    const void* stream)
{
    const bool inOk = (rawQuantiles != nullptr) && (targets != nullptr) && (quantileLevels != nullptr);
    const bool outOk = (rearrangedOut != nullptr) && (gradRawOut != nullptr) && (rowLossOut != nullptr);
    return inOk && outOk && (stream != nullptr);
}

bool HasValidParams(int64_t numRows, int64_t numQuantiles, float huberKappa)
{
    const bool shapeOk = (numRows >= 1) && (numRows <= kMaxRows) &&
                         (numQuantiles >= 2) && (numQuantiles <= kMaxQuantiles);
    return shapeOk && std::isfinite(huberKappa) && (huberKappa >= kMinKappa);
}

}  // namespace

extern "C" uint32_t aclrtlaunch_quantile_huber_monotonic_rearrange_grad_kernel(
    uint32_t numBlocks, void* stream,
    void* rawQuantiles, void* targets, void* quantileLevels,
    void* rearrangedOut, void* gradRawOut, void* rowLossOut,
    QuantileHuberMonotonicRearrangeGradTiling* tiling);

extern "C" int32_t aclnnQuantileHuberMonotonicRearrangeGrad(
    void* rawQuantiles, void* targets, void* quantileLevels,
    void* rearrangedOut, void* gradRawOut, void* rowLossOut,
    int64_t num_rows, int64_t num_quantiles, float huber_kappa, void* stream)
{
    if (!HasNonNullBuffers(
            rawQuantiles, targets, quantileLevels, rearrangedOut, gradRawOut, rowLossOut, stream) ||
        !HasValidParams(num_rows, num_quantiles, huber_kappa)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    QuantileHuberMonotonicRearrangeGradTiling tiling{
        static_cast<uint32_t>(num_rows),
        static_cast<uint32_t>(num_quantiles),
        huber_kappa};

    const uint32_t numTiles =
        (static_cast<uint32_t>(num_rows) + kRowTile - 1U) / kRowTile;
    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, numTiles));
    const uint32_t rc = aclrtlaunch_quantile_huber_monotonic_rearrange_grad_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        rawQuantiles, targets, quantileLevels,
        rearrangedOut, gradRawOut, rowLossOut, &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

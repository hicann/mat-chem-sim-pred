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
#include "hierarchical_forecast_mint_reconcile_host.h"
#include "hierarchical_forecast_mint_reconcile_tiling.h"

namespace {

constexpr uint32_t kMaxBlocks = 64U;
constexpr uint32_t kBatchTile = 16U;
constexpr int64_t kMaxBatchSize = 16384;
constexpr int64_t kMaxNTotal = 24;
constexpr int64_t kMaxMBottom = 16;
constexpr int64_t kMaxIters = 64;

bool HasNonNullBuffers(
    const void* yHat, const void* wInv, const void* sumMat,
    const void* yRecOut, const void* bBottomOut, const void* wlsLossOut, const void* stream)
{
    const bool inOk = (yHat != nullptr) && (wInv != nullptr) && (sumMat != nullptr);
    const bool outOk = (yRecOut != nullptr) && (bBottomOut != nullptr) && (wlsLossOut != nullptr);
    return inOk && outOk && (stream != nullptr);
}

bool HasValidParams(
    int64_t batchSize, int64_t nTotal, int64_t mBottom, int64_t pgIters, float regEps)
{
    const bool dimOk = (batchSize >= 1) && (batchSize <= kMaxBatchSize) &&
                       (mBottom >= 1) && (mBottom <= kMaxMBottom) &&
                       (nTotal >= mBottom) && (nTotal <= kMaxNTotal) &&
                       (pgIters >= 0) && (pgIters <= kMaxIters);
    const bool scalarOk = std::isfinite(regEps) && (regEps >= 1.0e-12f);
    return dimOk && scalarOk;
}

}  // namespace

extern "C" uint32_t aclrtlaunch_hierarchical_forecast_mint_reconcile_kernel(
    uint32_t numBlocks, void* stream,
    void* yHat, void* wInv, void* sumMat,
    void* yRecOut, void* bBottomOut, void* wlsLossOut,
    HierarchicalForecastMintReconcileTiling* tiling);

extern "C" int32_t aclnnHierarchicalForecastMintReconcile(
    void* yHat, void* wInv, void* sumMat,
    void* yRecOut, void* bBottomOut, void* wlsLossOut,
    int64_t batch_size, int64_t n_total, int64_t m_bottom,
    int64_t pg_iters, float reg_eps, void* stream)
{
    if (!HasNonNullBuffers(yHat, wInv, sumMat, yRecOut, bBottomOut, wlsLossOut, stream) ||
        !HasValidParams(batch_size, n_total, m_bottom, pg_iters, reg_eps)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    HierarchicalForecastMintReconcileTiling tiling{
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(n_total),
        static_cast<uint32_t>(m_bottom),
        static_cast<uint32_t>(pg_iters),
        reg_eps};

    const uint32_t numTiles =
        (static_cast<uint32_t>(batch_size) + kBatchTile - 1U) / kBatchTile;
    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, numTiles));
    const uint32_t rc = aclrtlaunch_hierarchical_forecast_mint_reconcile_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        yHat, wInv, sumMat, yRecOut, bBottomOut, wlsLossOut, &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

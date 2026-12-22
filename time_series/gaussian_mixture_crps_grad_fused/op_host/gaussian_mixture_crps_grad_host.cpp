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
#include "gaussian_mixture_crps_grad_host.h"
#include "gaussian_mixture_crps_grad_tiling.h"

namespace {

constexpr uint32_t kMaxBlocks = 64U;
constexpr uint32_t kBatchTile = 64U;
constexpr int64_t kMaxBatchSize = 65536;
constexpr int64_t kMaxNumComp = 16;

bool HasNonNullBuffers(
    const void* yTarget, const void* weights, const void* means, const void* stds,
    const void* crpsOut, const void* gradWeightOut, const void* gradMeanOut,
    const void* gradStdOut, const void* stream)
{
    const bool inOk = (yTarget != nullptr) && (weights != nullptr) &&
                      (means != nullptr) && (stds != nullptr);
    const bool outOk = (crpsOut != nullptr) && (gradWeightOut != nullptr) &&
                       (gradMeanOut != nullptr) && (gradStdOut != nullptr);
    return inOk && outOk && (stream != nullptr);
}

bool HasValidParams(int64_t batchSize, int64_t numComp, float minStd)
{
    const bool dimOk = (batchSize >= 1) && (batchSize <= kMaxBatchSize) &&
                       (numComp >= 1) && (numComp <= kMaxNumComp);
    const bool scalarOk = std::isfinite(minStd) && (minStd >= 1.0e-8f);
    return dimOk && scalarOk;
}

}  // namespace

extern "C" uint32_t aclrtlaunch_gaussian_mixture_crps_grad_kernel(
    uint32_t numBlocks, void* stream,
    void* yTarget, void* weights, void* means, void* stds,
    void* crpsOut, void* gradWeightOut, void* gradMeanOut, void* gradStdOut,
    GaussianMixtureCrpsGradTiling* tiling);

extern "C" int32_t aclnnGaussianMixtureCrpsGrad(
    void* yTarget, void* weights, void* means, void* stds,
    void* crpsOut, void* gradWeightOut, void* gradMeanOut, void* gradStdOut,
    int64_t batch_size, int64_t num_comp, float min_std, void* stream)
{
    if (!HasNonNullBuffers(
            yTarget, weights, means, stds, crpsOut, gradWeightOut, gradMeanOut, gradStdOut, stream) ||
        !HasValidParams(batch_size, num_comp, min_std)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    GaussianMixtureCrpsGradTiling tiling{
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(num_comp),
        min_std};

    const uint32_t numTiles =
        (static_cast<uint32_t>(batch_size) + kBatchTile - 1U) / kBatchTile;
    const uint32_t blockDim = std::min(kMaxBlocks, std::max(1U, numTiles));
    const uint32_t rc = aclrtlaunch_gaussian_mixture_crps_grad_kernel(
        blockDim, reinterpret_cast<aclrtStream>(stream),
        yTarget, weights, means, stds, crpsOut, gradWeightOut, gradMeanOut, gradStdOut, &tiling);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

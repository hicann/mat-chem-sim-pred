/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_REVIN_NORM_TILING_H
#define TIME_SERIES_REVIN_NORM_TILING_H

#include <cmath>
#include <cstdint>

namespace revin_norm
{

constexpr int64_t kMaxBatch = 8192;
constexpr int64_t kMaxLength = 4096;
constexpr int64_t kMaxChannels = 64;
constexpr int64_t kMaxElements = int64_t{1} << 28;
constexpr uint32_t kDefaultMaxCores = 40U;

constexpr uint32_t kPathLen1 = 0U;
constexpr uint32_t kPathContigC1 = 1U;
constexpr uint32_t kPathWideC64 = 2U;
constexpr uint32_t kPathGeneral = 3U;

union FloatBits
{
    float f;
    uint32_t u;
};

struct RevINNormTilingPlan
{
    uint32_t batch;
    uint32_t length;
    uint32_t channels;
    uint32_t affine;
    uint32_t epsBits;
    uint32_t pathKey;
    uint32_t blockDim;
    uint32_t tileRows;
};

inline uint32_t FloatToBits(float v)
{
    FloatBits b{};
    b.f = v;
    return b.u;
}

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline bool ValidateRevINArgs(int64_t batch, int64_t length, int64_t channels, float eps)
{
    if (batch <= 0 || batch > kMaxBatch || length < 1 || length > kMaxLength || channels <= 0 ||
        channels > kMaxChannels)
    {
        return false;
    }
    if (!std::isfinite(eps) || eps < 0.0F)
    {
        return false;
    }
    const int64_t bl = batch * length;
    if (bl > kMaxElements)
    {
        return false;
    }
    return bl * channels <= kMaxElements;
}

inline bool PlanRevINNorm(int64_t batch, int64_t length, int64_t channels, float eps, bool affine,
                          uint32_t availableCores, RevINNormTilingPlan* plan)
{
    if (plan == nullptr || availableCores == 0U || !ValidateRevINArgs(batch, length, channels, eps))
    {
        return false;
    }
    *plan = RevINNormTilingPlan{};
    const uint32_t bU = static_cast<uint32_t>(batch);
    const uint32_t lU = static_cast<uint32_t>(length);
    const uint32_t cU = static_cast<uint32_t>(channels);
    const uint32_t maxCores = MinU32(availableCores, 24U);

    plan->batch = bU;
    plan->length = lU;
    plan->channels = cU;
    plan->affine = affine ? 1U : 0U;
    plan->epsBits = FloatToBits(eps);

    if (lU == 1U)
    {
        plan->pathKey = kPathLen1;
        const uint32_t total = bU * cU;
        const uint32_t work = (total + 63U) / 64U;
        plan->blockDim = MinU32(maxCores, (work > 0U) ? work : 1U);
        plan->tileRows = 1U;
        return true;
    }
    if (cU == 1U)
    {
        plan->pathKey = kPathContigC1;
        plan->blockDim = MinU32(maxCores, bU);
        plan->tileRows = lU;
        return true;
    }
    if (cU == 64U && lU >= 8U)
    {
        plan->pathKey = kPathWideC64;
        plan->blockDim = MinU32(maxCores, bU);
        plan->tileRows = MinU32(lU, 64U);
        return true;
    }
    plan->pathKey = kPathGeneral;
    plan->blockDim = MinU32(maxCores, bU);
    const uint32_t maxRows = (cU > 0U) ? (4096U / cU) : 1U;
    plan->tileRows = MinU32(lU, (maxRows > 0U) ? maxRows : 1U);
    return true;
}

}  // namespace revin_norm

#endif  // TIME_SERIES_REVIN_NORM_TILING_H

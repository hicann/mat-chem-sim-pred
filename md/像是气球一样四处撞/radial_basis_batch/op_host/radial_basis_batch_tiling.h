/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MD_RADIAL_BASIS_BATCH_TILING_H
#define MD_RADIAL_BASIS_BATCH_TILING_H

#include <cmath>
#include <cstdint>

namespace radial_basis_batch
{

constexpr int64_t kMaxEdges = 64000000;
constexpr int64_t kMaxNb = 16;
constexpr int64_t kMaxOutElements = int64_t{1} << 28;
constexpr uint32_t kDefaultMaxCores = 40U;
constexpr uint32_t kEdgeGroupAlign = 32U;

union FloatBits
{
    float f;
    uint32_t u;
};

struct RadialBasisTilingPlan
{
    uint32_t totalEdges;
    uint32_t nb;
    uint32_t pOrder;
    uint32_t isHalf;
    uint32_t rcBits;
    uint32_t rminBits;
    uint32_t c0Bits;
    uint32_t blockDim;
};

inline uint32_t FloatToBits(float v)
{
    FloatBits b{};
    b.f = v;
    return b.u;
}

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline bool ValidateRadialBasisArgs(int64_t totalEdges, float rc, float rmin, int64_t nb, int64_t pOrder)
{
    if (totalEdges < 1 || totalEdges > kMaxEdges || nb < 1 || nb > kMaxNb)
    {
        return false;
    }
    if (totalEdges * nb > kMaxOutElements)
    {
        return false;
    }
    if (!std::isfinite(rc) || !std::isfinite(rmin))
    {
        return false;
    }
    if (rc < 3.0F || rc > 8.0F || rmin < 0.5F || rmin > 2.0F || (rc - rmin) < 1.0F)
    {
        return false;
    }
    return pOrder == 4 || pOrder == 5;
}

inline bool PlanRadialBasisBatch(int64_t totalEdges, float rc, float rmin, int64_t nb, int64_t pOrder, bool isHalf,
                                 uint32_t availableCores, RadialBasisTilingPlan* plan)
{
    if (plan == nullptr || availableCores == 0U || !ValidateRadialBasisArgs(totalEdges, rc, rmin, nb, pOrder))
    {
        return false;
    }
    *plan = RadialBasisTilingPlan{};
    plan->totalEdges = static_cast<uint32_t>(totalEdges);
    plan->nb = static_cast<uint32_t>(nb);
    plan->pOrder = static_cast<uint32_t>(pOrder);
    plan->isHalf = isHalf ? 1U : 0U;
    plan->rcBits = FloatToBits(rc);
    plan->rminBits = FloatToBits(rmin);
    const double span = static_cast<double>(rc) - static_cast<double>(rmin);
    plan->c0Bits = FloatToBits(static_cast<float>(std::sqrt((span > 0.0) ? (2.0 / span) : 0.0)));

    const uint32_t maxCores = MinU32(availableCores, 24U);
    const uint32_t groups = (plan->totalEdges + 255U) >> 8;
    plan->blockDim = MinU32(maxCores, (groups > 0U) ? groups : 1U);
    return true;
}

}  // namespace radial_basis_batch

#endif  // MD_RADIAL_BASIS_BATCH_TILING_H

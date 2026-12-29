/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MD_SPHERICAL_HARMONICS_YLM_TILING_H
#define MD_SPHERICAL_HARMONICS_YLM_TILING_H

#include <cstdint>

namespace spherical_harmonics_ylm
{

constexpr int64_t kMaxDirs = int64_t{1} << 22;
constexpr int64_t kMaxLmax = 4;
constexpr int64_t kMaxOutElements = int64_t{1} << 25;
constexpr uint32_t kDefaultMaxCores = 40U;

struct SphericalHarmonicsTilingPlan
{
    uint32_t totalDirs;
    uint32_t lmax;
    uint32_t outDim;
    uint32_t blockDim;
};

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline bool ValidateYlmArgs(int64_t totalDirs, int64_t lmax)
{
    if (totalDirs < 1 || totalDirs > kMaxDirs || lmax < 0 || lmax > kMaxLmax)
    {
        return false;
    }
    const int64_t outDim = (lmax + 1) * (lmax + 1);
    return totalDirs * outDim <= kMaxOutElements;
}

inline bool PlanSphericalHarmonicsYlm(int64_t totalDirs, int64_t lmax, uint32_t availableCores,
                                      SphericalHarmonicsTilingPlan* plan)
{
    if (plan == nullptr || availableCores == 0U || !ValidateYlmArgs(totalDirs, lmax))
    {
        return false;
    }
    *plan = SphericalHarmonicsTilingPlan{};
    plan->totalDirs = static_cast<uint32_t>(totalDirs);
    plan->lmax = static_cast<uint32_t>(lmax);
    plan->outDim = static_cast<uint32_t>((lmax + 1) * (lmax + 1));

    const uint32_t maxCores = MinU32(availableCores, 24U);
    const uint32_t groups = (plan->totalDirs + 255U) >> 8;
    plan->blockDim = MinU32(maxCores, (groups > 0U) ? groups : 1U);
    return true;
}

}  // namespace spherical_harmonics_ylm

#endif  // MD_SPHERICAL_HARMONICS_YLM_TILING_H

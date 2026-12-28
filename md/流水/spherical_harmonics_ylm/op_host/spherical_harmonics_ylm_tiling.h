/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPHERICAL_HARMONICS_YLM_TILING_H_
#define SPHERICAL_HARMONICS_YLM_TILING_H_

#include <cstdint>

struct SphericalHarmonicsYlmTiling
{
    uint32_t kind;
    int32_t lmax;
    int64_t total;
    uint64_t tc;
};

namespace ylm_host_plan
{
constexpr uint32_t kDeg0One = 1U;
constexpr uint32_t kDeg1One = 2U;
constexpr uint32_t kDeg1Short8 = 3U;
constexpr uint32_t kDeg1Reduce = 4U;
constexpr uint32_t kDeg2Short16 = 5U;
constexpr uint32_t kScalarD3 = 6U;
constexpr uint32_t kDeg3Short16 = 7U;
constexpr uint32_t kDeg3Reduce = 8U;
constexpr uint32_t kDeg3P896 = 9U;
constexpr uint32_t kDeg4Reduce = 10U;
constexpr uint32_t kDeg4S896 = 11U;
constexpr uint32_t kFallback = 12U;

constexpr int64_t kBytesPerAiv = 4480;

inline uint64_t PackSpan(int64_t total, int64_t span)
{
    return (static_cast<uint64_t>(total) & 0xFFFFFFFFULL) | (static_cast<uint64_t>(span) << 32);
}

inline int64_t CeilDivPos(int64_t num, int64_t den)
{
    if (den == 0 || den < 0)
    {
        return 1;
    }
    return (num + den - 1) / den;
}

inline int64_t SelectSteppedMix(int64_t aiv, int64_t capMix, int64_t total)
{
    int64_t mix = (aiv + 1) >> 1;
    if (mix <= 1)
    {
        mix = 1;
    }
    else if (mix <= 2)
    {
        mix = 2;
    }
    else if (mix <= 5)
    {
        mix = 5;
    }
    else
    {
        mix = capMix;
    }
    if (mix > capMix)
    {
        mix = capMix;
    }
    if (mix > total)
    {
        mix = total;
    }
    return mix;
}

inline int64_t ComputeSpanAlign8(int64_t total, int64_t effAiv)
{
    int64_t span = CeilDivPos(total, effAiv);
    if (effAiv > 1 || total >= 32)
    {
        span = (span + 7) & ~7LL;
    }
    return span;
}

inline void PlanDeg0(int64_t total, int64_t outBytes, int64_t capMix,
                     SphericalHarmonicsYlmTiling& t, uint32_t& blockDim)
{
    if (total == 1)
    {
        t.kind = kDeg0One;
        return;
    }
    int64_t mix = (CeilDivPos(outBytes, kBytesPerAiv) + 1) >> 1;
    if (mix < 1)
    {
        mix = 1;
    }
    if (mix > capMix)
    {
        mix = capMix;
    }
    if (mix > total)
    {
        mix = total;
    }
    const int64_t span = ComputeSpanAlign8(total, mix * 2);
    t.kind = kFallback;
    t.tc = PackSpan(total, span);
    blockDim = static_cast<uint32_t>(mix);
}

inline void PlanDeg1(int64_t total, int64_t outBytes, int64_t capMix,
                     SphericalHarmonicsYlmTiling& t, uint32_t& blockDim)
{
    if (total == 1)
    {
        t.kind = kDeg1One;
        return;
    }
    if (total <= 8)
    {
        t.kind = kDeg1Short8;
        return;
    }
    int64_t aiv = CeilDivPos(outBytes, kBytesPerAiv);
    if (outBytes >= 2048 && aiv < 2)
    {
        aiv = 2;
    }
    const int64_t mix = SelectSteppedMix(aiv, capMix, total);
    const int64_t span = ComputeSpanAlign8(total, mix * 2);
    t.tc = PackSpan(total, span);
    t.kind = (span <= 128) ? kDeg1Reduce : kFallback;
    blockDim = static_cast<uint32_t>(mix);
}

inline void PlanDeg2(int64_t total, int64_t outBytes, int64_t capMix,
                     SphericalHarmonicsYlmTiling& t, uint32_t& blockDim)
{
    if (total <= 16)
    {
        t.kind = kDeg2Short16;
        return;
    }
    const int64_t aiv = CeilDivPos(outBytes, kBytesPerAiv);
    const int64_t mix = SelectSteppedMix(aiv, capMix, total);
    const int64_t span = (CeilDivPos(total, mix * 2) + 7) & ~7LL;
    t.kind = kFallback;
    t.tc = PackSpan(total, span);
    blockDim = static_cast<uint32_t>(mix);
}

inline void PlanDeg3(int64_t total, int64_t outBytes, int64_t capMix,
                     SphericalHarmonicsYlmTiling& t, uint32_t& blockDim)
{
    if (outBytes <= 256)
    {
        const int64_t sc = (total >= 4) ? ((total + 1) >> 1) : total;
        t.kind = kScalarD3;
        t.tc = PackSpan(total, sc);
        return;
    }
    if (total <= 16)
    {
        t.kind = kDeg3Short16;
        return;
    }
    const int64_t aiv = CeilDivPos(outBytes, kBytesPerAiv);
    const int64_t mix = SelectSteppedMix(aiv, capMix, total);
    const int64_t span = ComputeSpanAlign8(total, mix * 2);
    t.tc = PackSpan(total, span);
    t.kind = (span <= 128) ? kDeg3Reduce : kDeg3P896;
    blockDim = static_cast<uint32_t>(mix);
}

inline void PlanDeg4(int64_t total, int64_t outBytes, int64_t capMix,
                     SphericalHarmonicsYlmTiling& t, uint32_t& blockDim)
{
    if (outBytes <= 512)
    {
        t.kind = kFallback;
        t.tc = PackSpan(total, total);
        return;
    }
    int64_t aiv = CeilDivPos(outBytes, kBytesPerAiv);
    if (outBytes >= 2048 && aiv < 2)
    {
        aiv = 2;
    }
    int64_t mix = SelectSteppedMix(aiv, capMix, total);
    int64_t span = CeilDivPos(total, mix * 2);
    if (total >= 32)
    {
        if (span > 64)
        {
            span = (span + 127) & ~127LL;
            const int64_t needM = (CeilDivPos(total, span) + 1) >> 1;
            if (needM >= 1 && needM < mix)
            {
                mix = needM;
            }
        }
        else
        {
            span = (span + 7) & ~7LL;
        }
    }
    t.tc = PackSpan(total, span);
    t.kind = (span <= 64) ? kDeg4Reduce : kDeg4S896;
    blockDim = static_cast<uint32_t>(mix);
}

inline bool BuildPlan(int64_t total, int64_t lmax, int64_t availCores, SphericalHarmonicsYlmTiling& t,
                      uint32_t& blockDim)
{
    if (total <= 0 || lmax < 0 || lmax > 4 || availCores <= 0)
    {
        return false;
    }
    if (total > static_cast<int64_t>(UINT32_MAX))
    {
        return false;
    }
    const int64_t comp = (lmax + 1) * (lmax + 1);
    const int64_t elemBytes = comp * 4LL;
    int64_t outBytes = 0;
    if (__builtin_mul_overflow(total, elemBytes, &outBytes))
    {
        return false;
    }
    int64_t capMix = (availCores <= 24) ? (availCores >> 1) : (availCores >> 2);
    if (capMix < 1)
    {
        capMix = 1;
    }

    t = SphericalHarmonicsYlmTiling{};
    t.lmax = static_cast<int32_t>(lmax);
    t.total = total;
    blockDim = 1U;

    switch (lmax)
    {
        case 0: PlanDeg0(total, outBytes, capMix, t, blockDim); return true;
        case 1: PlanDeg1(total, outBytes, capMix, t, blockDim); return true;
        case 2: PlanDeg2(total, outBytes, capMix, t, blockDim); return true;
        case 3: PlanDeg3(total, outBytes, capMix, t, blockDim); return true;
        default: PlanDeg4(total, outBytes, capMix, t, blockDim); return true;
    }
}
}  // namespace ylm_host_plan

#endif  // SPHERICAL_HARMONICS_YLM_TILING_H_

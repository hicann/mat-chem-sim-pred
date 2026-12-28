/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RADIAL_BASIS_BATCH_TILING_H_
#define RADIAL_BASIS_BATCH_TILING_H_

#include <cstdint>
#include <limits>

struct RadialBasisBatchTiling
{
    uint32_t kind;
    uint32_t nb;
    uint32_t order;
    uint32_t isFp16;
    uint64_t totalN;
    uint64_t descOrSlice;
    float rLo;
    float rHi;
    float yMul;
    float qMul;
};

namespace rbf_interleaved_v53e {

static constexpr double kAlphaD   =  1.0140920782e+00;
static constexpr double kG2EffD   =  1.1298991341e+00;
static constexpr double kBetaD    =  8.1223452643e-01;
static constexpr double kG2EffBD  =  2.7455126580e+00;

union DoubleBits {
    double d;
    uint64_t u;
};

static inline uint64_t DoubleToBits(double val) {
    DoubleBits bits{};
    bits.d = val;
    return bits.u;
}

static inline double BitsToDouble(uint64_t raw) {
    DoubleBits bits{};
    bits.u = raw;
    return bits.d;
}

static inline uint64_t CeilDivU64(uint64_t num, uint64_t den) {
    if (den == 0ULL) {
        return 0ULL;
    }
    return (num + den - 1ULL) / den;
}

static inline double ComputeRoot2D(double val) {
    if (val <= 0.0) {
        return 0.0;
    }
    const uint64_t raw = DoubleToBits(val);
    const int64_t ex = static_cast<int64_t>((raw >> 52) & 0x7FFULL) - 1023LL;
    const int64_t hx = (ex >= 0) ? (ex >> 1) : -((-ex + 1) >> 1);
    const uint64_t g = static_cast<uint64_t>(hx + 1023LL) << 52;
    double x = BitsToDouble(g) * 1.4142135623730951;
    for (int i = 0; i < 8; ++i) {
        if (x == 0.0 || x < 0.0) {
            return 0.0;
        }
        x = 0.5 * (x + val / x);
    }
    return x;
}

static inline double ComputeRootND(double val, int32_t deg) {
    if (val <= 0.0 || deg <= 0) {
        return 0.0;
    }
    if (deg == 1) {
        return val;
    }
    const uint64_t raw = DoubleToBits(val);
    const int64_t ex = static_cast<int64_t>((raw >> 52) & 0x7FFULL) - 1023LL;
    const int64_t degI64 = static_cast<int64_t>(deg);
    if (degI64 == 0LL) {
        return 0.0;
    }
    const uint64_t g = static_cast<uint64_t>(ex / degI64 + 1023LL) << 52;
    double x = BitsToDouble(g);
    const double dn = static_cast<double>(deg);
    if (dn == 0.0) {
        return 0.0;
    }
    const double invD = 1.0 / dn;
    for (int i = 0; i < 12; ++i) {
        double pwr = 1.0;
        for (int32_t k = 1; k < deg; ++k) {
            pwr *= x;
        }
        if (pwr == 0.0 || pwr < 0.0) {
            return 0.0;
        }
        x = ((dn - 1.0) * x + val / pwr) * invD;
    }
    return x;
}

struct CenteredFactors {
    float rLo;
    float rHi;
    float yMul3;
    float qMul3;
    float yMul4;
    float qMul4;
};

// Centered algebraic factorization of sin(pi*s)/(pi*s) and 2*cos(pi*s) in y = (r - rMid) * yMul,
// folding runtime normalization sqrt(2/(rc-rMin))/(rc-rMin) into the cutoff envelope scale qMul.
static inline CenteredFactors MakeCenteredFactors(double rLoD, double rHiD, int32_t order) {
    CenteredFactors cf{};
    const double span = rHiD - rLoD;
    const bool badSpan = (span == 0.0 || span < 0.0);
    const bool badHi = (rHiD == 0.0 || rHiD < 0.0);
    if (badSpan || badHi) {
        return cf;
    }
    const double invS = 1.0 / span;
    const double norm = ComputeRoot2D(2.0 * invS) * invS;
    cf.rLo   = static_cast<float>(rLoD);
    cf.rHi   = static_cast<float>(rHiD);
    cf.yMul3 = static_cast<float>(kAlphaD * invS);
    cf.qMul3 = static_cast<float>(-ComputeRootND(norm * (rHiD * invS) * kG2EffD, order + 1) / rHiD);
    cf.yMul4 = static_cast<float>(-kBetaD * invS);
    cf.qMul4 = static_cast<float>(-ComputeRootND(norm * (rHiD * invS) * kG2EffBD, order + 1) / rHiD);
    return cf;
}

struct GridSpec {
    uint32_t clusters;
    uint32_t aivs;
};

static inline GridSpec ComputeGridSpec(
    uint64_t nEdges, uint32_t grain, uint32_t align, uint32_t clusCap)
{
    if (grain == 0U || align == 0U || clusCap == 0U) {
        return GridSpec{1U, 1U};
    }
    const uint64_t maxAct = CeilDivU64(nEdges, static_cast<uint64_t>(align));
    const uint32_t maxAiv = clusCap * 2U;
    uint64_t want = CeilDivU64(nEdges, static_cast<uint64_t>(grain));
    if (want < 1ULL) { want = 1ULL; }
    if (want > maxAct && maxAct > 0ULL) { want = maxAct; }
    if (want > static_cast<uint64_t>(maxAiv)) { want = static_cast<uint64_t>(maxAiv); }
    const uint32_t wAiv = static_cast<uint32_t>(want);
    uint32_t clus = (wAiv + 1U) >> 1;
    if (clus < 1U) { clus = 1U; }
    if (clus > clusCap) { clus = clusCap; }
    uint32_t eff = 1U;
    if (wAiv > 1U) {
        uint32_t full = clus * 2U;
        if (static_cast<uint64_t>(full) > maxAct && maxAct > 0ULL) { full = static_cast<uint32_t>(maxAct); }
        eff = (full > 0U) ? full : 1U;
    }
    return GridSpec{clus, eff};
}

static inline GridSpec ComputeSingleTileGrid(uint64_t nEdges, uint32_t align, uint32_t dieClus) {
    if (nEdges <= 64ULL) {
        return GridSpec{1U, 1U};
    }
    if (nEdges <= 512ULL) {
        return GridSpec{1U, 2U};
    }
    return ComputeGridSpec(nEdges, 256U, align, dieClus);
}

} // namespace rbf_interleaved_v53e

namespace rbf_host_plan
{
constexpr uint32_t kKindSingleF16 = 1U;
constexpr uint32_t kKindSingleF32Narrow = 2U;
constexpr uint32_t kKindSingleF32Wide = 3U;
constexpr uint32_t kKindPipe8F32 = 4U;
constexpr uint32_t kKindFallback = 5U;

inline bool ValidatePlanArgs(uint64_t nEdges, float rC, float rMin, int64_t nB, int64_t orderP,
                             uint32_t isFp16, int64_t availCores)
{
    const bool badShape = (nEdges == 0ULL || nB <= 0 || nB > 1024);
    const bool badMeta = (orderP < 0 || orderP > 32 || availCores <= 0 || isFp16 > 1U);
    if (badShape || badMeta)
    {
        return false;
    }
    if (!(rC > rMin) || rMin < 0.0F)
    {
        return false;
    }
    const uint64_t nbU64 = static_cast<uint64_t>(nB);
    uint64_t totalOut = 0ULL;
    if (__builtin_mul_overflow(nEdges, nbU64, &totalOut))
    {
        return false;
    }
    return totalOut <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
}

inline uint64_t ComputePerCoreAligned(uint64_t nEdges, uint32_t aivs, uint64_t alignMask)
{
    if (aivs <= 1U)
    {
        return nEdges;
    }
    const uint64_t q = rbf_interleaved_v53e::CeilDivU64(nEdges, static_cast<uint64_t>(aivs));
    return (q + alignMask) & ~alignMask;
}

inline uint64_t PackSingleTileDesc(uint64_t nEdges, uint64_t perCore, uint32_t nb, int32_t order)
{
    return (nEdges & 0xFFFFFFULL) | ((perCore & 0xFFFFULL) << 24) |
           (static_cast<uint64_t>(nb & 31U) << 40) | (static_cast<uint64_t>(order) << 45);
}

inline bool TryPlanSingleF16(uint64_t nEdges, uint32_t nb, int32_t order, uint32_t dieClus,
                             const rbf_interleaved_v53e::CenteredFactors& cf,
                             RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    const rbf_interleaved_v53e::GridSpec gs = rbf_interleaved_v53e::ComputeSingleTileGrid(nEdges, 16U, dieClus);
    const uint64_t perCore = ComputePerCoreAligned(nEdges, gs.aivs, 15ULL);
    if (perCore > 256ULL)
    {
        return false;
    }
    t.kind = kKindSingleF16;
    t.descOrSlice = PackSingleTileDesc(nEdges, perCore, nb, order);
    t.yMul = cf.yMul3;
    t.qMul = cf.qMul3;
    blockDim = gs.clusters;
    return true;
}

inline bool TryPlanSingleF32Narrow(uint64_t nEdges, uint32_t nb, int32_t order, uint32_t dieClus,
                                   const rbf_interleaved_v53e::CenteredFactors& cf,
                                   RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    const rbf_interleaved_v53e::GridSpec gs = rbf_interleaved_v53e::ComputeGridSpec(nEdges, 64U, 8U, dieClus);
    const uint64_t perCore = ComputePerCoreAligned(nEdges, gs.aivs, 7ULL);
    if (perCore > 256ULL)
    {
        return false;
    }
    t.kind = kKindSingleF32Narrow;
    t.descOrSlice = PackSingleTileDesc(nEdges, perCore, nb, order);
    t.yMul = cf.yMul3;
    t.qMul = cf.qMul3;
    blockDim = gs.clusters;
    return true;
}

inline bool TryPlanSingleF32Wide(uint64_t nEdges, uint32_t nb, int32_t order, uint32_t dieClus,
                                 const rbf_interleaved_v53e::CenteredFactors& cf,
                                 RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    rbf_interleaved_v53e::GridSpec gs{1U, 1U};
    if (nEdges <= 64ULL)
    {
        gs = rbf_interleaved_v53e::GridSpec{1U, 1U};
    }
    else if (nEdges <= 1024ULL)
    {
        const uint32_t c5 = (dieClus >= 5U) ? 5U : dieClus;
        gs = rbf_interleaved_v53e::GridSpec{c5, c5 * 2U};
    }
    else
    {
        gs = rbf_interleaved_v53e::ComputeGridSpec(nEdges, 256U, 8U, dieClus);
    }
    const uint64_t perCore = ComputePerCoreAligned(nEdges, gs.aivs, 7ULL);
    if (perCore > 256ULL)
    {
        return false;
    }
    t.kind = kKindSingleF32Wide;
    t.descOrSlice = PackSingleTileDesc(nEdges, perCore, nb, order);
    t.yMul = cf.yMul4;
    t.qMul = cf.qMul4;
    blockDim = gs.clusters;
    return true;
}

inline bool TryPlanSingleTile(uint64_t nEdges, uint32_t nb, int32_t order, uint32_t isFp16, uint32_t dieClus,
                              const rbf_interleaved_v53e::CenteredFactors& cf,
                              RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    const bool fastOrder = (order == 5 || order == 4);
    if (!fastOrder || nb > 16U || nEdges > 0xFFFFFFULL)
    {
        return false;
    }
    if (isFp16 != 0U)
    {
        return TryPlanSingleF16(nEdges, nb, order, dieClus, cf, t, blockDim);
    }
    const bool isNarrow = (nb == 1U || nb == 2U || nb == 8U) && nEdges <= 1024ULL;
    if (isNarrow)
    {
        return TryPlanSingleF32Narrow(nEdges, nb, order, dieClus, cf, t, blockDim);
    }
    const bool isWide = nb > 8U || (nb >= 3U && nb <= 7U && nEdges <= 1024ULL);
    if (isWide)
    {
        return TryPlanSingleF32Wide(nEdges, nb, order, dieClus, cf, t, blockDim);
    }
    return false;
}

inline void PlanPipe8F32(uint64_t nEdges, uint32_t nb, int32_t order, uint32_t dieClus, uint32_t maxClus,
                         const rbf_interleaved_v53e::CenteredFactors& cf,
                         RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    const uint32_t streamCap = (nEdges * static_cast<uint64_t>(nb) > 3000000ULL) ? maxClus : dieClus;
    const rbf_interleaved_v53e::GridSpec gs = rbf_interleaved_v53e::ComputeGridSpec(nEdges, 1536U, 16U, streamCap);
    t.kind = kKindPipe8F32;
    t.descOrSlice = (nEdges & 0xFFFFFFFFFFFFULL) | (static_cast<uint64_t>(nb & 31U) << 48) |
                    (static_cast<uint64_t>(order) << 53);
    t.yMul = cf.yMul3;
    t.qMul = cf.qMul3;
    blockDim = gs.clusters;
}

inline void PlanFallback(uint64_t nEdges, uint32_t isFp16, uint32_t maxClus,
                         const rbf_interleaved_v53e::CenteredFactors& cf,
                         RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    const uint32_t align = (isFp16 != 0U) ? 16U : 8U;
    const rbf_interleaved_v53e::GridSpec gs = rbf_interleaved_v53e::ComputeGridSpec(nEdges, 256U, align, maxClus);
    const uint64_t mask = static_cast<uint64_t>(align - 1U);
    const uint32_t safeAivs = (gs.aivs == 0U) ? 1U : gs.aivs;
    t.kind = kKindFallback;
    t.descOrSlice = (rbf_interleaved_v53e::CeilDivU64(nEdges, static_cast<uint64_t>(safeAivs)) + mask) & ~mask;
    t.yMul = cf.yMul4;
    t.qMul = cf.qMul4;
    blockDim = gs.clusters;
}

inline bool BuildPlan(uint64_t nEdges, float rC, float rMin, int64_t nB, int64_t orderP, uint32_t isFp16,
                      int64_t availCores, RadialBasisBatchTiling& t, uint32_t& blockDim)
{
    if (!ValidatePlanArgs(nEdges, rC, rMin, nB, orderP, isFp16, availCores))
    {
        return false;
    }
    const uint32_t nb = static_cast<uint32_t>(nB);
    const int32_t order = static_cast<int32_t>(orderP);
    const uint32_t maxCores = static_cast<uint32_t>(availCores);
    const uint32_t maxClus = (maxCores >= 2U) ? (maxCores >> 1) : 1U;
    const uint32_t dieClus = (maxClus > 10U) ? 10U : maxClus;
    const rbf_interleaved_v53e::CenteredFactors cf =
        rbf_interleaved_v53e::MakeCenteredFactors(static_cast<double>(rMin), static_cast<double>(rC), order);

    t = RadialBasisBatchTiling{};
    t.nb = nb;
    t.order = static_cast<uint32_t>(order);
    t.isFp16 = isFp16;
    t.totalN = nEdges;
    t.rLo = cf.rLo;
    t.rHi = cf.rHi;

    if (TryPlanSingleTile(nEdges, nb, order, isFp16, dieClus, cf, t, blockDim))
    {
        return true;
    }
    if (isFp16 == 0U && nb <= 8U)
    {
        PlanPipe8F32(nEdges, nb, order, dieClus, maxClus, cf, t, blockDim);
        return true;
    }
    PlanFallback(nEdges, isFp16, maxClus, cf, t, blockDim);
    return true;
}

}  // namespace rbf_host_plan

#endif  // RADIAL_BASIS_BATCH_TILING_H_

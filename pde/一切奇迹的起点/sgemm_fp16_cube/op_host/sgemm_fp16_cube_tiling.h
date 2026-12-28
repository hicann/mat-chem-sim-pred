/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SGEMM_FP16_CUBE_TILING_H
#define SGEMM_FP16_CUBE_TILING_H

#include <cstdint>

struct alignas(32) SgemmFp16CubeTiling {
    int32_t batch;
    int32_t m;
    int32_t n;
    int32_t k;
    uint32_t route;
    uint32_t trFlags;
    uint32_t blockDim;
    uint32_t reserved;
    int32_t param0;
    int32_t param1;
    int32_t kStep;
    int32_t splitPacked;
    uint64_t workspaceBytes;
};

namespace sg_tiling {

enum RouteId : uint32_t {
    ROUTE_TINY = 0U,
    ROUTE_MICRO = 1U,
    ROUTE_DEKKER = 2U,
    ROUTE_SPLITK_SINGLE = 3U,
    ROUTE_SPLITK_DUAL = 4U,
    ROUTE_SLIM_RHS32 = 5U,
    ROUTE_SWIZ_SINGLE = 6U,
    ROUTE_SWIZ_DUAL = 7U,
    ROUTE_REUSE_WAVE = 8U,
    ROUTE_GENERAL_TILED = 9U,
    ROUTE_OUTER_K1 = 10U,
    ROUTE_FALLBACK = 11U
};

struct PlanContext {
    int32_t b;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t sA;
    int32_t sB;
    bool tA;
    bool tB;
    int32_t aicCores;
    int32_t dieCores;
    uint32_t trFlags;
};

inline int32_t SafeDiv32(int32_t num, int32_t den) { return (den == 0) ? 0 : (num / den); }
inline int64_t SafeDiv64(int64_t num, int64_t den) { return (den == 0) ? 0 : (num / den); }
inline bool IsPow2Aligned(int32_t val, int32_t align) { return (val & (align - 1)) == 0; }
inline bool IsDivisible(int32_t num, int32_t den) { return (den > 0) && ((num % den) == 0); }
inline bool MulFitsI64(int64_t lhs, int64_t rhs, int64_t& out) { return !__builtin_mul_overflow(lhs, rhs, &out); }

inline int32_t SnapDieGrid(int32_t work, int32_t dieCores, int32_t aicCores)
{
    if (work <= 1) {
        return 1;
    }
    if (work <= 2 && dieCores >= 2) {
        return 2;
    }
    if (work <= 5 && dieCores >= 5) {
        return 5;
    }
    return (work <= dieCores) ? dieCores : aicCores;
}

inline int32_t PackSplitExponents(int32_t sA, int32_t sB)
{
    const uint32_t hi = static_cast<uint32_t>(static_cast<uint16_t>(sA));
    const uint32_t lo = static_cast<uint32_t>(static_cast<uint16_t>(sB));
    return static_cast<int32_t>((hi << 16U) | lo);
}

inline void FillCommon(const PlanContext& ctx, uint32_t route, int32_t blockDim, SgemmFp16CubeTiling& out)
{
    out.batch = ctx.b;
    out.m = ctx.m;
    out.n = ctx.n;
    out.k = ctx.k;
    out.route = route;
    out.trFlags = ctx.trFlags;
    out.blockDim = static_cast<uint32_t>(blockDim > 0 ? blockDim : 1);
    out.reserved = 0U;
    out.param0 = 0;
    out.param1 = 0;
    out.kStep = 0;
    out.splitPacked = PackSplitExponents(ctx.sA, ctx.sB);
    out.workspaceBytes = 0ULL;
}

inline bool TryPlanTiny(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    int64_t p0 = 0;
    int64_t p1 = 0;
    int64_t total = 0;
    if (!MulFitsI64(ctx.b, ctx.m, p0) || !MulFitsI64(ctx.n, ctx.k, p1) || !MulFitsI64(p0, p1, total)) {
        return false;
    }
    if (total > 64LL) {
        return false;
    }
    FillCommon(ctx, ROUTE_TINY, 1, out);
    return true;
}

inline bool TryPlanMicro(const PlanContext& ctx, bool fractal16, SgemmFp16CubeTiling& out)
{
    if (!fractal16 || ctx.m > 64 || ctx.n > 64 || ctx.k > 64) {
        return false;
    }
    const bool areaOk = (ctx.m * ctx.k <= 4096) && (ctx.k * ctx.n <= 4096) && (ctx.m * ctx.n <= 4096);
    if (!areaOk || ctx.b > ctx.dieCores) {
        return false;
    }
    const bool splitOk = (ctx.b < 2) && !ctx.tA && (ctx.m >= 32) && IsPow2Aligned(ctx.m, 32);
    const int32_t mSplit = (splitOk && ctx.dieCores >= 2) ? 2 : 1;
    const int32_t grid = SnapDieGrid(ctx.b * mSplit, ctx.dieCores, ctx.aicCores);
    if (ctx.b * mSplit > grid) {
        return false;
    }
    FillCommon(ctx, ROUTE_MICRO, grid, out);
    out.param0 = mSplit;
    return true;
}

inline bool CheckDekkerConstraints(const PlanContext& ctx, int32_t useGrid, uint64_t& wsOut)
{
    const int32_t nNGrp = ctx.n >> 8;
    const int32_t nNPan = ctx.n >> 7;
    const int32_t aAivs = useGrid - nNPan;
    if (nNGrp <= 0 || !IsDivisible(useGrid, nNGrp) || aAivs < 4) {
        return false;
    }
    const int32_t mGrp = SafeDiv32(useGrid, nNGrp);
    const int32_t maxTmTot = SafeDiv32((ctx.m >> 4) + mGrp - 1, mGrp) << 4;
    const int32_t maxTm0 = (((maxTmTot >> 4) + 1) >> 1) << 4;
    const int32_t maxTm1 = maxTmTot - maxTm0;
    const int32_t maxRowsA = SafeDiv32((ctx.m >> 4) + aAivs - 1, aAivs) << 4;
    const int64_t denom = static_cast<int64_t>(ctx.m) * ctx.k +
                          static_cast<int64_t>(ctx.k) * ctx.n +
                          static_cast<int64_t>(ctx.m) * ctx.n;
    const int64_t ops = static_cast<int64_t>(ctx.m) * ctx.n * ctx.k;
    const int64_t intensity = SafeDiv64(ops, denom);
    const int64_t wsBytes = static_cast<int64_t>(ctx.k >> 6) *
                            (2LL * ctx.m * 64LL + static_cast<int64_t>(nNPan) * 16384LL) * 2LL;
    const bool tileOk = (intensity >= 256LL) && (maxTmTot <= 256) && (maxTm0 <= 128) && (maxTm1 <= 128);
    if (!tileOk || maxRowsA * 256 > 32768 || wsBytes <= 0 || wsBytes > 32LL * 1024LL * 1024LL) {
        return false;
    }
    wsOut = static_cast<uint64_t>(wsBytes);
    return true;
}

inline bool TryPlanDekker(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const bool isNN = !ctx.tA && !ctx.tB;
    const bool aligned = IsPow2Aligned(ctx.m, 32) && IsPow2Aligned(ctx.n, 256) && IsPow2Aligned(ctx.k, 256);
    if (!isNN || ctx.b >= 2 || !aligned) {
        return false;
    }
    if (ctx.m < 640 || ctx.n < 512 || ctx.k < 512 || ctx.aicCores < 20) {
        return false;
    }
    uint64_t wsBytes = 0ULL;
    const int32_t useGrid = 20;
    if (!CheckDekkerConstraints(ctx, useGrid, wsBytes)) {
        return false;
    }
    FillCommon(ctx, ROUTE_DEKKER, useGrid, out);
    out.workspaceBytes = wsBytes;
    return true;
}

inline bool TryPlanSplitKSingle(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    if (ctx.m > 128 || ctx.n > 128 || !IsPow2Aligned(ctx.m * ctx.n, 64)) {
        return false;
    }
    const bool use128 = (ctx.m <= 64) && (ctx.n <= 64) && IsPow2Aligned(ctx.k, 128);
    const int32_t ks = use128 ? 128 : 64;
    const bool sramOk = (ctx.m * ks * 4 <= 32768) && (ks * ctx.n * 4 <= 32768) && (ctx.m * ctx.n * 4 <= 65536);
    if (!sramOk || SafeDiv32(ctx.k, ks) < ctx.dieCores) {
        return false;
    }
    FillCommon(ctx, ROUTE_SPLITK_SINGLE, ctx.dieCores, out);
    out.kStep = ks;
    return true;
}

inline bool TryPlanSplitKDual(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const bool aligned = IsPow2Aligned(ctx.m, 128) && IsPow2Aligned(ctx.n, 256) && IsPow2Aligned(ctx.aicCores, 2);
    if (!aligned || ctx.m < 128 || ctx.n < 256 || ctx.aicCores < 16) {
        return false;
    }
    const int32_t mnPairs = (ctx.m >> 7) * (ctx.n >> 8);
    if (!IsDivisible(ctx.dieCores, mnPairs) || (ctx.k >> 6) < SafeDiv32(ctx.aicCores, mnPairs)) {
        return false;
    }
    FillCommon(ctx, ROUTE_SPLITK_DUAL, ctx.aicCores, out);
    out.kStep = 64;
    return true;
}

inline bool TryPlanSplitK(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    if (ctx.tA || ctx.tB || ctx.b >= 2) {
        return false;
    }
    if (!IsPow2Aligned(ctx.m, 64) || !IsPow2Aligned(ctx.n, 64) || !IsPow2Aligned(ctx.k, 256)) {
        return false;
    }
    if (ctx.m > 512 || ctx.n > 512 || ctx.k < 8 * ctx.m || ctx.k < 8 * ctx.n) {
        return false;
    }
    return TryPlanSplitKSingle(ctx, out) || TryPlanSplitKDual(ctx, out);
}

inline bool TryPlanSlimRhs(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const bool isNN = !ctx.tA && !ctx.tB;
    if (!isNN || ctx.n < 1 || ctx.n >= 16 || !IsPow2Aligned(ctx.k, 8)) {
        return false;
    }
    if (ctx.k < 64 || ctx.k > 14336 || ctx.b < 1 || ctx.b > ctx.aicCores) {
        return false;
    }
    const int64_t vol = static_cast<int64_t>(ctx.b) * ctx.m * ctx.k;
    const int32_t budget = (vol >= 262144LL) ? ctx.aicCores : ctx.dieCores;
    int32_t gM = SafeDiv32(budget, ctx.b);
    if (gM > ctx.m) {
        gM = ctx.m;
    }
    if (gM < 1) {
        return false;
    }
    const int32_t mMax = SafeDiv32(ctx.m + gM - 1, gM);
    const int32_t mPadMax = (mMax + 15) & ~15;
    const int32_t nAct = ctx.b * gM;
    if (mPadMax > 64 || static_cast<int64_t>(mPadMax) * ctx.k * 4LL > 262144LL || nAct > budget) {
        return false;
    }
    const int32_t grid = SnapDieGrid(nAct, ctx.dieCores, ctx.aicCores);
    FillCommon(ctx, ROUTE_SLIM_RHS32, grid, out);
    out.param0 = gM;
    out.workspaceBytes = static_cast<uint64_t>(ctx.b) * static_cast<uint64_t>(ctx.k) * 32ULL * sizeof(float);
    return true;
}

inline bool TryPlanSwizSingle(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const int32_t nTiles = (ctx.n >= 256) ? (ctx.n >> 7) : (ctx.n >> 6);
    const int32_t tn = SafeDiv32(ctx.n, nTiles);
    const int32_t targetCores = (ctx.b < 2) ? ctx.dieCores : ctx.aicCores;
    const int32_t bnTiles = ctx.b * nTiles;
    int32_t mStrips = (bnTiles > 0 && IsDivisible(targetCores, bnTiles)) ? SafeDiv32(targetCores, bnTiles) : 0;
    const int32_t m16 = ctx.m >> 4;
    if (mStrips > 0 && m16 < mStrips * 2) {
        mStrips = ctx.m >> 5;
    }
    if (nTiles <= 0 || mStrips <= 0 || m16 < mStrips * 2) {
        return false;
    }
    const int32_t maxTm = SafeDiv32(m16 + mStrips - 1, mStrips) << 4;
    const int32_t ks = ctx.k >> 2;
    const bool sramOk = (maxTm <= 64) && (maxTm * ks * 4 <= 16384) && (ks * tn * 4 <= 32768);
    if (!sramOk || maxTm * tn * 4 > 65536 || !IsPow2Aligned(ks, 8)) {
        return false;
    }
    const int32_t grid = SnapDieGrid(ctx.b * mStrips * nTiles, ctx.dieCores, ctx.aicCores);
    FillCommon(ctx, ROUTE_SWIZ_SINGLE, grid, out);
    out.param0 = mStrips;
    out.param1 = nTiles;
    return true;
}

inline bool TryPlanSwizDual(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    if (ctx.b < 2 || !IsPow2Aligned(ctx.n, 256) || ctx.n < 256) {
        return false;
    }
    const int32_t nPairs = ctx.n >> 8;
    const int32_t bn = ctx.b * nPairs;
    int32_t dStrips = (bn > 0 && bn <= ctx.dieCores && IsDivisible(ctx.dieCores, bn))
                      ? SafeDiv32(ctx.dieCores, bn)
                      : 0;
    const int32_t m16 = ctx.m >> 4;
    if (dStrips > 0 && m16 < dStrips * 2) {
        dStrips = ctx.m >> 5;
    }
    if (dStrips <= 0 || m16 < dStrips * 2) {
        return false;
    }
    const int32_t maxTm = SafeDiv32(m16 + dStrips - 1, dStrips) << 4;
    const int32_t ks = ctx.k >> 2;
    const bool sramOk = (maxTm <= 64) && (maxTm * ks * 4 <= 16384) && (ks * 128 * 4 <= 32768);
    if (!sramOk || maxTm * 128 * 4 > 65536 || !IsPow2Aligned(ks, 8)) {
        return false;
    }
    const int32_t grid = SnapDieGrid(ctx.b * dStrips * nPairs, ctx.dieCores, ctx.aicCores);
    FillCommon(ctx, ROUTE_SWIZ_DUAL, grid, out);
    out.param0 = dStrips;
    out.param1 = nPairs;
    return true;
}

inline bool TryPlanSwizzle4(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const bool isNN = !ctx.tA && !ctx.tB;
    const bool aligned = IsPow2Aligned(ctx.m, 16) && IsPow2Aligned(ctx.n, 64) && IsPow2Aligned(ctx.k, 64);
    if (!isNN || !aligned || ctx.k < 64 || ctx.k > 256) {
        return false;
    }
    if (ctx.m > 512 || ctx.n > 512) {
        return false;
    }
    if (TryPlanSwizSingle(ctx, out)) {
        return true;
    }
    return TryPlanSwizDual(ctx, out);
}

inline bool TryPlanReuseWave(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const bool isNN = !ctx.tA && !ctx.tB;
    if (!isNN || !IsPow2Aligned(ctx.k, 64) || !IsPow2Aligned(ctx.n, 256) || ctx.n < 256) {
        return false;
    }
    const int32_t nPairs = ctx.n >> 8;
    int32_t mStrips = (ctx.m + 127) >> 7;
    if (ctx.b * nPairs <= ctx.dieCores && IsDivisible(ctx.dieCores, ctx.b * nPairs)) {
        mStrips = SafeDiv32(ctx.dieCores, ctx.b * nPairs);
    } else if (nPairs <= ctx.dieCores && IsDivisible(ctx.dieCores, nPairs)) {
        mStrips = SafeDiv32(ctx.dieCores, nPairs);
    }
    const int32_t m16 = ctx.m >> 4;
    if (mStrips <= 0 || m16 < mStrips) {
        return false;
    }
    int32_t maxTm = SafeDiv32(m16 + mStrips - 1, mStrips) << 4;
    if (maxTm > 128) {
        mStrips = (ctx.m + 127) >> 7;
        maxTm = SafeDiv32(m16 + mStrips - 1, mStrips) << 4;
    }
    if (maxTm > 128 || maxTm * 256 > 32768 || maxTm * 512 > 65536) {
        return false;
    }
    const int32_t grid = SnapDieGrid(ctx.b * mStrips * nPairs, ctx.dieCores, ctx.aicCores);
    FillCommon(ctx, ROUTE_REUSE_WAVE, grid, out);
    out.param0 = mStrips;
    out.param1 = nPairs;
    out.kStep = 64;
    return true;
}

inline int32_t PickGeneralM(int32_t m, int32_t ks)
{
    if (m <= 128 && static_cast<int64_t>(m) * ks * 4LL <= 32768LL) {
        return m;
    }
    int32_t tm = 128;
    while (tm > 16 && (!IsDivisible(m, tm) || static_cast<int64_t>(tm) * ks * 4LL > 32768LL)) {
        tm >>= 1;
    }
    return tm;
}

inline int32_t PickGeneralN(int32_t n, int32_t tm, int32_t ks)
{
    if (n <= 128 && static_cast<int64_t>(ks) * n * 4LL <= 32768LL && static_cast<int64_t>(tm) * n * 4LL <= 65536LL) {
        return n;
    }
    int32_t tn = 128;
    while (tn > 16) {
        const bool bad = !IsDivisible(n, tn) || static_cast<int64_t>(ks) * tn * 4LL > 32768LL;
        if (!bad && static_cast<int64_t>(tm) * tn * 4LL <= 65536LL) {
            break;
        }
        tn >>= 1;
    }
    return tn;
}

inline bool TryPlanGeneralCube(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const int32_t ks = IsPow2Aligned(ctx.k, 64) ? 64 : (IsPow2Aligned(ctx.k, 32) ? 32 : 16);
    const int32_t tm = PickGeneralM(ctx.m, ks);
    const int32_t tn = PickGeneralN(ctx.n, tm, ks);
    if (!IsDivisible(ctx.m, tm) || !IsDivisible(ctx.n, tn) || !IsDivisible(ctx.k, ks)) {
        return false;
    }
    const int32_t totalTiles = ctx.b * SafeDiv32(ctx.m, tm) * SafeDiv32(ctx.n, tn);
    const int32_t grid = SnapDieGrid(totalTiles, ctx.dieCores, ctx.aicCores);
    FillCommon(ctx, ROUTE_GENERAL_TILED, grid, out);
    out.param0 = tm;
    out.param1 = tn;
    out.kStep = ks;
    return true;
}

inline bool TryPlanOuterK1(const PlanContext& ctx, SgemmFp16CubeTiling& out)
{
    const bool isNN = !ctx.tA && !ctx.tB;
    if (ctx.k >= 2 || ctx.b >= 2 || !isNN) {
        return false;
    }
    if (!IsPow2Aligned(ctx.m, 8) || !IsPow2Aligned(ctx.n, 64) || ctx.n > 512) {
        return false;
    }
    const int32_t blockDim = (ctx.m >= 512) ? ctx.aicCores : ctx.dieCores;
    const int32_t aivGrid = blockDim << 1;
    const int32_t maxRows = SafeDiv32((ctx.m >> 3) + aivGrid - 1, aivGrid) << 3;
    if (maxRows > 512 || 8 * ctx.n * 4 > 32768) {
        return false;
    }
    FillCommon(ctx, ROUTE_OUTER_K1, blockDim, out);
    return true;
}

inline bool TryPlanSpecialized(const PlanContext& ctx, bool fractal16, SgemmFp16CubeTiling& out)
{
    if (TryPlanTiny(ctx, out) || TryPlanMicro(ctx, fractal16, out) || TryPlanDekker(ctx, out)) {
        return true;
    }
    return TryPlanSplitK(ctx, out) || TryPlanSlimRhs(ctx, out) || TryPlanSwizzle4(ctx, out);
}

inline void BuildSgemmTilingPlan(int32_t b, int32_t m, int32_t n, int32_t k,
                                 int32_t sA, int32_t sB, bool tA, bool tB,
                                 int32_t coreCount, SgemmFp16CubeTiling& out)
{
    const int32_t aicCores = (coreCount > 0) ? coreCount : 20;
    const int32_t dieCores = (aicCores >= 16) ? (aicCores >> 1) : aicCores;
    const uint32_t trFlags = (tA ? 1U : 0U) | (tB ? 2U : 0U);
    const PlanContext ctx{b, m, n, k, sA, sB, tA, tB, aicCores, dieCores, trFlags};
    const bool fractal16 = IsPow2Aligned(m, 16) && IsPow2Aligned(n, 16) && IsPow2Aligned(k, 16);
    if (TryPlanSpecialized(ctx, fractal16, out)) {
        return;
    }
    if (fractal16 && (TryPlanReuseWave(ctx, out) || TryPlanGeneralCube(ctx, out))) {
        return;
    }
    if (TryPlanOuterK1(ctx, out)) {
        return;
    }
    FillCommon(ctx, ROUTE_FALLBACK, SnapDieGrid(b * m, dieCores, aicCores), out);
}

}

#endif

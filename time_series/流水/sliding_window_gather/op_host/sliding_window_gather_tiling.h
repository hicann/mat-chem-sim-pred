/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SLIDING_WINDOW_GATHER_TILING_H_
#define SLIDING_WINDOW_GATHER_TILING_H_

#include <cstdint>
#include <limits>

struct SlidingWindowGatherTiling
{
    uint32_t seqLen;
    uint32_t channels;
    uint32_t winTotal;
    uint32_t windowSize;
    uint32_t stride;
    uint32_t dilation;
    uint32_t dtype;
    uint32_t mode;
    uint64_t meta0;
    uint64_t meta1;
    uint64_t meta2;
    uint64_t meta3;
};

namespace swg_tiling
{
constexpr uint32_t kModeFallback = 0U;
constexpr uint32_t kModeMixCopy = 1U;
constexpr uint32_t kModeMixGatherW4C2 = 2U;
constexpr uint32_t kModeMixGather1D = 3U;
constexpr uint32_t kModeMixSparseW8 = 4U;
constexpr uint32_t kModeAivContig1Shot = 5U;
constexpr uint32_t kModeAivHov32k = 6U;
constexpr uint32_t kModeAivMed64 = 7U;
constexpr uint32_t kModeAivOv4xDbuf8 = 8U;

constexpr uint64_t kTilingKeyAiv = 0ULL;
constexpr uint64_t kTilingKeyMix = 1ULL;

struct LaunchPlan
{
    SlidingWindowGatherTiling tiling{};
    uint32_t blockDim = 1U;
    uint64_t tilingKey = kTilingKeyAiv;
};

struct PlanParams
{
    int64_t seqLen = 0;
    int64_t channels = 0;
    int64_t win = 0;
    int64_t stride = 0;
    int64_t dilation = 0;
    int64_t winTotal = 0;
    int64_t allRows = 0;
    int64_t yBytes = 0;
    int64_t iBytes = 0;
    int64_t dieAiv = 1;
    uint32_t dtype = 0U;
    bool ptrsAligned32 = false;
};

inline int64_t SafeDiv(int64_t num, int64_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return num / den;
}

inline int64_t SafeMod(int64_t num, int64_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return num % den;
}

inline int64_t CeilDiv(int64_t num, int64_t den)
{
    if (den == 0 || den < 0) {
        return 0;
    }
    return (num + den - 1) / den;
}

inline uint64_t CeilDivU64(uint64_t num, uint64_t den)
{
    if (den == 0ULL) {
        return 0ULL;
    }
    return (num + den - 1ULL) / den;
}

inline bool ComputeWindowCount(int64_t seqLen, int64_t win, int64_t stride, int64_t dilation, int64_t& outP)
{
    if (seqLen <= 0 || win <= 0 || stride <= 0 || dilation <= 0)
    {
        return false;
    }
    int64_t prod = 0;
    if (__builtin_mul_overflow(win - 1, dilation, &prod) || prod > std::numeric_limits<int64_t>::max() - 1)
    {
        return false;
    }
    const int64_t span = prod + 1;
    if (seqLen < span)
    {
        outP = 0;
        return true;
    }
    outP = SafeDiv(seqLen - span, stride) + 1;
    return true;
}

inline bool ValidatePlanInputs(int64_t seqLen, int64_t channels, int64_t win, int64_t stride, int64_t dilation,
                               uint32_t dtype, int64_t vectorCores)
{
    const bool dimsPos = (seqLen > 0) && (channels > 0) && (win > 0);
    const bool stepPos = (stride > 0) && (dilation > 0) && (vectorCores > 0);
    if (!dimsPos || !stepPos || dtype > 1U)
    {
        return false;
    }
    const int64_t u32Max = static_cast<int64_t>(UINT32_MAX);
    const bool dimsFit = (seqLen <= u32Max) && (channels <= u32Max) && (win <= u32Max);
    const bool stepFit = (stride <= u32Max) && (dilation <= u32Max);
    return dimsFit && stepFit;
}

inline bool ComputeByteMetrics(PlanParams& params)
{
    if (__builtin_mul_overflow(params.winTotal, params.win, &params.allRows))
    {
        return false;
    }
    const int64_t elemBytes = (params.dtype == 1U) ? 2 : 4;
    int64_t yElems = 0;
    if (__builtin_mul_overflow(params.allRows, params.channels, &yElems) ||
        __builtin_mul_overflow(yElems, elemBytes, &params.yBytes))
    {
        return false;
    }
    params.iBytes = params.allRows * 4;
    return true;
}

inline void InitDefaultPlan(const PlanParams& params, LaunchPlan& plan)
{
    plan = LaunchPlan{};
    plan.tiling.seqLen = static_cast<uint32_t>(params.seqLen);
    plan.tiling.channels = static_cast<uint32_t>(params.channels);
    plan.tiling.winTotal = static_cast<uint32_t>(params.winTotal);
    plan.tiling.windowSize = static_cast<uint32_t>(params.win);
    plan.tiling.stride = static_cast<uint32_t>(params.stride);
    plan.tiling.dilation = static_cast<uint32_t>(params.dilation);
    plan.tiling.dtype = params.dtype;
    plan.tiling.mode = kModeFallback;
    plan.blockDim = 1U;
    plan.tilingKey = kTilingKeyAiv;
}

inline bool TryMixCopy(const PlanParams& p, LaunchPlan& plan)
{
    if (p.dilation >= 2 || p.stride != p.win || p.yBytes > 2048 || p.iBytes > 2048)
    {
        return false;
    }
    const uint64_t yM32 = ((p.yBytes & 31LL) == 0) ? (1ULL << 48) : 0ULL;
    const uint64_t iM32 = ((p.iBytes & 31LL) == 0) ? (1ULL << 49) : 0ULL;
    const uint64_t pairs = static_cast<uint64_t>((p.allRows + 1) >> 1);
    plan.tiling.mode = kModeMixCopy;
    plan.tiling.meta0 = static_cast<uint64_t>(p.yBytes) | (static_cast<uint64_t>(p.iBytes) << 16) |
                        (pairs << 32) | yM32 | iM32;
    plan.blockDim = 1U;
    plan.tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryMixGatherW4C2(const PlanParams& p, LaunchPlan& plan)
{
    const bool shapeOk = (p.channels == 2) && (p.win == 4) && (p.dilation < 2);
    const bool winOk = (p.winTotal >= 2) && (p.winTotal <= 16);
    if (!shapeOk || !winOk)
    {
        return false;
    }
    const int64_t inBytes = ((p.winTotal - 1) * p.stride + 4) * 8;
    if (((inBytes + 31) & ~31LL) > 16384 || p.stride > 65535)
    {
        return false;
    }
    plan.tiling.mode = kModeMixGatherW4C2;
    plan.tiling.meta0 = static_cast<uint64_t>((inBytes + 31) >> 5) |
                        (static_cast<uint64_t>(p.winTotal) << 16) |
                        (static_cast<uint64_t>(p.iBytes) << 32) |
                        (static_cast<uint64_t>(p.stride) << 48);
    plan.blockDim = 1U;
    plan.tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryMixGather1D(const PlanParams& p, LaunchPlan& plan)
{
    if (p.channels >= 2 || p.allRows > 64)
    {
        return false;
    }
    const int64_t inBytes = ((p.winTotal - 1) * p.stride + (p.win - 1) * p.dilation + 1) * 4;
    if (((inBytes + 31) & ~31LL) > 32768)
    {
        return false;
    }
    plan.tiling.mode = kModeMixGather1D;
    plan.tiling.meta0 = static_cast<uint64_t>((inBytes + 31) >> 5) |
                        (static_cast<uint64_t>(p.iBytes) << 16) |
                        (static_cast<uint64_t>(p.winTotal) << 32) |
                        (static_cast<uint64_t>(p.win) << 48);
    plan.tiling.meta1 = static_cast<uint64_t>(static_cast<uint32_t>(p.stride)) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(p.dilation)) << 32);
    plan.blockDim = 1U;
    plan.tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryMixSparseW8(const PlanParams& p, LaunchPlan& plan)
{
    const bool shapeOk = (p.dilation < 2) && (p.channels < 2) && (p.win == 8);
    const bool strideOk = (p.stride > 8) && ((p.stride & 7) == 0);
    const bool winOk = (p.winTotal >= 2) && (p.winTotal <= 64);
    if (!shapeOk || !strideOk || !winOk)
    {
        return false;
    }
    const int64_t blkStep = p.stride >> 3;
    const int64_t inBlks = (p.winTotal - 1) * blkStep + 1;
    if (inBlks > 512 || (blkStep << 3) > 255 || p.stride > 0xFFFFFFLL)
    {
        return false;
    }
    plan.tiling.mode = kModeMixSparseW8;
    plan.tiling.meta0 = static_cast<uint64_t>(p.winTotal) | (static_cast<uint64_t>(inBlks) << 16) |
                        (static_cast<uint64_t>(blkStep) << 32) | (static_cast<uint64_t>(p.stride) << 40);
    plan.blockDim = 1U;
    plan.tilingKey = kTilingKeyMix;
    return true;
}

inline bool TrySelectMixPlan(const PlanParams& p, LaunchPlan& plan)
{
    if (p.dtype != 0U || !p.ptrsAligned32)
    {
        return false;
    }
    if (TryMixCopy(p, plan) || TryMixGatherW4C2(p, plan))
    {
        return true;
    }
    return TryMixGather1D(p, plan) || TryMixSparseW8(p, plan);
}

inline bool TryAivContig1Shot(const PlanParams& p, LaunchPlan& plan)
{
    const bool shapeOk = (p.stride == p.win) && (p.channels < 2);
    const bool rowsOk = (p.allRows >= 8192) && ((p.allRows & 127) == 0);
    if (!shapeOk || !rowsOk)
    {
        return false;
    }
    const int64_t u128 = p.allRows >> 7;
    const int64_t actAiv = (u128 < p.dieAiv) ? u128 : p.dieAiv;
    const int64_t qU = SafeDiv(u128, actAiv);
    const int64_t rU = SafeMod(u128, actAiv);
    if (actAiv < 1 || qU > 0xFFFFFFFFLL || rU > 0xFFFFFFFFLL)
    {
        return false;
    }
    plan.tiling.mode = kModeAivContig1Shot;
    plan.tiling.meta0 = static_cast<uint64_t>(qU) | (static_cast<uint64_t>(rU) << 32);
    plan.blockDim = static_cast<uint32_t>(actAiv);
    plan.tilingKey = kTilingKeyAiv;
    return true;
}

inline bool TryAivHov32k(const PlanParams& p, int64_t segBytes, LaunchPlan& plan)
{
    const bool sizeOk = (p.yBytes >= 1048576) && ((p.win & 63) == 0) && (p.win <= 4096);
    if (!sizeOk || segBytes != 32768 || p.winTotal < 2)
    {
        return false;
    }
    const int64_t nSeg = p.winTotal + 1;
    const int64_t actAiv = (nSeg < p.dieAiv) ? nSeg : p.dieAiv;
    const int64_t qSeg = SafeDiv(nSeg, actAiv);
    const int64_t rSeg = SafeMod(nSeg, actAiv);
    const int64_t liteN = (rSeg == 0) ? actAiv : (actAiv - rSeg);
    const int64_t idxQ = SafeDiv(p.winTotal, liteN);
    const int64_t idxR = SafeMod(p.winTotal, liteN);
    const bool coresOk = (actAiv >= 1) && (actAiv <= 256);
    const bool metaOk = (qSeg <= 0xFFFFFFFFLL) && (idxQ <= 0xFFFFFFFFLL) && (idxR <= 0xFFFFFFFFLL);
    if (!coresOk || !metaOk)
    {
        return false;
    }
    plan.tiling.mode = kModeAivHov32k;
    plan.tiling.meta0 = static_cast<uint64_t>(qSeg) | (static_cast<uint64_t>(liteN) << 32) |
                        (static_cast<uint64_t>(p.win) << 48);
    plan.tiling.meta1 = static_cast<uint64_t>(idxQ) | (static_cast<uint64_t>(idxR) << 32);
    plan.tiling.meta2 = (rSeg == 0) ? 0ULL : CeilDivU64(0x100000000ULL, static_cast<uint64_t>(actAiv));
    plan.blockDim = static_cast<uint32_t>(actAiv);
    plan.tilingKey = kTilingKeyAiv;
    return true;
}

inline bool TryAivMed64(const PlanParams& p, int64_t segWords, int64_t segBytes, LaunchPlan& plan)
{
    if (p.yBytes > 524288 || p.win != 64 || p.winTotal < 2 || p.winTotal > 2048)
    {
        return false;
    }
    const int64_t quarter = ((p.dieAiv >> 2) < 1) ? 1 : (p.dieAiv >> 2);
    const int64_t actAiv = (p.winTotal < quarter) ? p.winTotal : quarter;
    const int64_t perC = CeilDiv(p.winTotal, actAiv);
    const int64_t wBlks = (segWords << 1) >> 3;
    const bool fitsUb = ((perC + 1) * segBytes <= 98304) && (perC * 256 <= 65536);
    if (actAiv < 1 || wBlks > 65535 || !fitsUb)
    {
        return false;
    }
    plan.tiling.mode = kModeAivMed64;
    plan.tiling.meta0 = static_cast<uint64_t>(segWords);
    plan.blockDim = static_cast<uint32_t>(actAiv);
    plan.tilingKey = kTilingKeyAiv;
    return true;
}

inline bool TryAivHalfOverlap(const PlanParams& p, LaunchPlan& plan)
{
    if (p.win != 2 * p.stride || (p.win & 7) != 0 || ((p.stride * p.channels * 4) & 31) != 0)
    {
        return false;
    }
    const int64_t segWords = p.stride * p.channels;
    const int64_t segBytes = segWords * 4;
    return TryAivHov32k(p, segBytes, plan) || TryAivMed64(p, segWords, segBytes, plan);
}

inline bool TryAivOv4xDbuf8(const PlanParams& p, LaunchPlan& plan)
{
    const bool shapeOk = (p.channels < 2) && (p.win == 4 * p.stride) && (p.stride == 256);
    const bool rangeOk = (p.yBytes >= 262144) && (p.winTotal >= 2) && (p.winTotal <= 4194304);
    if (!shapeOk || !rangeOk)
    {
        return false;
    }
    const int64_t actAiv = (p.winTotal < p.dieAiv) ? p.winTotal : p.dieAiv;
    const int64_t qW = SafeDiv(p.winTotal, actAiv);
    const int64_t rW = SafeMod(p.winTotal, actAiv);
    const bool fits = (actAiv >= 1) && (actAiv <= 256) && (qW <= 0xFFFFFFFFLL) && (rW <= 0xFFFFFFFFLL);
    if (!fits)
    {
        return false;
    }
    plan.tiling.mode = kModeAivOv4xDbuf8;
    plan.tiling.meta0 = static_cast<uint64_t>(qW) | (static_cast<uint64_t>(rW) << 32);
    plan.blockDim = static_cast<uint32_t>(actAiv);
    plan.tilingKey = kTilingKeyAiv;
    return true;
}

inline bool TrySelectAivPlan(const PlanParams& p, LaunchPlan& plan)
{
    if (p.dtype != 0U || !p.ptrsAligned32 || p.dilation >= 2 || p.dieAiv < 2)
    {
        return false;
    }
    if (TryAivContig1Shot(p, plan) || TryAivHalfOverlap(p, plan))
    {
        return true;
    }
    return TryAivOv4xDbuf8(p, plan);
}

inline void SelectFallbackPlan(const PlanParams& p, LaunchPlan& plan)
{
    const int64_t need = (p.allRows + 63) / 64;
    int64_t grid = (need < p.dieAiv) ? need : p.dieAiv;
    if (grid < 1)
    {
        grid = 1;
    }
    plan.tiling.mode = kModeFallback;
    plan.blockDim = static_cast<uint32_t>(grid);
    plan.tilingKey = kTilingKeyAiv;
}

inline bool BuildLaunchPlan(int64_t seqLen, int64_t channels, int64_t win, int64_t stride, int64_t dilation,
                            uint32_t dtype, int64_t vectorCores, bool ptrsAligned32, LaunchPlan& plan)
{
    if (!ValidatePlanInputs(seqLen, channels, win, stride, dilation, dtype, vectorCores))
    {
        return false;
    }
    int64_t winTotal = 0;
    if (!ComputeWindowCount(seqLen, win, stride, dilation, winTotal) || winTotal > static_cast<int64_t>(UINT32_MAX))
    {
        return false;
    }
    PlanParams params{};
    params.seqLen = seqLen;
    params.channels = channels;
    params.win = win;
    params.stride = stride;
    params.dilation = dilation;
    params.winTotal = winTotal;
    params.dtype = dtype;
    params.ptrsAligned32 = ptrsAligned32;
    params.dieAiv = (vectorCores >= 4) ? (vectorCores >> 1) : ((vectorCores >= 2) ? vectorCores : 1);

    InitDefaultPlan(params, plan);
    if (winTotal == 0)
    {
        return true;
    }
    if (!ComputeByteMetrics(params))
    {
        return false;
    }
    if (TrySelectMixPlan(params, plan) || TrySelectAivPlan(params, plan))
    {
        return true;
    }
    SelectFallbackPlan(params, plan);
    return true;
}

}  // namespace swg_tiling

#endif  // SLIDING_WINDOW_GATHER_TILING_H_

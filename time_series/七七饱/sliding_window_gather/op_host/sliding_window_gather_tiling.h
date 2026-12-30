/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SLIDING_WINDOW_GATHER_TILING_H
#define SLIDING_WINDOW_GATHER_TILING_H

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sliding_window_gather
{

constexpr uint32_t kPathGeneric = 0U;
constexpr uint32_t kPathLinearTiny = 1U;
constexpr uint32_t kPathLinearAligned = 2U;
constexpr uint32_t kPathGatherC1Tiny = 3U;
constexpr uint32_t kPathGapVcopy = 4U;
constexpr uint32_t kPathOverlap2Med = 5U;
constexpr uint32_t kPathOverlap2WideRing = 6U;
constexpr uint32_t kPathOverlap4Big = 7U;

constexpr int64_t kMaxLength = 1LL << 24;
constexpr int64_t kMaxChannels = 256LL;
constexpr int64_t kMaxInputElems = 1LL << 28;
constexpr int64_t kMaxWin = 8192LL;
constexpr int64_t kMaxStride = 8192LL;
constexpr int64_t kMaxDilation = 64LL;
constexpr int64_t kMaxWindows = 1000000LL;
constexpr int64_t kMaxOutputElems = 50000000LL;

constexpr uint32_t kDefaultMaxCores = 24U;
constexpr uint32_t kGenericOutWords = 8192U;
constexpr uint32_t kRowsAlign = 8U;

struct SlidingWindowTilingPlan
{
    uint32_t length = 0U;
    uint32_t channels = 0U;
    uint32_t windows = 0U;
    uint32_t win = 0U;
    uint32_t stride = 0U;
    uint32_t dilation = 0U;
    uint32_t tileRows = 1U;
    uint32_t pathKey = kPathGeneric;
    uint32_t blockDim = 1U;
    uint32_t param0 = 0U;
    uint32_t param1 = 0U;
    uint32_t param2 = 0U;
    uint32_t param3 = 0U;
    uint32_t param4 = 0U;
    uint32_t param5 = 0U;
    uint32_t param6 = 0U;
};

inline bool CheckedMulU64(uint64_t a, uint64_t b, uint64_t* out)
{
    if (out == nullptr)
    {
        return false;
    }
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a)
    {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool ComputeWindowCount(int64_t length, int64_t channels, int64_t win, int64_t stride, int64_t dilation,
                               int64_t* outWindows)
{
    if (outWindows == nullptr)
    {
        return false;
    }
    if (length < 0 || length > kMaxLength || channels < 1 || channels > kMaxChannels || win < 1 || win > kMaxWin ||
        stride < 1 || stride > kMaxStride || dilation < 1 || dilation > kMaxDilation)
    {
        return false;
    }
    uint64_t inputElems = 0ULL;
    if (!CheckedMulU64(static_cast<uint64_t>(length), static_cast<uint64_t>(channels), &inputElems) ||
        inputElems > static_cast<uint64_t>(kMaxInputElems))
    {
        return false;
    }
    const int64_t span = (win - 1) * dilation + 1;
    const int64_t windows = (length >= span) ? ((length - span) / stride + 1) : 0;
    if (windows < 0 || windows > kMaxWindows)
    {
        return false;
    }
    uint64_t totalRows = 0ULL;
    uint64_t totalOutElems = 0ULL;
    if (!CheckedMulU64(static_cast<uint64_t>(windows), static_cast<uint64_t>(win), &totalRows) ||
        !CheckedMulU64(totalRows, static_cast<uint64_t>(channels), &totalOutElems) ||
        totalOutElems > static_cast<uint64_t>(kMaxOutputElems))
    {
        return false;
    }
    *outWindows = windows;
    return true;
}

inline bool TryPlanLinear(SlidingWindowTilingPlan& plan, bool linear, uint64_t rows, uint64_t outW, uint32_t maxCores)
{
    if (!linear || maxCores == 0U)
    {
        return false;
    }
    if (outW <= 512ULL && rows <= 128ULL)
    {
        plan.pathKey = kPathLinearTiny;
        plan.blockDim = 1U;
        plan.param0 = static_cast<uint32_t>(outW);
        plan.param1 = static_cast<uint32_t>(rows);
        return true;
    }
    if ((outW & 7ULL) != 0ULL || (rows & 7ULL) != 0ULL)
    {
        return false;
    }
    const uint64_t outBlks = outW >> 3U;
    const uint64_t rowBlks = rows >> 3U;
    const uint64_t want = (outBlks <= 32768ULL) ? std::min<uint64_t>((outBlks + 767ULL) / 768ULL, 16ULL)
                                                : std::min<uint64_t>((outBlks + 767ULL) / 768ULL, 24ULL);
    const uint32_t bd = static_cast<uint32_t>(
        std::min<uint64_t>(maxCores, std::min<uint64_t>(want, std::min<uint64_t>(outBlks, rowBlks))));
    if (bd == 0U || (outBlks / bd) >= (1ULL << 31U) || (rowBlks / bd) >= (1ULL << 31U))
    {
        return false;
    }
    plan.pathKey = kPathLinearAligned;
    plan.blockDim = bd;
    plan.param0 = static_cast<uint32_t>(outBlks / bd);
    plan.param1 = static_cast<uint32_t>(outBlks % bd);
    plan.param2 = static_cast<uint32_t>(rowBlks / bd);
    plan.param3 = static_cast<uint32_t>(rowBlks % bd);
    return true;
}

inline bool TryPlanGapVcopy(SlidingWindowTilingPlan& plan, bool linear, uint32_t maxCores)
{
    if (linear || maxCores == 0U || plan.dilation != 1U || plan.stride <= plan.win || plan.windows < 4U ||
        plan.windows > 2048U)
    {
        return false;
    }
    const uint64_t winW = static_cast<uint64_t>(plan.win) * plan.channels;
    const uint64_t sliceW = static_cast<uint64_t>(plan.stride) * plan.channels;
    if (winW != 8ULL || (sliceW & 7ULL) != 0ULL || (sliceW >> 3U) > 31ULL)
    {
        return false;
    }
    const uint32_t want = (plan.windows <= 128U) ? 1U : 2U;
    const uint32_t bd = std::min<uint32_t>(maxCores, std::min<uint32_t>(plan.windows, want));
    if (bd == 0U)
    {
        return false;
    }
    const uint64_t maxW = (static_cast<uint64_t>(plan.windows) + bd - 1ULL) / bd;
    const uint64_t spanBytes = ((maxW - 1ULL) * sliceW + 8ULL) * 4ULL;
    if (spanBytes > 65536ULL || maxW * 32ULL > 65536ULL || maxW * plan.win * 4ULL > 65536ULL)
    {
        return false;
    }
    plan.pathKey = kPathGapVcopy;
    plan.blockDim = bd;
    plan.param0 = plan.windows / bd;
    plan.param1 = plan.windows % bd;
    plan.param2 = static_cast<uint32_t>(sliceW);
    return true;
}

inline bool IsOverlap2Eligible(const SlidingWindowTilingPlan& plan, bool linear, uint64_t* sliceWOut)
{
    if (linear || plan.dilation != 1U || plan.win != 2U * plan.stride || (plan.stride & 7U) != 0U || plan.windows < 2U)
    {
        return false;
    }
    const uint64_t sliceW = static_cast<uint64_t>(plan.stride) * plan.channels;
    if ((sliceW & 7ULL) != 0ULL)
    {
        return false;
    }
    *sliceWOut = sliceW;
    return true;
}

inline bool TryPlanOverlap2Med(SlidingWindowTilingPlan& plan, uint64_t sliceW, uint64_t outW, uint32_t maxCores)
{
    const uint64_t sliceB = sliceW >> 3U;
    if (maxCores == 0U || outW > 262144ULL || 2ULL * sliceB > 65535ULL || plan.windows > 65000U)
    {
        return false;
    }
    const uint32_t bd = std::min<uint32_t>(5U, std::min<uint32_t>(maxCores, plan.windows));
    if (bd == 0U)
    {
        return false;
    }
    const uint64_t maxW = (static_cast<uint64_t>(plan.windows) + bd - 1ULL) / bd;
    if ((maxW + 1ULL) * sliceB * 32ULL > 155648ULL || (maxW + 1ULL) * plan.stride * 4ULL > 36864ULL)
    {
        return false;
    }
    plan.pathKey = kPathOverlap2Med;
    plan.blockDim = bd;
    plan.param0 = plan.windows / bd;
    plan.param1 = plan.windows % bd;
    plan.param2 = static_cast<uint32_t>(sliceW);
    return true;
}

inline bool TryPlanOverlap2WideRing(SlidingWindowTilingPlan& plan, uint64_t sliceW, uint32_t maxCores)
{
    if ((sliceW & 2047ULL) != 0ULL || sliceW < 2048ULL || sliceW > 16384ULL || plan.windows < 16U ||
        plan.windows > 65000U || maxCores < 4U)
    {
        return false;
    }
    const uint32_t cps = static_cast<uint32_t>(sliceW >> 11U);
    if (cps == 0U || (cps & (cps - 1U)) != 0U)
    {
        return false;
    }
    uint32_t cpsShift = 0U;
    while ((1U << cpsShift) < cps)
    {
        ++cpsShift;
    }
    const uint64_t totalSlices = static_cast<uint64_t>(plan.windows) + 1ULL;
    const uint64_t totalChunks = totalSlices * cps;
    const uint32_t bd = static_cast<uint32_t>(std::min<uint64_t>(maxCores, std::min<uint64_t>(totalChunks, 20ULL)));
    if (bd == 0U || (totalChunks / bd) >= 65535ULL || (totalSlices / bd) >= 65535ULL)
    {
        return false;
    }
    const uint64_t maxIdxSlices = (totalSlices + bd - 1ULL) / bd;
    if (maxIdxSlices * plan.stride * 4ULL > 131072ULL)
    {
        return false;
    }
    plan.pathKey = kPathOverlap2WideRing;
    plan.blockDim = bd;
    plan.param0 = static_cast<uint32_t>(totalChunks / bd);
    plan.param1 = static_cast<uint32_t>(totalChunks % bd);
    plan.param2 = static_cast<uint32_t>(totalSlices / bd);
    plan.param3 = static_cast<uint32_t>(totalSlices % bd);
    plan.param4 = cpsShift;
    plan.param5 = cps - 1U;
    return true;
}

inline bool TryPlanOverlap4(SlidingWindowTilingPlan& plan, bool linear, uint32_t maxCores)
{
    if (linear || maxCores == 0U || plan.dilation != 1U || plan.win != 4U * plan.stride || (plan.win & 63U) != 0U ||
        plan.win > 4096U || plan.windows < 32U)
    {
        return false;
    }
    const uint64_t sliceW = static_cast<uint64_t>(plan.stride) * plan.channels;
    if (sliceW == 0ULL || (sliceW & 7ULL) != 0ULL || sliceW > 21504ULL)
    {
        return false;
    }
    const uint64_t winB = (4ULL * sliceW) >> 3U;
    if (3ULL * winB > 65535ULL || plan.win == 0U)
    {
        return false;
    }
    const uint64_t maxTileW = (21504ULL / sliceW > 3ULL) ? (21504ULL / sliceW - 3ULL) : 0ULL;
    const uint64_t kBatch = std::min<uint64_t>(8ULL, 27648ULL / (3ULL * plan.win));
    const uint32_t bd = std::min<uint32_t>(maxCores, std::min<uint32_t>(plan.windows, 24U));
    if (maxTileW < 4ULL || kBatch < 1ULL || bd == 0U || (plan.windows / bd) >= (1U << 20U))
    {
        return false;
    }
    plan.pathKey = kPathOverlap4Big;
    plan.blockDim = bd;
    plan.param0 = plan.windows / bd;
    plan.param1 = plan.windows % bd;
    plan.param2 = static_cast<uint32_t>(sliceW);
    plan.param3 = static_cast<uint32_t>(maxTileW);
    plan.param4 = static_cast<uint32_t>(kBatch);
    return true;
}

inline bool TrySelectFastPath(SlidingWindowTilingPlan& plan, bool linear, uint64_t rows, uint64_t outW, uint64_t srcW,
                              uint32_t maxCores)
{
    if (TryPlanLinear(plan, linear, rows, outW, maxCores))
    {
        return true;
    }
    if (!linear && plan.channels == 1U && rows <= 64ULL && srcW <= 512ULL)
    {
        plan.pathKey = kPathGatherC1Tiny;
        plan.blockDim = 1U;
        plan.param0 = static_cast<uint32_t>((srcW + 7ULL) >> 3U);
        plan.param1 = static_cast<uint32_t>(rows);
        return true;
    }
    if (TryPlanGapVcopy(plan, linear, maxCores) || TryPlanOverlap4(plan, linear, maxCores))
    {
        return true;
    }
    uint64_t sliceW = 0ULL;
    if (IsOverlap2Eligible(plan, linear, &sliceW))
    {
        return TryPlanOverlap2Med(plan, sliceW, outW, maxCores) || TryPlanOverlap2WideRing(plan, sliceW, maxCores);
    }
    return false;
}

inline bool PlanSlidingWindowGather(int64_t length, int64_t channels, int64_t win, int64_t stride, int64_t dilation,
                                    uint32_t availableCores, bool aligned32, SlidingWindowTilingPlan* outPlan)
{
    int64_t windows = 0;
    if (outPlan == nullptr || !ComputeWindowCount(length, channels, win, stride, dilation, &windows))
    {
        return false;
    }
    SlidingWindowTilingPlan plan{};
    plan.length = static_cast<uint32_t>(length);
    plan.channels = static_cast<uint32_t>(channels);
    plan.windows = static_cast<uint32_t>(windows);
    plan.win = static_cast<uint32_t>(win);
    plan.stride = static_cast<uint32_t>(stride);
    plan.dilation = static_cast<uint32_t>(dilation);

    const uint32_t tileRows =
        (plan.channels > 0U) ? ((kGenericOutWords / plan.channels / kRowsAlign) * kRowsAlign) : 1U;
    plan.tileRows = (tileRows > 0U) ? tileRows : 1U;
    const uint32_t maxCores = std::min<uint32_t>(kDefaultMaxCores, std::max<uint32_t>(1U, availableCores));
    if (windows == 0)
    {
        plan.blockDim = 1U;
        *outPlan = plan;
        return true;
    }

    const uint64_t rows = static_cast<uint64_t>(windows) * static_cast<uint64_t>(win);
    const uint64_t outW = rows * static_cast<uint64_t>(channels);
    const uint64_t span = static_cast<uint64_t>(win - 1) * static_cast<uint64_t>(dilation) + 1ULL;
    const uint64_t srcW =
        (static_cast<uint64_t>(windows - 1) * static_cast<uint64_t>(stride) + span) * static_cast<uint64_t>(channels);
    const bool linear = (win == 1 && stride == 1) || (dilation == 1 && (win == stride || windows == 1));
    if (aligned32 && TrySelectFastPath(plan, linear, rows, outW, srcW, maxCores))
    {
        *outPlan = plan;
        return true;
    }

    const uint64_t tiles = (rows + plan.tileRows - 1ULL) / plan.tileRows;
    const uint32_t bd = static_cast<uint32_t>(std::min<uint64_t>(tiles, maxCores));
    plan.pathKey = kPathGeneric;
    plan.blockDim = (bd == 0U) ? 1U : bd;
    *outPlan = plan;
    return true;
}

}  // namespace sliding_window_gather

#endif  // SLIDING_WINDOW_GATHER_TILING_H

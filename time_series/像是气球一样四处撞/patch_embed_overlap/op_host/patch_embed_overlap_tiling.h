/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_PATCH_EMBED_OVERLAP_TILING_H
#define TIME_SERIES_PATCH_EMBED_OVERLAP_TILING_H

#include <cstdint>

namespace patch_embed_overlap
{

constexpr int64_t kMaxBatch = 4096;
constexpr int64_t kMaxChannels = 64;
constexpr int64_t kMaxLength = 4096;
constexpr int64_t kMinPatchLen = 2;
constexpr int64_t kMaxPatchLen = 512;
constexpr int64_t kMaxOutElements = int64_t{1} << 27;

constexpr int64_t kPadZero = 0;
constexpr int64_t kPadLast = 1;

constexpr uint32_t kDefaultMaxCores = 40U;
constexpr uint32_t kMaxFastRows = 65535U;
constexpr uint32_t kUbBudgetBytes = 196608U;

constexpr uint32_t kPathSmallFlat = 0U;
constexpr uint32_t kPathMidFlat = 1U;
constexpr uint32_t kPathFlatStream = 2U;
constexpr uint32_t kPathPadSmall = 3U;
constexpr uint32_t kPathTinyOverlap = 4U;
constexpr uint32_t kPathUnitStrideD8 = 5U;
constexpr uint32_t kPathSmallStride4D6 = 6U;
constexpr uint32_t kPathHalfOverlap16S8 = 7U;
constexpr uint32_t kPathWideOverlap32S16 = 8U;
constexpr uint32_t kPathVredD8S3 = 9U;
constexpr uint32_t kPathGeneral = 10U;

struct PatchEmbedOverlapTilingPlan
{
    uint32_t rows;
    uint32_t length;
    uint32_t patchLen;
    uint32_t stride;
    uint32_t patches;
    uint32_t padMode;
    uint32_t pathKey;
    uint32_t blockDim;
    uint32_t param0;
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
    uint32_t param4;
    uint32_t param5;
    uint32_t param6;
    uint32_t reserved;
};

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline uint32_t CeilDivU32(uint32_t n, uint32_t d)
{
    if (d == 0U)
    {
        return 0U;
    }
    return (n + d - 1U) / d;
}

inline bool ValidatePatchEmbedArgs(int64_t batch, int64_t channels, int64_t length, int64_t patchLen, int64_t stride,
                                   int64_t padMode, int64_t* outPatches)
{
    if (outPatches == nullptr)
    {
        return false;
    }
    if (batch <= 0 || batch > kMaxBatch || channels <= 0 || channels > kMaxChannels || length < 1 ||
        length > kMaxLength)
    {
        return false;
    }
    if (patchLen < kMinPatchLen || patchLen > kMaxPatchLen || stride < 1 || stride > patchLen)
    {
        return false;
    }
    if (padMode != kPadZero && padMode != kPadLast)
    {
        return false;
    }
    const int64_t patches = (stride > 0 && length >= patchLen) ? ((length - patchLen) / stride + 1) : 1;
    const int64_t rows = batch * channels;
    const int64_t totalMasks = rows * patches;
    if (patches <= 0 || totalMasks > kMaxOutElements)
    {
        return false;
    }
    if (totalMasks * patchLen > kMaxOutElements)
    {
        return false;
    }
    *outPatches = patches;
    return true;
}

inline bool TryPlanFlatContiguous(uint32_t outW, uint32_t totalM, uint32_t avail, PatchEmbedOverlapTilingPlan* plan)
{
    const uint32_t blks = outW >> 3;
    if (blks <= 128U && totalM <= 256U)
    {
        plan->pathKey = kPathSmallFlat;
        plan->blockDim = 1U;
        plan->param0 = blks;
        plan->param1 = 0U;
        plan->param2 = totalM;
        return true;
    }
    if (blks <= 4096U && totalM <= 256U && avail >= 2U)
    {
        const uint32_t blocks = MinU32(4U, MinU32(avail, blks >> 4));
        if (blocks >= 2U)
        {
            uint32_t bpc = CeilDivU32(blks, blocks);
            if ((blks & 15U) == 0U && (blks >> 4) >= blocks * 4U)
            {
                bpc = CeilDivU32(blks >> 4, blocks) << 4;
            }
            const uint32_t activeCores = CeilDivU32(blks, bpc);
            if (bpc <= 2048U && activeCores > 0U)
            {
                plan->pathKey = kPathMidFlat;
                plan->blockDim = activeCores;
                plan->param0 = blks;
                plan->param1 = bpc;
                plan->param2 = totalM;
                return true;
            }
        }
    }
    const uint32_t target = CeilDivU32(outW, 16384U);
    const uint32_t blocks = MinU32(target, avail);
    plan->pathKey = kPathFlatStream;
    plan->blockDim = (blocks > 0U) ? blocks : 1U;
    plan->param0 = outW;
    plan->param1 = totalM;
    return true;
}

inline bool TryPlanShortPad(uint32_t rows, uint32_t length, uint32_t patchLen, uint32_t padMode,
                            PatchEmbedOverlapTilingPlan* plan)
{
    if (length >= patchLen)
    {
        return false;
    }
    if (padMode == 0U && patchLen == 8U && rows <= 256U)
    {
        plan->pathKey = kPathSmallFlat;
        plan->blockDim = 1U;
        plan->param0 = rows;
        plan->param1 = length;
        plan->param2 = rows;
        return true;
    }
    if (rows == 1U && patchLen <= 64U)
    {
        if (padMode == 0U && patchLen <= 8U)
        {
            plan->pathKey = kPathPadSmall;
            plan->blockDim = 1U;
            plan->param0 = 0U;
            return true;
        }
        if (padMode == 1U)
        {
            plan->pathKey = kPathPadSmall;
            plan->blockDim = 1U;
            plan->param0 = (patchLen <= 8U) ? 1U : 2U;
            return true;
        }
    }
    return false;
}

inline bool TryPlanTinyOrUnitD8(uint32_t rows, uint32_t length, uint32_t patchLen, uint32_t stride, uint32_t patches,
                                uint32_t outW, uint32_t totalM, PatchEmbedOverlapTilingPlan* plan)
{
    if (outW <= 64U && rows * length <= 256U && totalM <= 256U)
    {
        plan->pathKey = kPathTinyOverlap;
        plan->blockDim = 1U;
        return true;
    }
    const bool unitD8 = (patchLen == 8U && stride == 1U && patches >= 8U && patches <= 64U);
    if (unitD8 && rows * length <= 512U && outW <= 2048U && totalM <= 256U)
    {
        plan->pathKey = kPathUnitStrideD8;
        plan->blockDim = 1U;
        return true;
    }
    return false;
}

inline bool TryPlanSmallStride4D6(uint32_t rows, uint32_t length, uint32_t patchLen, uint32_t stride, uint32_t patches,
                                  uint32_t outW, uint32_t totalM, uint32_t avail, PatchEmbedOverlapTilingPlan* plan)
{
    const bool matchShape = (patchLen == 6U && stride == 4U && patches >= 4U && patches <= 12U && (patches & 3U) == 0U);
    if (!matchShape || rows < 4U || rows > 24U || length > 64U || outW > 2048U || totalM > 256U)
    {
        return false;
    }
    plan->pathKey = kPathSmallStride4D6;
    plan->blockDim = (rows >= 8U && avail >= 2U) ? 2U : 1U;
    return true;
}

inline bool TryPlanHalfOverlap16S8(uint32_t rows, uint32_t length, uint32_t patchLen, uint32_t stride, uint32_t patches,
                                   uint32_t avail, PatchEmbedOverlapTilingPlan* plan)
{
    const bool matchBasic = (patchLen == 16U && stride == 8U && (length & 7U) == 0U && (rows & 7U) == 0U);
    if (!matchBasic || rows < 16U || rows > kMaxFastRows || patches > 128U || length != (patches - 1U) * 8U + 16U)
    {
        return false;
    }
    const uint32_t groups = rows >> 3;
    const uint32_t inS = (8U * length * 4U + 511U) & ~511U;
    const uint32_t outS = (8U * patches * 16U * 4U + 511U) & ~511U;
    if (5U * inS + 5U * outS + 16384U > kUbBudgetBytes)
    {
        return false;
    }
    const uint32_t blocks = MinU32(MinU32(avail, 24U), groups);
    if (blocks == 0U)
    {
        return false;
    }
    plan->pathKey = kPathHalfOverlap16S8;
    plan->blockDim = blocks;
    return true;
}

inline bool TryPlanWideOverlap32S16(uint32_t length, uint32_t patchLen, uint32_t stride, uint32_t patches,
                                    uint32_t totalM, uint32_t avail, PatchEmbedOverlapTilingPlan* plan)
{
    const bool matchShape = (patchLen == 32U && stride == 16U && patches >= 64U && length == (patches + 1U) * 16U);
    if (!matchShape || (totalM & 3U) != 0U || totalM < 256U || totalM > 16384U)
    {
        return false;
    }
    const uint32_t totalLines = totalM >> 2;
    const uint32_t target = CeilDivU32(totalM, 416U);
    const uint32_t blocks = MinU32(MinU32(avail, 20U), MinU32((target > 0U) ? target : 1U, totalLines));
    if (blocks == 0U || CeilDivU32(totalLines, blocks) * 4U > 464U)
    {
        return false;
    }
    const uint32_t baseL = totalLines / blocks;
    const uint32_t remL = totalLines % blocks;
    const uint32_t nLight = (remL < blocks) ? (blocks - remL) : blocks;
    const uint32_t mU = CeilDivU32(totalM, 512U);
    plan->pathKey = kPathWideOverlap32S16;
    plan->blockDim = blocks;
    plan->param0 = (patches > 0U) ? static_cast<uint32_t>((uint64_t{1} << 32) / patches) : 0U;
    plan->param1 = baseL;
    plan->param2 = remL;
    plan->param3 = (nLight > 0U) ? (mU / nLight) : 0U;
    plan->param4 = (nLight > 0U) ? (mU % nLight) : 0U;
    return true;
}

inline bool TryPlanVredD8S3(uint32_t rows, uint32_t length, uint32_t patchLen, uint32_t stride, uint32_t patches,
                            uint32_t totalM, uint32_t avail, PatchEmbedOverlapTilingPlan* plan)
{
    if (patchLen != 8U || stride != 3U || patches < 18U || patches > 30U || (patches % 3U) != 0U || length < 64U ||
        length >= 128U || rows < 32U || rows > kMaxFastRows)
    {
        return false;
    }
    const uint32_t blocks = MinU32(MinU32(avail, 10U), CeilDivU32(rows, 16U));
    uint32_t rpc = CeilDivU32(rows, (blocks > 0U) ? blocks : 1U);
    if (rpc > 16U && (rpc & 7U) != 0U)
    {
        rpc = (rpc + 7U) & ~7U;
    }
    const uint32_t activeCores = CeilDivU32(rows, rpc);
    if (activeCores == 0U || rpc > 32U || rpc * patches > 2048U)
    {
        return false;
    }
    const uint32_t lastR = rows - (activeCores - 1U) * rpc;
    const uint32_t slack = (activeCores > 1U && lastR + 3U <= rpc && totalM <= 16384U) ? 1U : 0U;
    plan->pathKey = kPathVredD8S3;
    plan->blockDim = activeCores;
    plan->param0 = rpc;
    plan->param1 = slack;
    plan->param2 = patches / 3U;
    return true;
}

inline bool TryPlanOverlapFastPaths(uint32_t outW, uint32_t totalM, uint32_t availableCores,
                                    PatchEmbedOverlapTilingPlan* plan)
{
    if (plan->length < plan->patchLen)
    {
        return false;
    }
    return TryPlanTinyOrUnitD8(plan->rows, plan->length, plan->patchLen, plan->stride, plan->patches, outW, totalM,
                               plan) ||
           TryPlanSmallStride4D6(plan->rows, plan->length, plan->patchLen, plan->stride, plan->patches, outW, totalM,
                                 availableCores, plan) ||
           TryPlanHalfOverlap16S8(plan->rows, plan->length, plan->patchLen, plan->stride, plan->patches, availableCores,
                                  plan) ||
           TryPlanWideOverlap32S16(plan->length, plan->patchLen, plan->stride, plan->patches, totalM, availableCores,
                                   plan) ||
           TryPlanVredD8S3(plan->rows, plan->length, plan->patchLen, plan->stride, plan->patches, totalM,
                           availableCores, plan);
}

inline bool PlanPatchEmbedOverlap(int64_t batch, int64_t channels, int64_t length, int64_t patchLen, int64_t stride,
                                  int64_t padMode, uint32_t availableCores, PatchEmbedOverlapTilingPlan* plan)
{
    int64_t patchesI64 = 0;
    if (plan == nullptr || availableCores == 0U ||
        !ValidatePatchEmbedArgs(batch, channels, length, patchLen, stride, padMode, &patchesI64))
    {
        return false;
    }
    *plan = PatchEmbedOverlapTilingPlan{};
    plan->rows = static_cast<uint32_t>(batch * channels);
    plan->length = static_cast<uint32_t>(length);
    plan->patchLen = static_cast<uint32_t>(patchLen);
    plan->stride = static_cast<uint32_t>(stride);
    plan->patches = static_cast<uint32_t>(patchesI64);
    plan->padMode = static_cast<uint32_t>(padMode);

    const uint32_t totalM = plan->rows * plan->patches;
    const uint32_t outW = totalM * plan->patchLen;
    const bool contiguous = (plan->length >= plan->patchLen) && (plan->patches * plan->patchLen == plan->length) &&
                            (plan->patches == 1U || plan->stride == plan->patchLen);
    if (contiguous && (outW & 7U) == 0U)
    {
        return TryPlanFlatContiguous(outW, totalM, availableCores, plan);
    }
    if (TryPlanShortPad(plan->rows, plan->length, plan->patchLen, plan->padMode, plan) ||
        TryPlanOverlapFastPaths(outW, totalM, availableCores, plan))
    {
        return true;
    }
    plan->pathKey = kPathGeneral;
    const uint32_t active = MinU32(availableCores, plan->rows);
    plan->blockDim = (active > 0U) ? active : 1U;
    return true;
}

}  // namespace patch_embed_overlap

#endif  // TIME_SERIES_PATCH_EMBED_OVERLAP_TILING_H

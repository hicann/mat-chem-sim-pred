/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_EXTRACT_TILING_H
#define BODY_SLICE_EXTRACT_TILING_H

#include <algorithm>
#include <cstdint>
#include <limits>

namespace body_slice_extract
{

constexpr uint32_t kPathGeneral = 0U;
constexpr uint32_t kPathFullVolume = 1U;
constexpr uint32_t kPathFullTail = 2U;
constexpr uint32_t kPathFullTailRing = 3U;
constexpr uint32_t kPathWideAlignedCrop = 4U;
constexpr uint32_t kPathBatchStripVreduce = 5U;
constexpr uint32_t kPathSmallAlignedPad = 6U;

constexpr uint32_t kDefaultMaxCores = 24U;
constexpr uint32_t kUbBudgetBytes = 180224U;
constexpr uint32_t kMaxFullTailBlocksPerCore = 5632U;
constexpr uint32_t kMinFullTailBlocksPerCore = 512U;
constexpr uint32_t kMaxFastDim = 65535U;
constexpr uint32_t kMaxVcopyRowBytes = 256U;
constexpr uint32_t kMaxVcopyPitchBytes = 8160U;
constexpr uint32_t kMaxVcopyRepeats = 255U;
constexpr uint32_t kMaxStripBytes = 65536U;
constexpr uint32_t kMaxSmallPadBytes = 256U;
constexpr uint32_t kMaxBurstGap = 65535U;

struct BodySliceTilingPlan
{
    uint32_t batches = 0U;
    uint32_t d1 = 0U;
    uint32_t d2 = 0U;
    uint32_t d3 = 0U;
    uint32_t s1 = 0U;
    uint32_t s2 = 0U;
    uint32_t s3 = 0U;
    uint32_t cropFlag = 0U;
    uint32_t fillBits32 = 0U;
    uint32_t dtypeFlag = 0U;
    uint32_t pathKey = kPathGeneral;
    uint32_t blockDim = 1U;
    uint32_t param0 = 0U;
    uint32_t param1 = 0U;
    uint32_t param2 = 0U;
    uint32_t param3 = 0U;
};

struct SliceByteTotals
{
    uint64_t totalInBytes = 0ULL;
    uint64_t outVolPerBatch = 0ULL;
    uint64_t outBytesPerBatch = 0ULL;
    uint64_t totalOutBytes = 0ULL;
    uint64_t totalRows = 0ULL;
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

inline uint32_t FloatToRaw32(float value)
{
    union FloatBits
    {
        float f;
        uint32_t u;
    };
    FloatBits conv{};
    conv.f = value;
    return conv.u;
}

inline uint16_t ConvertSubnormalHalf(uint32_t sign, uint32_t mant, int32_t newExp)
{
    if (newExp < -10)
    {
        return static_cast<uint16_t>(sign);
    }
    const uint32_t fullMant = mant | 0x800000U;
    const uint32_t shift = static_cast<uint32_t>(14 - newExp);
    const uint32_t halfBit = 1U << (shift - 1U);
    const uint32_t remMask = (1U << shift) - 1U;
    const uint32_t rem = fullMant & remMask;
    uint32_t res = fullMant >> shift;
    if (rem > halfBit || (rem == halfBit && (res & 1U) != 0U))
    {
        res += 1U;
    }
    return static_cast<uint16_t>(sign | res);
}

inline uint16_t FloatToRaw16(float value)
{
    const uint32_t bits = FloatToRaw32(value);
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const uint32_t exp = (bits >> 23U) & 0xFFU;
    const uint32_t mant = bits & 0x7FFFFFU;
    if (exp == 0xFFU)
    {
        if (mant == 0U)
        {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
        const uint32_t nanPayload = (mant >> 13U) | 0x0200U;
        return static_cast<uint16_t>(sign | 0x7C00U | (nanPayload != 0U ? nanPayload : 1U));
    }
    const int32_t newExp = static_cast<int32_t>(exp) - 127 + 15;
    if (newExp >= 31)
    {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (newExp <= 0)
    {
        return ConvertSubnormalHalf(sign, mant, newExp);
    }
    const uint32_t rem = mant & 0x1FFFU;
    uint32_t res = (static_cast<uint32_t>(newExp) << 10U) | (mant >> 13U);
    if (rem > 0x1000U || (rem == 0x1000U && (res & 1U) != 0U))
    {
        res += 1U;
    }
    return static_cast<uint16_t>(sign | res);
}

inline uint32_t PackPadFillBits(float padValue, bool isHalf)
{
    if (isHalf)
    {
        const uint32_t halfBits = static_cast<uint32_t>(FloatToRaw16(padValue));
        return halfBits | (halfBits << 16U);
    }
    return FloatToRaw32(padValue);
}

inline bool TryPlanSmallAlignedPad(BodySliceTilingPlan& plan, uint64_t outBytesPerBatch, bool aligned32)
{
    if (plan.cropFlag != 0U || plan.dtypeFlag != 0U || plan.batches != 1U || !aligned32)
    {
        return false;
    }
    if (outBytesPerBatch == 0ULL || outBytesPerBatch > kMaxSmallPadBytes || (outBytesPerBatch & 31ULL) != 0ULL)
    {
        return false;
    }
    plan.pathKey = kPathSmallAlignedPad;
    plan.blockDim = 1U;
    plan.param0 = static_cast<uint32_t>(outBytesPerBatch >> 5U);
    return true;
}

inline bool TryPlanBatchStripVreduce(BodySliceTilingPlan& plan, uint64_t outVolPerBatch, uint32_t maxCores,
                                     bool aligned32)
{
    if (plan.cropFlag == 0U || plan.dtypeFlag != 0U || !aligned32 || plan.batches > maxCores)
    {
        return false;
    }
    const bool validD3 = (plan.d3 == 16U || plan.d3 == 32U || plan.d3 == 64U);
    if (!validD3 || plan.s3 >= plan.d3 || plan.s1 > plan.d1 || plan.s2 > plan.d2 || (outVolPerBatch & 7ULL) != 0ULL)
    {
        return false;
    }
    const uint64_t stripBytes =
        static_cast<uint64_t>(plan.s1) * static_cast<uint64_t>(plan.s2) * static_cast<uint64_t>(plan.d3) * 4ULL;
    const uint64_t d3Blks = static_cast<uint64_t>(plan.d3) >> 3U;
    const uint64_t gapBlks = static_cast<uint64_t>(plan.d2 - plan.s2) * d3Blks;
    const uint64_t outBlks = outVolPerBatch >> 3U;
    if (stripBytes == 0ULL || stripBytes > kMaxStripBytes || gapBlks > kMaxBurstGap || outBlks > 2048ULL)
    {
        return false;
    }
    plan.pathKey = kPathBatchStripVreduce;
    plan.blockDim = plan.batches;
    plan.param0 = static_cast<uint32_t>(outBlks);
    plan.param1 = static_cast<uint32_t>(gapBlks);
    return true;
}

inline bool FitsFullTailCommon(const BodySliceTilingPlan& plan, uint64_t outBytesPerBatch, uint64_t totalOutBytes,
                               uint32_t elemBytes, uint32_t maxCores, bool aligned32)
{
    if (plan.cropFlag == 0U || !aligned32 || maxCores == 0U || plan.batches == 0U)
    {
        return false;
    }
    if (plan.s2 != plan.d2 || plan.s3 != plan.d3 || plan.s1 > plan.d1)
    {
        return false;
    }
    if (plan.d1 > kMaxFastDim || plan.d2 > kMaxFastDim || plan.d3 > kMaxFastDim || plan.d2 < 2U || plan.d3 < 2U)
    {
        return false;
    }
    const uint64_t planeBytes = static_cast<uint64_t>(plan.d2) * static_cast<uint64_t>(plan.d3) * elemBytes;
    return (outBytesPerBatch & 31ULL) == 0ULL && (planeBytes & 31ULL) == 0ULL && totalOutBytes >= 65536ULL &&
           plan.batches <= maxCores;
}

inline bool TryPlanFullVolume(BodySliceTilingPlan& plan, uint64_t batchBlks, uint32_t maxCores)
{
    if (maxCores == 0U || plan.s1 != plan.d1 || plan.batches != 1U || plan.d1 < 2U)
    {
        return false;
    }
    const uint64_t pitch = ((batchBlks + maxCores - 1ULL) / maxCores + 15ULL) & ~15ULL;
    if (pitch < kMinFullTailBlocksPerCore || pitch > kMaxFullTailBlocksPerCore)
    {
        return false;
    }
    const uint32_t workers = static_cast<uint32_t>((batchBlks + pitch - 1ULL) / pitch);
    const uint64_t last = batchBlks - static_cast<uint64_t>(workers - 1U) * pitch;
    if (last < kMinFullTailBlocksPerCore || last > kMaxFullTailBlocksPerCore || (last & 1ULL) != 0ULL)
    {
        return false;
    }
    plan.pathKey = kPathFullVolume;
    plan.blockDim = workers;
    plan.param0 = static_cast<uint32_t>(pitch);
    plan.param1 = static_cast<uint32_t>(last);
    return true;
}

inline bool TryPlanFullTail(BodySliceTilingPlan& plan, uint64_t outBytesPerBatch, uint64_t totalOutBytes,
                            uint32_t elemBytes, uint32_t maxCores, bool aligned32)
{
    if (!FitsFullTailCommon(plan, outBytesPerBatch, totalOutBytes, elemBytes, maxCores, aligned32))
    {
        return false;
    }
    const uint64_t batchBlks = outBytesPerBatch >> 5U;
    if (TryPlanFullVolume(plan, batchBlks, maxCores))
    {
        return true;
    }
    const uint32_t partsPerBatch = std::max<uint32_t>(1U, maxCores / plan.batches);
    const bool align512 = ((batchBlks & 15ULL) == 0ULL) && ((batchBlks >> 4U) >= partsPerBatch);
    const uint32_t unitShift = align512 ? 4U : 0U;
    const uint64_t batchUnits = batchBlks >> unitShift;
    const uint64_t per = batchUnits / partsPerBatch;
    const uint64_t extra = batchUnits % partsPerBatch;
    const uint64_t minBlks = per << unitShift;
    const uint64_t maxBlks = (per + (extra > 0ULL ? 1ULL : 0ULL)) << unitShift;
    const uint64_t planeBlks = (static_cast<uint64_t>(plan.d2) * static_cast<uint64_t>(plan.d3) * elemBytes) >> 5U;
    if (planeBlks > kMaxBurstGap || partsPerBatch > 31U || extra > 31ULL || minBlks < kMinFullTailBlocksPerCore ||
        per > kMaxBurstGap)
    {
        return false;
    }
    plan.pathKey = (maxBlks <= kMaxFullTailBlocksPerCore) ? kPathFullTail : kPathFullTailRing;
    plan.blockDim = plan.batches * partsPerBatch;
    plan.param0 = partsPerBatch;
    plan.param1 = static_cast<uint32_t>(per);
    plan.param2 = static_cast<uint32_t>(extra) | (unitShift << 16U);
    plan.param3 = static_cast<uint32_t>(planeBlks);
    return true;
}

inline bool FitsWideAlignedShape(const BodySliceTilingPlan& plan, uint64_t totalOutBytes, uint32_t elemBytes,
                                 uint32_t maxCores, bool aligned32)
{
    if (plan.cropFlag == 0U || !aligned32 || elemBytes == 0U || plan.batches == 0U || plan.batches > maxCores)
    {
        return false;
    }
    if (totalOutBytes < 32768ULL || plan.d1 > kMaxFastDim || plan.d2 > kMaxFastDim || plan.d3 > kMaxFastDim)
    {
        return false;
    }
    const uint32_t grp = 32U / elemBytes;
    if (grp == 0U || plan.s1 > plan.d1 || plan.s2 > plan.d2 || plan.s3 >= plan.d3)
    {
        return false;
    }
    return (plan.d3 % grp) == 0U && (plan.s3 % grp) == 0U && plan.s3 * elemBytes <= kMaxVcopyRowBytes &&
           plan.d3 * elemBytes <= kMaxVcopyPitchBytes;
}

inline bool TryPlanWideAlignedCrop(BodySliceTilingPlan& plan, uint64_t totalOutBytes, uint32_t elemBytes,
                                   uint32_t maxCores, bool aligned32)
{
    if (!FitsWideAlignedShape(plan, totalOutBytes, elemBytes, maxCores, aligned32))
    {
        return false;
    }
    const uint32_t parts = std::min<uint32_t>(plan.s1, maxCores / plan.batches);
    if (parts == 0U || parts > 31U)
    {
        return false;
    }
    const uint32_t pPer = plan.s1 / parts;
    const uint32_t pExtra = plan.s1 % parts;
    const uint32_t maxP = pPer + (pExtra > 0U ? 1U : 0U);
    const uint64_t gapBlks =
        (static_cast<uint64_t>(plan.d2 - plan.s2) * static_cast<uint64_t>(plan.d3) * elemBytes) >> 5U;
    const uint64_t ubNeed = static_cast<uint64_t>(maxP) * static_cast<uint64_t>(plan.s2) *
                                (static_cast<uint64_t>(plan.d3) + static_cast<uint64_t>(plan.s3)) * elemBytes +
                            512ULL;
    if (pPer == 0U || static_cast<uint64_t>(maxP) * plan.s2 > kMaxVcopyRepeats || gapBlks > kMaxBurstGap ||
        ubNeed > kUbBudgetBytes)
    {
        return false;
    }
    plan.pathKey = kPathWideAlignedCrop;
    plan.blockDim = plan.batches * parts;
    plan.param0 = parts;
    plan.param1 = pPer;
    plan.param2 = pExtra;
    plan.param3 = static_cast<uint32_t>(gapBlks);
    return true;
}

inline bool ValidateDimsAndMode(int64_t batch, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
                                int32_t mode)
{
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const bool validIn = (batch > 0 && batch <= kMaxDim && d1 > 0 && d1 <= kMaxDim && d2 > 0 && d2 <= kMaxDim &&
                          d3 > 0 && d3 <= kMaxDim);
    const bool validOut = (s1 >= 0 && s1 <= kMaxDim && s2 >= 0 && s2 <= kMaxDim && s3 >= 0 && s3 <= kMaxDim);
    return (mode == 0 || mode == 1) && validIn && validOut;
}

inline bool ComputeByteTotals(int64_t batch, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
                              uint32_t elemBytes, SliceByteTotals* totals)
{
    uint64_t inPlane = 0ULL;
    uint64_t inVol = 0ULL;
    uint64_t inBytes = 0ULL;
    uint64_t outRows = 0ULL;
    // CWE-190 fix: checked 64-bit multiplication before device byte-offset arithmetic.
    if (!CheckedMulU64(static_cast<uint64_t>(d2), static_cast<uint64_t>(d3), &inPlane) ||
        !CheckedMulU64(static_cast<uint64_t>(d1), inPlane, &inVol) || !CheckedMulU64(inVol, elemBytes, &inBytes) ||
        !CheckedMulU64(static_cast<uint64_t>(batch), inBytes, &totals->totalInBytes))
    {
        return false;
    }
    return CheckedMulU64(static_cast<uint64_t>(s1), static_cast<uint64_t>(s2), &outRows) &&
           CheckedMulU64(outRows, static_cast<uint64_t>(s3), &totals->outVolPerBatch) &&
           CheckedMulU64(totals->outVolPerBatch, elemBytes, &totals->outBytesPerBatch) &&
           CheckedMulU64(static_cast<uint64_t>(batch), totals->outBytesPerBatch, &totals->totalOutBytes) &&
           CheckedMulU64(static_cast<uint64_t>(batch), outRows, &totals->totalRows);
}

inline BodySliceTilingPlan InitBasePlan(int64_t batch, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2,
                                        int64_t s3, int32_t mode, float padValue, bool isHalf)
{
    BodySliceTilingPlan plan{};
    plan.batches = static_cast<uint32_t>(batch);
    plan.d1 = static_cast<uint32_t>(d1);
    plan.d2 = static_cast<uint32_t>(d2);
    plan.d3 = static_cast<uint32_t>(d3);
    plan.s1 = static_cast<uint32_t>(s1);
    plan.s2 = static_cast<uint32_t>(s2);
    plan.s3 = static_cast<uint32_t>(s3);
    plan.cropFlag = (mode == 1) ? 1U : 0U;
    plan.fillBits32 = PackPadFillBits(padValue, isHalf);
    plan.dtypeFlag = isHalf ? 1U : 0U;
    return plan;
}

inline bool TrySelectFastPath(BodySliceTilingPlan& plan, const SliceByteTotals& totals, uint32_t elemBytes,
                              uint32_t maxCores, bool aligned32)
{
    if (totals.totalInBytes > 0xFFFFFFFFULL || totals.totalOutBytes > 0xFFFFFFFFULL)
    {
        return false;
    }
    return TryPlanSmallAlignedPad(plan, totals.outBytesPerBatch, aligned32) ||
           TryPlanBatchStripVreduce(plan, totals.outVolPerBatch, maxCores, aligned32) ||
           TryPlanFullTail(plan, totals.outBytesPerBatch, totals.totalOutBytes, elemBytes, maxCores, aligned32) ||
           TryPlanWideAlignedCrop(plan, totals.totalOutBytes, elemBytes, maxCores, aligned32);
}

inline bool PlanBodySliceExtract(int64_t batch, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
                                 int32_t mode, float padValue, bool isHalf, uint32_t availableCores, bool aligned32,
                                 BodySliceTilingPlan* outPlan)
{
    if (outPlan == nullptr || !ValidateDimsAndMode(batch, d1, d2, d3, s1, s2, s3, mode))
    {
        return false;
    }
    const uint32_t elemBytes = isHalf ? 2U : 4U;
    SliceByteTotals totals{};
    if (!ComputeByteTotals(batch, d1, d2, d3, s1, s2, s3, elemBytes, &totals))
    {
        return false;
    }
    BodySliceTilingPlan plan = InitBasePlan(batch, d1, d2, d3, s1, s2, s3, mode, padValue, isHalf);
    const uint32_t maxCores = std::min<uint32_t>(kDefaultMaxCores, std::max<uint32_t>(1U, availableCores));
    if (totals.totalOutBytes == 0ULL)
    {
        plan.blockDim = 1U;
        *outPlan = plan;
        return true;
    }
    if (TrySelectFastPath(plan, totals, elemBytes, maxCores, aligned32))
    {
        *outPlan = plan;
        return true;
    }
    const uint32_t generalCores = static_cast<uint32_t>(std::min<uint64_t>(totals.totalRows, maxCores));
    plan.pathKey = kPathGeneral;
    plan.blockDim = (generalCores == 0U || !aligned32) ? 1U : generalCores;
    *outPlan = plan;
    return true;
}

}  // namespace body_slice_extract

#endif  // BODY_SLICE_EXTRACT_TILING_H

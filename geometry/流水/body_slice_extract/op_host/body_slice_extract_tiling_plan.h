/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_EXTRACT_TILING_PLAN_H_
#define BODY_SLICE_EXTRACT_TILING_PLAN_H_

namespace body_slice_host_plan
{
inline bool Product4Overflows(int64_t a, int64_t b, int64_t c, int64_t d)
{
    int64_t p1 = 0;
    int64_t p2 = 0;
    int64_t p3 = 0;
    if (__builtin_mul_overflow(a, b, &p1)) {
        return true;
    }
    if (__builtin_mul_overflow(p1, c, &p2)) {
        return true;
    }
    return __builtin_mul_overflow(p2, d, &p3);
}

inline bool ValidatePlanArgs(int64_t b, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2,
                             int64_t s3, int64_t padMode, int64_t availCores)
{
    const bool posIn = (b > 0) && (d1 > 0) && (d2 > 0) && (d3 > 0);
    const bool posOut = (s1 > 0) && (s2 > 0) && (s3 > 0);
    const bool modeOk = (padMode == 0) || (padMode == 1);
    if (!posIn || !posOut || !modeOk || availCores <= 0) {
        return false;
    }
    return !Product4Overflows(b, d1, d2, d3) && !Product4Overflows(b, s1, s2, s3);
}

inline uint32_t EncodePadBits(bool isF16, float padValue)
{
    if (!isF16) {
        return FloatToU32Bits(padValue);
    }
    const uint16_t h = EncodeF32ToF16(padValue);
    return static_cast<uint32_t>(h) | (static_cast<uint32_t>(h) << 16);
}

inline uint64_t Pack10BitDS(const PlanCtx& c)
{
    return static_cast<uint64_t>(c.d1) | (static_cast<uint64_t>(c.d2) << 10) |
           (static_cast<uint64_t>(c.d3) << 20) | (static_cast<uint64_t>(c.s1) << 30) |
           (static_cast<uint64_t>(c.s2) << 40) | (static_cast<uint64_t>(c.s3) << 50);
}

inline bool Fits10BitDims(const PlanCtx& c)
{
    const bool inOk = (c.d1 < 1024) && (c.d2 < 1024) && (c.d3 < 1024);
    const bool outOk = (c.s1 < 1024) && (c.s2 < 1024) && (c.s3 < 1024);
    return inOk && outOk;
}

inline bool TryPlanTinyAxis1Mix(const PlanCtx& c, bool fit10, BodySliceExtractTiling& t,
                                uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool geomOk = (c.b == 1) && fit10 && (c.inBytes <= 8192);
    const bool axisOk = ((c.inElems & 7LL) == 0LL) && (c.s2 * c.s3 == 1) && (c.s1 <= 64);
    if (!geomOk || !axisOk) {
        return false;
    }
    t.a0 = static_cast<uint64_t>(c.d1) | (static_cast<uint64_t>(c.d2) << 10) |
           (static_cast<uint64_t>(c.d3) << 20) | (static_cast<uint64_t>(c.s1) << 30);
    t.a1 = static_cast<uint64_t>(c.padMode) | (static_cast<uint64_t>(c.padU32) << 32);
    t.kind = (c.s1 == 1) ? kTinyS1Mix : kTiny1DMix;
    blockDim = 1U;
    tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryPlanPadOobMix(const PlanCtx& c, bool fit10, BodySliceExtractTiling& t,
                             uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool sizeOk = (c.b == 1) && fit10 && (c.outElems <= 512);
    if (!sizeOk || ((c.outElems & 7LL) != 0LL) || !c.ptrsAligned32) {
        return false;
    }
    t.a0 = Pack10BitDS(c);
    t.a1 = 1ULL | (static_cast<uint64_t>(c.padU32) << 32);
    t.kind = kPadOobMix;
    blockDim = 1U;
    tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryPlanTinyVol3DMix(const PlanCtx& c, bool fit10, BodySliceExtractTiling& t,
                                uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool volOk = (c.b == 1) && fit10 && (c.inBytes <= 8192) && ((c.inElems & 7LL) == 0LL);
    if (!volOk) {
        return false;
    }
    t.a0 = Pack10BitDS(c);
    uint64_t pb = 0ULL;
    if (c.s3 <= 32 && (c.s2 - 1) * c.d3 + c.s3 <= 64) {
        const uint64_t rb = (c.s3 == 32) ? 0xFFFFFFFFULL : ((1ULL << static_cast<uint32_t>(c.s3)) - 1ULL);
        for (int64_t j = 0; j < c.s2; ++j) {
            pb |= (rb << static_cast<uint32_t>(j * c.d3));
        }
    }
    t.a1 = pb;
    t.kind = kTinyVol3DMix;
    blockDim = 1U;
    tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryPlanStr2Mix(const PlanCtx& c, BodySliceExtractTiling& t,
                           uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool str2Al = (((c.s3 & 3LL) | (c.outBytes & 31LL)) == 0LL);
    if (c.b != 1 || c.s3 > 32 || !str2Al || c.s1 * c.s2 * c.s3 * 2 > 4096) {
        return false;
    }
    t.a0 = static_cast<uint64_t>(c.d1) | (static_cast<uint64_t>(c.d2) << 20) |
           (static_cast<uint64_t>(c.d3) << 40);
    t.a1 = static_cast<uint64_t>(c.s1) | (static_cast<uint64_t>(c.s2) << 16) |
           (static_cast<uint64_t>(c.s3) << 32);
    t.kind = kCropStr2Mix;
    blockDim = 1U;
    tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryPlanB2D64Mix(const PlanCtx& c, bool fit10, BodySliceExtractTiling& t,
                            uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool b2Geom = (c.b == 2) && fit10 && (c.d3 == 64) && (c.s1 <= 12);
    const bool b2Sz = (c.d2 >= c.s2) && (c.s3 <= 8) && (c.outBytes <= 8192) && (c.s1 * c.s2 <= 128);
    const bool b2Al = (((c.s1 * c.s2 * c.s3) & 7LL) == 0LL) && c.ptrsAligned32 && (c.cores >= 2);
    if (!b2Geom || !b2Sz || !b2Al) {
        return false;
    }
    t.a0 = static_cast<uint64_t>(c.d1) | (static_cast<uint64_t>(c.d2) << 10);
    t.a1 = static_cast<uint64_t>(c.s1) | (static_cast<uint64_t>(c.s2) << 10) |
           (static_cast<uint64_t>(c.s3) << 20);
    t.kind = kCropB2D64Mix;
    blockDim = 1U;
    tilingKey = kTilingKeyMix;
    return true;
}

inline bool TryPlanMixKernels(const PlanCtx& c, BodySliceExtractTiling& t,
                              uint32_t& blockDim, uint64_t& tilingKey)
{
    const bool smallIn = (c.b < 65536) && (c.d1 < (1LL << 20)) && (c.d2 < (1LL << 20)) && (c.d3 < (1LL << 20));
    const bool smallOut = (c.s1 < 65536) && (c.s2 < 65536) && (c.s3 < 65536);
    if (c.isF16 || c.outBytes > 8192 || !smallIn || !smallOut) {
        return false;
    }
    const bool fit10 = Fits10BitDims(c);
    if (TryPlanTinyAxis1Mix(c, fit10, t, blockDim, tilingKey)) {
        return true;
    }
    if (c.padMode != 0) {
        return TryPlanPadOobMix(c, fit10, t, blockDim, tilingKey);
    }
    return TryPlanTinyVol3DMix(c, fit10, t, blockDim, tilingKey) ||
           TryPlanStr2Mix(c, t, blockDim, tilingKey) ||
           TryPlanB2D64Mix(c, fit10, t, blockDim, tilingKey);
}

inline bool TryPlanFull1DPf(const PlanCtx& c, BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const bool same3d = (c.s1 == c.d1) && (c.s2 == c.d2) && (c.s3 == c.d3);
    const bool alOk = ((c.outBytes & 31LL) == 0LL) && ((c.outBytes >> 5) < (1LL << 31));
    if (c.padMode != 0 || c.b != 1 || !same3d || !alOk) {
        return false;
    }
    const uint32_t totBlk = static_cast<uint32_t>(c.outBytes >> 5);
    const uint32_t n16 = (totBlk + 15U) >> 4;
    const uint32_t bn = static_cast<uint32_t>(
        SelectC15Bn(c.outBytes, static_cast<int64_t>(n16), c.singleDie, c.cores));
    const uint32_t q16 = SafeDivU32(n16, bn);
    const uint32_t r16 = SafeModU32(n16, bn);
    const uint32_t maxBlk = (q16 + ((r16 > 0U) ? 1U : 0U)) << 4;
    if (q16 < 2U || maxBlk > 5888U || ((totBlk & 15U) != 0U)) {
        return false;
    }
    t.kind = kFull1DPf;
    t.a0 = static_cast<uint64_t>(q16) | (static_cast<uint64_t>(r16) << 32);
    t.a1 = static_cast<uint64_t>(c.d1) | (static_cast<uint64_t>(c.d2) << 32);
    t.a2 = static_cast<uint64_t>(c.d3) | (static_cast<uint64_t>(c.isF16 ? 1 : 0) << 31) |
           (static_cast<uint64_t>(totBlk) << 32);
    blockDim = bn;
    return true;
}

inline bool TryPlanPlane1D(const PlanCtx& c, BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const int64_t plBytes = c.d2 * c.d3 * c.eb;
    const bool fullPlane = (c.s2 == c.d2) && (c.s3 == c.d3);
    const bool plOk = ((plBytes & 31LL) == 0LL) && ((plBytes >> 5) < (1LL << 31));
    if (c.padMode != 0 || !c.dimsOk || !fullPlane || !plOk) {
        return false;
    }
    const uint32_t d23Blk = static_cast<uint32_t>(plBytes >> 5);
    const uint32_t batBlk = static_cast<uint32_t>(c.s1) * d23Blk;
    const uint32_t totBlk = static_cast<uint32_t>(c.b) * batBlk;
    const uint32_t totN16 = (totBlk + 15U) >> 4;
    const uint32_t bn = static_cast<uint32_t>(
        SelectC14Bn(c.b, c.outBytes, static_cast<int64_t>(totN16), c.singleDie, c.cores));
    const uint32_t bU32 = static_cast<uint32_t>(c.b);
    uint32_t cpb = 0U;
    uint32_t q16 = 0U;
    uint32_t r16 = 0U;
    if (SafeModU32(bn, bU32) == 0U) {
        cpb = SafeDivU32(bn, bU32);
        const uint32_t bN16 = (batBlk + 15U) >> 4;
        q16 = SafeDivU32(bN16, cpb);
        r16 = SafeModU32(bN16, cpb);
    } else {
        q16 = SafeDivU32(totN16, bn);
        r16 = SafeModU32(totN16, bn);
    }
    t.kind = kPlane1D;
    t.a0 = static_cast<uint64_t>(c.b) | (static_cast<uint64_t>(c.d1) << 16);
    t.a1 = static_cast<uint64_t>(c.d2) | (static_cast<uint64_t>(c.d3) << 16) |
           (static_cast<uint64_t>(c.s1) << 32);
    t.a2 = static_cast<uint64_t>(q16) | (static_cast<uint64_t>(r16) << 32);
    t.a3 = static_cast<uint64_t>(d23Blk) | (static_cast<uint64_t>(c.isF16 ? 1 : 0) << 31) |
           (static_cast<uint64_t>(cpb) << 32);
    blockDim = bn;
    return true;
}

inline bool TryPlanRow2DCrop(const PlanCtx& c, BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const bool geomOk = (c.padMode == 0) && c.dimsOk && (c.s3 == c.d3) && (c.s2 < c.d2);
    const bool ubOk = (((c.d3 * c.eb) & 31LL) == 0LL) && (2 * c.s2 * c.d3 * c.eb <= kUbLim);
    if (!geomOk || !ubOk) {
        return false;
    }
    t.kind = kRow2DCrop;
    t.a0 = static_cast<uint64_t>(c.b) | (static_cast<uint64_t>(c.d1) << 16);
    t.a1 = static_cast<uint64_t>(c.d2) | (static_cast<uint64_t>(c.d3) << 16) |
           (static_cast<uint64_t>(c.s1) << 32);
    t.a2 = static_cast<uint64_t>(c.s2) | (static_cast<uint64_t>(c.isF16 ? 1 : 0) << 16);
    blockDim = static_cast<uint32_t>(SelectC14Bn(c.b, c.outBytes, c.b * c.s1, c.singleDie, c.cores));
    return true;
}

inline uint32_t SelectSdmaB1SplitShift(int64_t s2, int64_t outPlB)
{
    const bool canDiv4 = ((s2 & 3LL) == 0LL) && ((s2 >> 2) <= 255) && (4 * (outPlB >> 2) <= kUbLim);
    if (outPlB >= 65536 && canDiv4) {
        return 2U;
    }
    if (4 * outPlB <= kUbLim && s2 <= 255) {
        return 0U;
    }
    const bool canDiv2 = ((s2 & 1LL) == 0LL) && ((s2 >> 1) <= 255) && (4 * (outPlB >> 1) <= kUbLim);
    if (canDiv2) {
        return 1U;
    }
    return canDiv4 ? 2U : 99U;
}

inline bool TryPlanSdmaB1(const PlanCtx& c, bool s3Al32, bool d3Al32, int64_t outPlB,
                          BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const bool alignOk = (c.b == 1) && s3Al32 && d3Al32 && ((((c.d3 - c.s3) * c.eb) >> 5) <= 65535);
    const bool dim20 = (c.d1 < (1LL << 20)) && (c.d2 < (1LL << 20)) && (c.d3 < (1LL << 20));
    const bool ratioOk = (c.d3 > 4 * c.s3) || (c.s3 * c.eb > 256);
    if (!alignOk || !dim20 || !ratioOk) {
        return false;
    }
    const uint32_t splitShift = SelectSdmaB1SplitShift(c.s2, outPlB);
    if (splitShift > 2U) {
        return false;
    }
    const int64_t units = c.s1 << splitShift;
    const uint32_t bn = static_cast<uint32_t>(
        Select3DBn(1, c.outBytes, 2 * c.outBytes, units, c.singleDie, c.cores));
    const uint32_t u32 = static_cast<uint32_t>(units);
    t.kind = kSdmaB1;
    t.a0 = static_cast<uint64_t>(c.d1) | (static_cast<uint64_t>(c.d2) << 20) |
           (static_cast<uint64_t>(c.d3) << 40);
    t.a1 = static_cast<uint64_t>(c.s1) | (static_cast<uint64_t>(c.s2) << 16) |
           (static_cast<uint64_t>(c.s3) << 32) | (static_cast<uint64_t>(c.isF16 ? 1 : 0) << 48) |
           (static_cast<uint64_t>(splitShift) << 49);
    t.a2 = static_cast<uint64_t>(SafeDivU32(u32, bn)) | (static_cast<uint64_t>(SafeModU32(u32, bn)) << 32);
    blockDim = bn;
    return true;
}

inline bool TryPlanSdmaHighOr(const PlanCtx& c, int64_t outPlB,
                              BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const bool ratioOk = (c.b > 1) && (c.d3 >= 4 * c.s3) && ((c.d3 > 128) || (c.d3 >= 8 * c.s3));
    const bool limOk = (c.s2 <= 4095) && ((((c.d3 - c.s3) * c.eb) >> 5) <= 65535) && (2 * outPlB <= kUbLim);
    if (!ratioOk || !limOk) {
        return false;
    }
    t.kind = kSdmaHighOr;
    blockDim = static_cast<uint32_t>(
        Select3DBn(c.b, c.outBytes, 2 * c.outBytes, c.b * c.s1, c.singleDie, c.cores));
    return true;
}

inline bool TryPlanStripVcopy(const PlanCtx& c, uint32_t bn, BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const bool basicOk = (c.b <= 40) && (c.s3 * c.eb <= 256) && (c.s2 >= 16) && ((c.s2 & 7LL) == 0LL);
    const bool limOk = (c.s2 <= c.d2) && (c.s2 <= 255) && (c.d3 * c.eb <= 8160);
    if (!basicOk || !limOk || c.b * c.s1 >= 4 * static_cast<int64_t>(bn)) {
        return false;
    }
    const uint32_t totSt = static_cast<uint32_t>(c.b * c.s1 * (c.s2 >> 3));
    const uint32_t maxRn = (SafeDivU32(totSt, bn) + ((SafeModU32(totSt, bn) != 0U) ? 1U : 0U)) << 3;
    const bool ubOk = (maxRn > 0U) && (static_cast<int64_t>(maxRn) * (c.d3 + c.s3) * c.eb <= kUbLim);
    if (!ubOk || (((c.s2 * c.d3 * c.eb) >> 5) > 65535)) {
        return false;
    }
    t.kind = kStripVcopy;
    blockDim = bn;
    return true;
}

inline bool TryPlanMpLaVcopy(const PlanCtx& c, uint32_t bn, int64_t inPlB, int64_t outPlB,
                             BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const bool geomOk = (c.s3 * c.eb <= 256) && (c.s2 <= c.d2) && (c.s2 <= 255) && (c.d3 * c.eb <= 8160);
    const bool ubOk = ((((c.d2 - c.s2) * c.d3 * c.eb) >> 5) <= 65535) && (2 * (inPlB + outPlB) <= kUbFull);
    if (!geomOk || !ubOk) {
        return false;
    }
    t.kind = kMpLaVcopy;
    blockDim = bn;
    return true;
}

inline bool TryPlanVredOrWide(const PlanCtx& c, bool s3Al32, bool d3Al32, uint32_t bn,
                              int64_t inPlB, int64_t outPlB, int64_t dmaBytes,
                              BodySliceExtractTiling& t, uint32_t& blockDim)
{
    const int64_t vredUb = 2 * (inPlB + ((outPlB + 31LL) & ~31LL)) + (((c.s2 * c.d3 + 7) >> 3) + 256LL);
    const bool vredGeom = !s3Al32 && ((c.d3 & 31LL) == 0LL) && (c.d3 <= 128) && (c.s2 <= c.d2);
    if (vredGeom && c.s2 <= 255 && vredUb <= kUbLim) {
        t.kind = kVredVec;
        blockDim = bn;
        return true;
    }
    const bool wideGeom = s3Al32 && d3Al32 && (c.s2 <= c.d2) && (c.s3 * c.eb <= 1024);
    if (wideGeom && c.d3 * c.eb <= 8160 && 4 * (c.d3 + c.s3) * c.eb <= kUbLim) {
        t.kind = kVcopyWide;
        blockDim = static_cast<uint32_t>(
            Select3DBn(c.b, c.outBytes, dmaBytes, c.b * c.s1 * 4, c.singleDie, c.cores));
        return true;
    }
    return false;
}

inline bool TryPlanSub3DAiv(const PlanCtx& c, BodySliceExtractTiling& t, uint32_t& blockDim)
{
    if (c.padMode != 0 || !c.dimsOk || c.s3 >= c.d3) {
        return false;
    }
    const bool s3Al32 = ((c.s3 * c.eb) & 31LL) == 0LL;
    const bool d3Al32 = ((c.d3 * c.eb) & 31LL) == 0LL;
    const int64_t inPlB = c.s2 * c.d3 * c.eb;
    const int64_t outPlB = c.s2 * c.s3 * c.eb;
    const int64_t dmaBytes = c.b * c.s1 * inPlB + c.outBytes;
    if (TryPlanSdmaB1(c, s3Al32, d3Al32, outPlB, t, blockDim)) {
        return true;
    }
    const uint32_t bn = static_cast<uint32_t>(
        Select3DBn(c.b, c.outBytes, dmaBytes, c.b * c.s1, c.singleDie, c.cores));
    t.a0 = static_cast<uint64_t>(c.b) | (static_cast<uint64_t>(c.d1) << 16);
    t.a1 = static_cast<uint64_t>(c.d2) | (static_cast<uint64_t>(c.d3) << 16) |
           (static_cast<uint64_t>(c.s1) << 32);
    t.a2 = static_cast<uint64_t>(c.s2) | (static_cast<uint64_t>(c.s3) << 16) |
           (static_cast<uint64_t>(c.isF16 ? 1 : 0) << 32);
    if (s3Al32 && d3Al32) {
        if (TryPlanSdmaHighOr(c, outPlB, t, blockDim) ||
            TryPlanStripVcopy(c, bn, t, blockDim) ||
            TryPlanMpLaVcopy(c, bn, inPlB, outPlB, t, blockDim)) {
            return true;
        }
    }
    return TryPlanVredOrWide(c, s3Al32, d3Al32, bn, inPlB, outPlB, dmaBytes, t, blockDim);
}

inline void PlanFallbackAny(const PlanCtx& c, BodySliceExtractTiling& t, uint32_t& blockDim)
{
    int64_t fbWant = c.cores;
    if (c.outBytes <= 8192) {
        fbWant = c.b;
    } else if (c.outBytes <= 1024 * 1024) {
        fbWant = c.singleDie;
    }
    blockDim = static_cast<uint32_t>(FinalizeCoreCount(fbWant, c.b * c.s1 * c.s2, c.cores));
    if (c.dimsOk) {
        t.kind = kGeneralAny;
        t.a0 = static_cast<uint64_t>(c.b) | (static_cast<uint64_t>(c.d1) << 16) |
               (static_cast<uint64_t>(t.flags) << 40);
        t.a1 = static_cast<uint64_t>(c.d2) | (static_cast<uint64_t>(c.d3) << 16) |
               (static_cast<uint64_t>(c.s1) << 32);
        t.a2 = static_cast<uint64_t>(c.s2) | (static_cast<uint64_t>(c.s3) << 16) |
               (static_cast<uint64_t>(c.padU32) << 32);
    } else {
        t.kind = kHugeAny;
    }
}

}  // namespace body_slice_host_plan

#endif  // BODY_SLICE_EXTRACT_TILING_PLAN_H_

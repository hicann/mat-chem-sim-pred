/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_EXTRACT_TILING_H_
#define BODY_SLICE_EXTRACT_TILING_H_

#include <cstdint>

struct BodySliceExtractTiling
{
    uint32_t kind;
    int32_t flags;
    uint32_t padU32;
    uint64_t a0;
    uint64_t a1;
    uint64_t a2;
    uint64_t a3;
    int64_t b;
    int64_t d1;
    int64_t d2;
    int64_t d3;
    int64_t s1;
    int64_t s2;
    int64_t s3;
};

namespace body_slice_host_plan
{
// MIX_AIC_1_2 kernels (tilingKey = 1)
constexpr uint32_t kTinyS1Mix = 1U;
constexpr uint32_t kTiny1DMix = 2U;
constexpr uint32_t kPadOobMix = 3U;
constexpr uint32_t kTinyVol3DMix = 4U;
constexpr uint32_t kCropStr2Mix = 5U;
constexpr uint32_t kCropB2D64Mix = 6U;
// AIV_ONLY kernels (tilingKey = 0)
constexpr uint32_t kFull1DPf = 7U;
constexpr uint32_t kPlane1D = 8U;
constexpr uint32_t kRow2DCrop = 9U;
constexpr uint32_t kSdmaB1 = 10U;
constexpr uint32_t kSdmaHighOr = 11U;
constexpr uint32_t kStripVcopy = 12U;
constexpr uint32_t kMpLaVcopy = 13U;
constexpr uint32_t kVredVec = 14U;
constexpr uint32_t kVcopyWide = 15U;
constexpr uint32_t kGeneralAny = 16U;
constexpr uint32_t kHugeAny = 17U;

constexpr uint64_t kTilingKeyAiv = 0ULL;
constexpr uint64_t kTilingKeyMix = 1ULL;
constexpr int64_t kUbFull = 192LL * 1024LL;
constexpr int64_t kUbLim = 192LL * 1024LL - 1024LL;

struct PlanCtx
{
    int64_t b;
    int64_t d1;
    int64_t d2;
    int64_t d3;
    int64_t s1;
    int64_t s2;
    int64_t s3;
    int64_t padMode;
    int64_t eb;
    int64_t outElems;
    int64_t outBytes;
    int64_t inElems;
    int64_t inBytes;
    int64_t cores;
    int64_t singleDie;
    uint32_t padU32;
    bool isF16;
    bool ptrsAligned32;
    bool dimsOk;
};

inline uint32_t FloatToU32Bits(float v)
{
    union {
        float f;
        uint32_t u;
    } cvt{};
    cvt.f = v;
    return cvt.u;
}

inline int64_t SafeDivI64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

inline int64_t SafeModI64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num % den;
}

inline uint32_t SafeDivU32(uint32_t num, uint32_t den)
{
    if (den == 0U) {
        return 0U;
    }
    return num / den;
}

inline uint32_t SafeModU32(uint32_t num, uint32_t den)
{
    if (den == 0U) {
        return 0U;
    }
    return num % den;
}

inline uint16_t EncodeF32ToF16(float v)
{
    const uint32_t u = FloatToU32Bits(v);
    const uint32_t s = (u >> 16) & 0x8000U;
    const uint32_t mag = u & 0x7FFFFFFFU;
    if (mag >= 0x47800000U) {
        return static_cast<uint16_t>(s | ((mag > 0x7F800000U) ? 0x7E00U : 0x7C00U));
    }
    if (mag < 0x38800000U) {
        const uint32_t sh = 125U - (mag >> 23);
        if (sh > 24U) {
            return static_cast<uint16_t>(s);
        }
        const uint32_t sig = (mag & 0x7FFFFFU) | 0x800000U;
        uint32_t res = sig >> sh;
        const uint32_t lo = sig & ((1U << sh) - 1U);
        const uint32_t mid = 1U << (sh - 1U);
        res += (lo > mid || (lo == mid && (res & 1U))) ? 1U : 0U;
        return static_cast<uint16_t>(s | res);
    }
    const uint32_t biased = mag - 0x38000000U;
    const uint32_t roundBias = 0x0FFFU + ((biased >> 13) & 1U);
    return static_cast<uint16_t>(s | ((biased + roundBias) >> 13));
}

inline int64_t FinalizeCoreCount(int64_t want, int64_t workN, int64_t cores)
{
    if (want > cores) {
        want = cores;
    }
    if (workN < want) {
        want = (workN > 0) ? workN : 1;
    }
    if (want > 1 && (want & 1LL) != 0LL) {
        want = (want + 1 <= cores) ? (want + 1) : (want - 1);
    }
    return (want > 0) ? want : 1;
}

inline int64_t SelectC15Bn(int64_t outBytes, int64_t workN, int64_t singleDie, int64_t cores)
{
    const int64_t halfDie = (singleDie >= 4) ? (singleDie / 2) : singleDie;
    int64_t want = cores;
    if (outBytes <= 256 * 1024) {
        want = halfDie;
    } else if (outBytes <= 2560 * 1024) {
        want = singleDie;
    }
    return FinalizeCoreCount(want, workN, cores);
}

inline int64_t AlignWantToBatch(int64_t b, int64_t want)
{
    if (b <= 1 || want < b || SafeModI64(want, b) == 0) {
        return want;
    }
    const int64_t aligned = SafeDivI64(want, b) * b;
    return (aligned * 10 >= want * 9) ? aligned : want;
}

inline int64_t SelectC14Bn(int64_t b, int64_t outBytes, int64_t workN, int64_t singleDie, int64_t cores)
{
    const int64_t halfDie = (singleDie >= 4) ? (singleDie / 2) : singleDie;
    const int64_t dualSafe = (cores >= 40) ? 32 : cores;
    const bool singleDivOk = (b == 1) || (singleDie >= b && SafeModI64(singleDie, b) == 0);
    int64_t want = cores;
    if (outBytes <= 256 * 1024 && b <= halfDie) {
        want = halfDie;
    } else if (outBytes <= 4608 * 1024 && singleDivOk) {
        want = singleDie;
    } else if (outBytes <= 16384 * 1024) {
        want = dualSafe;
    }
    if (want > cores) {
        want = cores;
    }
    if (workN < want) {
        want = (workN > 0) ? workN : 1;
    }
    want = AlignWantToBatch(b, want);
    return FinalizeCoreCount(want, want, cores);
}

inline int64_t Select3DBn(int64_t b, int64_t outBytes, int64_t dmaBytes, int64_t workN,
                          int64_t singleDie, int64_t cores)
{
    const int64_t halfDie = (singleDie >= 4) ? (singleDie / 2) : singleDie;
    int64_t want = cores;
    if (b <= 1) {
        if (outBytes <= 192 * 1024 && dmaBytes <= 512 * 1024) {
            want = halfDie;
        } else if (outBytes <= 2048 * 1024 && dmaBytes <= 6144 * 1024) {
            want = singleDie;
        }
    } else {
        if (outBytes <= 256 * 1024 && dmaBytes <= 768 * 1024 && b <= halfDie) {
            want = halfDie;
        } else if (outBytes <= 1536 * 1024 && dmaBytes <= 4096 * 1024) {
            want = singleDie;
        }
    }
    return FinalizeCoreCount(want, workN, cores);
}

}  // namespace body_slice_host_plan

#include "body_slice_extract_tiling_plan.h"

namespace body_slice_host_plan
{
inline PlanCtx MakePlanCtx(int64_t b, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2,
                           int64_t s3, bool isF16, int64_t padMode, float padValue,
                           bool ptrsAligned32, int64_t availCores)
{
    PlanCtx c{};
    c.b = b;
    c.d1 = d1;
    c.d2 = d2;
    c.d3 = d3;
    c.s1 = s1;
    c.s2 = s2;
    c.s3 = s3;
    c.padMode = padMode;
    c.isF16 = isF16;
    c.ptrsAligned32 = ptrsAligned32;
    c.eb = isF16 ? 2LL : 4LL;
    c.outElems = b * s1 * s2 * s3;
    c.outBytes = c.outElems * c.eb;
    c.inElems = b * d1 * d2 * d3;
    c.inBytes = c.inElems * c.eb;
    c.cores = (availCores > 20LL) ? 20LL : availCores;
    c.singleDie = c.cores;
    c.padU32 = EncodePadBits(isF16, padValue);
    const bool inDimsOk = (b < 65536) && (d1 < (1LL << 24)) && (d2 < 65536) && (d3 < 65536);
    c.dimsOk = inDimsOk && (s1 < (1LL << 24)) && (s2 < 65536) && (s3 < 65536);
    return c;
}

inline bool BuildPlan(int64_t b, int64_t d1, int64_t d2, int64_t d3, int64_t s1, int64_t s2, int64_t s3,
                      bool isF16, int64_t padMode, float padValue, bool ptrsAligned32, int64_t availCores,
                      BodySliceExtractTiling& t, uint32_t& blockDim, uint64_t& tilingKey)
{
    if (!ValidatePlanArgs(b, d1, d2, d3, s1, s2, s3, padMode, availCores)) {
        return false;
    }
    const PlanCtx c = MakePlanCtx(b, d1, d2, d3, s1, s2, s3, isF16, padMode, padValue,
                                  ptrsAligned32, availCores);
    t = BodySliceExtractTiling{};
    t.flags = static_cast<int32_t>(padMode) | (isF16 ? 2 : 0);
    t.padU32 = c.padU32;
    t.b = b;
    t.d1 = d1;
    t.d2 = d2;
    t.d3 = d3;
    t.s1 = s1;
    t.s2 = s2;
    t.s3 = s3;

    if (TryPlanMixKernels(c, t, blockDim, tilingKey)) {
        return true;
    }
    tilingKey = kTilingKeyAiv;
    if (TryPlanFull1DPf(c, t, blockDim) || TryPlanPlane1D(c, t, blockDim) ||
        TryPlanRow2DCrop(c, t, blockDim) || TryPlanSub3DAiv(c, t, blockDim)) {
        return true;
    }
    PlanFallbackAny(c, t, blockDim);
    return true;
}

}  // namespace body_slice_host_plan

#endif  // BODY_SLICE_EXTRACT_TILING_H_

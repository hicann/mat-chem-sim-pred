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

#include <cstdint>

namespace bs_tiling {

constexpr uint32_t kBsModeNoop = 0U;
constexpr uint32_t kBsModeTiny = 1U;
constexpr uint32_t kBsModeBlock = 2U;
constexpr uint32_t kBsModeGeneral = 3U;

constexpr int32_t kBsDtypeFp32 = 0;
constexpr int32_t kBsDtypeFp16 = 1;

constexpr uint32_t kBsMaxAivCores = 20U;
constexpr int64_t kBsTinyByteCap = 4096LL;
constexpr int64_t kBsTinyDimCap = (1LL << 20);
constexpr int64_t kBsU16Cap = 65535LL;
constexpr int64_t kBsU24Cap = 16777215LL;

struct alignas(32) BsTilingParams {
    int64_t batch;
    int64_t inD0;
    int64_t inD1;
    int64_t inD2;
    int64_t outS0;
    int64_t outS1;
    int64_t outS2;
    uint32_t dispatchMode;
    uint32_t isPad;
    uint32_t isFp16;
    uint32_t padBits;
    uint32_t blockDim;
    uint32_t reserved;
};

union BsFloatU32Bits {
    float fval;
    uint32_t uval;
};

inline uint32_t BsFloatToU32Bits(float val)
{
    BsFloatU32Bits conv;
    conv.fval = val;
    return conv.uval;
}

inline uint16_t BsSubnormalToHalf(uint32_t sign, uint32_t mag)
{
    uint32_t shift = 125U - (mag >> 23U);
    if (shift > 24U) {
        return static_cast<uint16_t>(sign);
    }
    uint32_t mant = (mag & 0x7FFFFFU) | 0x800000U;
    uint32_t out = mant >> shift;
    uint32_t rem = mant & ((1U << shift) - 1U);
    uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (out & 1U) != 0U)) {
        ++out;
    }
    return static_cast<uint16_t>(sign | out);
}

inline uint16_t BsFloatToHalfBits(float val)
{
    uint32_t bits = BsFloatToU32Bits(val);
    uint32_t sign = (bits >> 16U) & 0x8000U;
    uint32_t mag = bits & 0x7FFFFFFFU;
    if (mag >= 0x47800000U) {
        uint32_t special = (mag > 0x7F800000U) ? 0x7E00U : 0x7C00U;
        return static_cast<uint16_t>(sign | special);
    }
    if (mag < 0x38800000U) {
        return BsSubnormalToHalf(sign, mag);
    }
    uint32_t adj = mag - 0x38000000U;
    uint32_t rnd = 0x0FFFU + ((adj >> 13U) & 1U);
    return static_cast<uint16_t>(sign | ((adj + rnd) >> 13U));
}

inline uint32_t BsEncodePadPattern(float padValue, bool isFp16)
{
    if (!isFp16) {
        return BsFloatToU32Bits(padValue);
    }
    uint32_t halfBits = static_cast<uint32_t>(BsFloatToHalfBits(padValue));
    return halfBits | (halfBits << 16U);
}

inline bool BsSafeMul5(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t& out)
{
    int64_t p0 = 0LL;
    int64_t p1 = 0LL;
    int64_t p2 = 0LL;
    if (__builtin_mul_overflow(a, b, &p0) || __builtin_mul_overflow(p0, c, &p1)) {
        return false;
    }
    if (__builtin_mul_overflow(p1, d, &p2) || __builtin_mul_overflow(p2, e, &out)) {
        return false;
    }
    return true;
}

inline bool BsValidateDims(int64_t batch, const int64_t inDims[3], const int64_t outDims[3])
{
    if (batch <= 0LL || inDims[0] <= 0LL || inDims[1] <= 0LL || inDims[2] <= 0LL) {
        return false;
    }
    if (outDims[0] < 0LL || outDims[1] < 0LL || outDims[2] < 0LL) {
        return false;
    }
    return true;
}

inline bool BsIsTinyEligible(const BsTilingParams& p, int64_t outBytes)
{
    if (p.isFp16 != 0U || p.batch > 1LL || outBytes > kBsTinyByteCap) {
        return false;
    }
    bool inOk = (p.inD0 < kBsTinyDimCap && p.inD1 < kBsTinyDimCap && p.inD2 < kBsTinyDimCap);
    bool outOk = (p.outS0 < kBsTinyDimCap && p.outS1 < kBsTinyDimCap && p.outS2 < kBsTinyDimCap);
    return inOk && outOk;
}

inline bool BsIsBlockEligible(const BsTilingParams& p, int64_t outBytes, int64_t elemBytes)
{
    if (p.isPad != 0U || outBytes <= kBsTinyByteCap) {
        return false;
    }
    bool inPack = (p.batch <= kBsU16Cap && p.inD0 <= kBsU24Cap && p.inD1 <= kBsU16Cap && p.inD2 <= kBsU16Cap);
    bool outPack = (p.outS0 <= kBsU24Cap && p.outS1 <= kBsU16Cap && p.outS2 <= kBsU16Cap);
    if (!inPack || !outPack) {
        return false;
    }
    bool sAligned = (((p.outS2 * elemBytes) & 31LL) == 0LL);
    bool dAligned = (((p.inD2 * elemBytes) & 31LL) == 0LL);
    return sAligned && dAligned;
}

inline uint32_t BsSelectGeneralBlocks(const BsTilingParams& p, int64_t elemBytes, uint32_t modAiv)
{
    if (((p.outS2 * elemBytes) & 31LL) == 0LL) {
        return modAiv;
    }
    int64_t batchBytes = 0LL;
    if (p.batch >= 2LL && BsSafeMul5(1LL, p.outS0, p.outS1, p.outS2, elemBytes, batchBytes)) {
        if ((batchBytes & 31LL) == 0LL) {
            uint32_t bCap = static_cast<uint32_t>(p.batch);
            return (p.batch <= static_cast<int64_t>(modAiv)) ? bCap : modAiv;
        }
    }
    return 1U;
}

inline bool BsParseMode(const char* mode, bool& isPad)
{
    if (mode == nullptr) {
        return false;
    }
    if (mode[0] == 'c' && mode[1] == 'r' && mode[2] == 'o' && mode[3] == 'p' && mode[4] == '\0') {
        isPad = false;
        return true;
    }
    if (mode[0] == 'p' && mode[1] == 'a' && mode[2] == 'd' && mode[3] == '\0') {
        isPad = true;
        return true;
    }
    return false;
}

inline bool BsBuildTilingPlan(int64_t batch, const int64_t inDims[3], const int64_t outDims[3],
                              bool isPad, bool isFp16, float padValue, uint32_t availAiv, BsTilingParams& out)
{
    if (!BsValidateDims(batch, inDims, outDims)) {
        return false;
    }
    int64_t elemBytes = isFp16 ? 2LL : 4LL;
    int64_t inBytes = 0LL;
    int64_t outBytes = 0LL;
    if (!BsSafeMul5(batch, inDims[0], inDims[1], inDims[2], elemBytes, inBytes) ||
        !BsSafeMul5(batch, outDims[0], outDims[1], outDims[2], elemBytes, outBytes)) {
        return false;
    }
    out.batch = batch;
    out.inD0 = inDims[0];
    out.inD1 = inDims[1];
    out.inD2 = inDims[2];
    out.outS0 = outDims[0];
    out.outS1 = outDims[1];
    out.outS2 = outDims[2];
    out.isPad = isPad ? 1U : 0U;
    out.isFp16 = isFp16 ? 1U : 0U;
    out.padBits = BsEncodePadPattern(padValue, isFp16);
    out.reserved = 0U;
    if (outBytes == 0LL) {
        out.dispatchMode = kBsModeNoop;
        out.blockDim = 1U;
        return true;
    }
    uint32_t safeAiv = (availAiv > 0U) ? availAiv : 1U;
    uint32_t modAiv = (safeAiv >= kBsMaxAivCores) ? kBsMaxAivCores : safeAiv;
    if (BsIsTinyEligible(out, outBytes)) {
        out.dispatchMode = kBsModeTiny;
        out.blockDim = 1U;
        return true;
    }
    if (BsIsBlockEligible(out, outBytes, elemBytes)) {
        out.dispatchMode = kBsModeBlock;
        out.blockDim = modAiv;
        return true;
    }
    out.dispatchMode = kBsModeGeneral;
    out.blockDim = BsSelectGeneralBlocks(out, elemBytes, modAiv);
    return true;
}

inline uint64_t BsAlignedTilingWorkspace()
{
    return ((sizeof(BsTilingParams) + 31ULL) >> 5U) << 5U;
}

}

#endif

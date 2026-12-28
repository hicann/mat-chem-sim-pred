/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_TYPES_H
#define QIJI_RN_TYPES_H

#include "kernel_operator.h"
#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t*
#endif

namespace qiji_rn_dev {

constexpr uint32_t RN_ROUTE_LEN1 = 1u;
constexpr uint32_t RN_ROUTE_TINY_S23 = 2u;
constexpr uint32_t RN_ROUTE_SMALL_C2 = 3u;
constexpr uint32_t RN_ROUTE_SMALL_PACK = 4u;
constexpr uint32_t RN_ROUTE_SHORT_L3C2 = 5u;
constexpr uint32_t RN_ROUTE_BATCH_C4_FUSED = 6u;
constexpr uint32_t RN_ROUTE_C1_ROWS512 = 7u;
constexpr uint32_t RN_ROUTE_LONGL_C64 = 8u;
constexpr uint32_t RN_ROUTE_GENERAL = 9u;

union RnF32Bits {
    uint32_t u;
    float f;
};

__aicore__ __attribute__((always_inline)) static inline float RnQuietNanF32()
{
    RnF32Bits box;
    box.u = 0x7FC00000u;
    return box.f;
}

__aicore__ __attribute__((always_inline)) static inline float RnBitsToF32(uint32_t bits)
{
    RnF32Bits box;
    box.u = bits;
    return box.f;
}

__aicore__ __attribute__((always_inline)) static inline uint32_t RnF32ToBits(float val)
{
    RnF32Bits box;
    box.f = val;
    return box.u;
}

__aicore__ __attribute__((always_inline)) static inline uint64_t RnPackU32Pair(uint32_t lo, uint32_t hi)
{
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__aicore__ __attribute__((always_inline)) static inline float RnSqrtScalar(float x)
{
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    uint32_t xi = RnF32ToBits(x);
    uint32_t yi = 0x5F3759DFu - (xi >> 1);
    float y = RnBitsToF32(yi);
    float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    float r = x * y;
    if (r == 0.0f) {
        return 0.0f;
    }
    r = 0.5f * (r + x / r);
    if (r == 0.0f) {
        return 0.0f;
    }
    r = 0.5f * (r + x / r);
    return r;
}

struct alignas(256) RnLen1Ub {
    float xIn[8192];
    float stdOut[8192];
    float yOut[8192];
    float betaIn[256];
    float cZero[64];
    float cNan[64];
    uint8_t mValid[1024];
    uint64_t ptrBox[32];
};
static_assert(sizeof(RnLen1Ub) <= 131072, "RnLen1Ub check");

struct alignas(256) RnTinyS23Ub {
    float xIn[64];
    float tAll[64];
    float zAll[64];
    float wAll[64];
    float dAll[64];
    float sqAll[64];
    float yPack[64];
    float yOut[64];
    float meanOut[64];
    float stdOut[64];
    float sum[64];
    float cnt[64];
    float invCnt[64];
    float sq[64];
    float inv[64];
    float tmp[64];
    float invLut[64];
    float cZero[64];
    float cOne[64];
    float cTwo[64];
    float cNan[64];
    uint32_t tIdx[64];
    uint32_t invIdx[64];
    uint32_t lutIdx[64];
};
static_assert(sizeof(RnTinyS23Ub) <= 16384, "RnTinyS23Ub check");

struct alignas(256) RnSmallC2Ub {
    float xIn[512];
    float ch0[256];
    float ch1[256];
    float sqCh0[256];
    float sqCh1[256];
    float dPack[512];
    float yOut[512];
    float ch01[64];
    float z01[64];
    float w01[64];
    float q01[64];
    float bcastM[64];
    float bcastI[64];
    float sumPair[64];
    float sqPair[64];
    float cntPair[64];
    float mPair[64];
    float mSqPair[64];
    float varPair[64];
    float sdPair[64];
    float invPair[64];
    float tmpPair[64];
    float meanOut[64];
    float stdOut[64];
    float cZero[64];
    float cOne[64];
    float cNan[64];
    uint32_t interIdx[64];
    uint32_t bcastIdx[64];
    uint8_t mFinite[64];
    uint8_t mStable[64];
};
static_assert(sizeof(RnSmallC2Ub) <= 32768, "RnSmallC2Ub check");

struct alignas(256) RnSmallPackUb {
    float xIn[512];
    float xPack[256];
    float dPack[256];
    float sqPack[256];
    float yPad[256];
    float yOut[512];
    float bcastM[256];
    float bcastA[256];
    float bcastB[256];
    float laneMask[64];
    float tmp0[64];
    float tmpQ[64];
    float sum0[64];
    float sq0[64];
    float mSq0[64];
    float var0[64];
    float meanOut[64];
    float stdOut[64];
    float inv0[64];
    float gammaIn[64];
    float betaIn[64];
    float gammaRep[64];
    float betaRep[64];
    float cZero[64];
    float cOne[64];
    uint32_t gatherIdx[256];
    uint32_t invIdx[256];
    uint32_t gIdx[64];
    uint64_t patMask[16];
    uint8_t mFinite[64];
    uint8_t mStable[64];
};
static_assert(sizeof(RnSmallPackUb) <= 32768, "RnSmallPackUb check");

struct alignas(256) RnBatchC4Ub {
    float xIn[8192];
    float xFold[4096];
    float sqBuf[8192];
    float yBuf[8192];
    float loA[64];
    float hiA[64];
    float loB[64];
    float hiB[64];
    float sumVec[64];
    float sqVec[64];
    float mVec[64];
    float varVec[64];
    float mSqVec[64];
    float stdVec[64];
    float invVec[64];
    float m0Dup[64];
    float m1Dup[64];
    float i0Dup[64];
    float i1Dup[64];
    float bVec[64];
    float tmpVec[64];
    float gammaIn[64];
    float betaIn[64];
    float cZero[64];
    float cOne[64];
    uint32_t loIdx[64];
    uint32_t hiIdx[64];
    uint32_t d0Idx[64];
    uint32_t d1Idx[64];
    uint8_t mFinite[64];
    uint8_t mStable[64];
};
static_assert(sizeof(RnBatchC4Ub) <= 131072, "RnBatchC4Ub check");

struct alignas(256) RnShortL3C2Ub {
    float xIn[1536];
    float x0[512];
    float x1[512];
    float x2[512];
    float yOut[1536];
    float meanBuf[512];
    float stdBuf[512];
    float meanOut[512];
    float stdOut[512];
    float invBuf[512];
    float tmpA[512];
    float tmpB[512];
    float tmpC[512];
    float cOne[64];
    uint8_t mFinite[128];
};
static_assert(sizeof(RnShortL3C2Ub) <= 49152, "RnShortL3C2Ub check");

struct alignas(512) RnC1Rows512Ub {
    float xBuf[2][8192];
    float yBuf[2][8192];
    float sqBuf[8192];
    float t1X[1024];
    float t1Q[1024];
    float t2X[128];
    float t2Q[128];
    float bcastM[128];
    float bcastInv[128];
    float meanOut[256];
    float stdOut[256];
    float varOut[256];
    float mSqOut[256];
    float sums[64];
    float vars[64];
    float invs[64];
    float tmpVec[64];
    float cZero[64];
    float cOne[64];
    uint8_t mFinite[64];
    uint8_t mStable[64];
};
static_assert(sizeof(RnC1Rows512Ub) <= 180224, "RnC1Rows512Ub check");

struct alignas(512) RnLongLC64Ub {
    float xIn[26624];
    float foldBuf[6656];
    float sqBuf[6656];
    float sqTmp[6656];
    float localPair[128];
    float meanVec[64];
    float stdVec[64];
    float invVec[64];
    float tmpVec[64];
    float tmpVec2[64];
    float gammaIn[64];
    float betaIn[64];
    float cZero[64];
    float cOne[64];
};
static_assert(sizeof(RnLongLC64Ub) <= 192512, "RnLongLC64Ub check");

struct alignas(256) RnGeneralUb {
    float xBuf[8192];
    float yBuf[8192];
    float sumBuf[64];
    float sqBuf[64];
    float meanBuf[64];
    float stdBuf[64];
    float scaleBuf[64];
    float gammaBuf[64];
    float betaBuf[64];
    uint32_t cntBuf[64];
};
static_assert(sizeof(RnGeneralUb) <= 98304, "RnGeneralUb check");

}

#endif

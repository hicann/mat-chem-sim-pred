/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsNeighborListPbc {
namespace NsDirect {

__aicore__ inline void VorFold768To32(__ubuf__ uint16_t* pDst, __ubuf__ uint16_t* pSrc)
{
    set_vector_mask(~0ULL, ~0ULL);
    vor(pDst, pSrc, pSrc + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vor(pDst, pDst, pSrc + 256U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    vor(pDst, pDst, pDst + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vor(pDst, pDst, pDst + 32U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vor(pDst, pDst, pDst + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
}

#include "regime_direct_exact.h"

template <uint32_t kCLen>
__aicore__ inline void DirectStage1BrcbDiff(
    __ubuf__ uint8_t* pUB, uint32_t iTile, uint32_t curTi, uint32_t aStride, bool isOrtho, bool noWrap)
{
    constexpr uint32_t cReps = kCLen >> 6U;
    constexpr uint8_t dstRepS = static_cast<uint8_t>(cReps << 3U);
    const uint8_t curTi8 = static_cast<uint8_t>(curTi);
    const uint32_t iAln = iTile & ~7U, iDelta = iTile - iAln;
    const uint8_t nBrcb = static_cast<uint8_t>((iDelta + curTi + 7U) >> 3U);
    __ubuf__ float* pXJF = DUbAt<float>(pUB, kOffXJ), *pDF = DUbAt<float>(pUB, kOffDF);
    __ubuf__ float* pBrcbF = DUbAt<float>(pUB, kOffBrcb);
    __ubuf__ uint32_t* pXJU = DUbAt<uint32_t>(pUB, kOffXJ), *pBrcbU = DUbAt<uint32_t>(pUB, kOffBrcb);
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(pBrcbU, pXJU + iAln, 1U, 8U, nBrcb);
    vbrcb(pBrcbU + kBrcbAxisStride, pXJU + kCLen + iAln, 1U, 8U, nBrcb);
    vbrcb(pBrcbU + 2U * kBrcbAxisStride, pXJU + 2U * kCLen + iAln, 1U, 8U, nBrcb);
    if constexpr (kCLen == 64U) {
        if (!isOrtho && !noWrap) {
            __ubuf__ uint32_t* pFJU = DUbAt<uint32_t>(pUB, kOffFJ64), *pFB = DUbAt<uint32_t>(pUB, kOffBrcb + 9216U);
            vbrcb(pFB, pFJU + iAln, 1U, 8U, nBrcb);
            vbrcb(pFB + kBrcbAxisStride, pFJU + kCLen + iAln, 1U, 8U, nBrcb);
            vbrcb(pFB + 2U * kBrcbAxisStride, pFJU + 2U * kCLen + iAln, 1U, 8U, nBrcb);
        }
    }
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t ax = 0U; ax < 3U; ++ax) {
        vsub(pDF + ax * aStride, pBrcbF + ax * kBrcbAxisStride + (iDelta << 3U), pXJF + ax * kCLen, curTi8, 1U, 0U, 1U, dstRepS, 1U, 0U);
    }
    if constexpr (kCLen == 64U) {
        if (!isOrtho && !noWrap) {
            __ubuf__ float* pFJF = DUbAt<float>(pUB, kOffFJ64), *pFB = DUbAt<float>(pUB, kOffBrcb + 9216U);
            __ubuf__ float* pNShF = DUbAt<float>(pUB, kOffNShift);
            const uint32_t bOff0 = iDelta << 3U;
            vsub(pNShF, pFB + bOff0, pFJF, curTi8, 1U, 0U, 1U, dstRepS, 1U, 0U);
            vsub(pNShF + aStride, pFB + kBrcbAxisStride + bOff0, pFJF + kCLen, curTi8, 1U, 0U, 1U, dstRepS, 1U, 0U);
            vsub(pNShF + 2U * aStride, pFB + 2U * kBrcbAxisStride + bOff0, pFJF + 2U * kCLen, curTi8, 1U, 0U, 1U, dstRepS, 1U, 0U);
        }
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void DirectStage1MicAndD2(
    __ubuf__ uint8_t* pUB, uint32_t aStride, uint32_t vReps, bool isOrtho, bool noWrap, uint32_t gMask, float rCutSq)
{
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta), *pDF = DUbAt<float>(pUB, kOffDF);
    __ubuf__ float* pNShF = DUbAt<float>(pUB, kOffNShift), *pD2 = DUbAt<float>(pUB, kOffD2);
    const uint8_t vR8 = static_cast<uint8_t>(vReps);
    if (__builtin_expect(isOrtho, 1)) {
        float i0F = pMeta[16U], i4F = pMeta[20U], i8F = pMeta[24U], nb0 = -pMeta[0U], nb4 = -pMeta[4U], nb8 = -pMeta[8U];
        vmuls(pNShF, pDF, i0F, vR8, 1U, 1U, 8U, 8U); vmuls(pNShF + aStride, pDF + aStride, i4F, vR8, 1U, 1U, 8U, 8U); vmuls(pNShF + 2U * aStride, pDF + 2U * aStride, i8F, vR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vconv_f322f32r(pNShF, pNShF, vR8, 1U, 1U, 8U, 8U); vconv_f322f32r(pNShF + aStride, pNShF + aStride, vR8, 1U, 1U, 8U, 8U); vconv_f322f32r(pNShF + 2U * aStride, pNShF + 2U * aStride, vR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vaxpy(pDF, pNShF, nb0, vR8, 1U, 1U, 8U, 8U); vaxpy(pDF + aStride, pNShF + aStride, nb4, vR8, 1U, 1U, 8U, 8U); vaxpy(pDF + 2U * aStride, pNShF + 2U * aStride, nb8, vR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    } else if (!noWrap) {
        if (__builtin_expect(gMask != 0U, 0)) BuildGuardMaskInlineCold(aStride, vReps, gMask);
        vconv_f322f32r(pNShF, pNShF, vR8, 1U, 1U, 8U, 8U); vconv_f322f32r(pNShF + aStride, pNShF + aStride, vR8, 1U, 1U, 8U, 8U); vconv_f322f32r(pNShF + 2U * aStride, pNShF + 2U * aStride, vR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < 3U; ++r) {
            float b0 = -pMeta[r * 3U], b1 = -pMeta[r * 3U + 1U], b2 = -pMeta[r * 3U + 2U];
            if (b0 != 0.0f) vaxpy(pDF, pNShF + r * aStride, b0, vR8, 1U, 1U, 8U, 8U);
            if (b1 != 0.0f) vaxpy(pDF + aStride, pNShF + r * aStride, b1, vR8, 1U, 1U, 8U, 8U);
            if (b2 != 0.0f) vaxpy(pDF + 2U * aStride, pNShF + r * aStride, b2, vR8, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
    }
    vmul(pD2, pDF, pDF, vR8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmla(pD2, pDF + aStride, pDF + aStride, vR8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmla(pD2, pDF + 2U * aStride, pDF + 2U * aStride, vR8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    float rCutSqF = rCutSq;
    vcmpvs_lt(DUbAt<uint8_t>(pUB, kOffMask0), pD2, rCutSqF, vR8, 1U, 1U, 8U, 8U);
}

} // namespace NsDirect
} // namespace NsNeighborListPbc

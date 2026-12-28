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

namespace NsTinyFast {

template <bool kIsTiny8>
static __aicore__ inline void BuildDiffRowsRuntime(uint32_t rStart, uint32_t rCnt, bool isDualRt = false)
{
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (kIsTiny8) {
        (void)isDualRt;
        vbrcb(UbAt<uint32_t>(OFF_QI), UbAt<uint32_t>(OFF_XYZ), 1U, 8U, 3U);
        pipe_barrier(PIPE_V);
        if (rCnt < 8U) set_vector_mask(0ULL, ~0ULL >> ((8U - rCnt) << 3U));
        vsub(UbAt<float>(OFF_DHI), UbAt<float>(OFF_QI) + rStart * 8U, UbAt<float>(OFF_XYZ), 3U, 1U, 1U, 0U, 8U, 8U, 1U);
    } else {
        const uint32_t axSpan = isDualRt ? 128U : 256U, qiOff = rStart * 8U;
        const uint8_t subReps = static_cast<uint8_t>(rCnt);
        vbrcb(UbAt<uint32_t>(OFF_QI), UbAt<uint32_t>(OFF_XYZ), 1U, 8U, 6U);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vsub(UbAt<float>(OFF_DHI), UbAt<float>(OFF_QI) + qiOff, UbAt<float>(OFF_XYZ), subReps, 1U, 0U, 1U, 2U, 1U, 0U);
        vsub(UbAt<float>(OFF_DHI) + axSpan, UbAt<float>(OFF_QI) + 128U + qiOff, UbAt<float>(OFF_XYZ) + 16U, subReps, 1U, 0U, 1U, 2U, 1U, 0U);
        vsub(UbAt<float>(OFF_DHI) + 2U * axSpan, UbAt<float>(OFF_QI) + 256U + qiOff, UbAt<float>(OFF_XYZ) + 32U, subReps, 1U, 0U, 1U, 2U, 1U, 0U);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ inline void WrapFastCalcFrac(
    __ubuf__ const float* pMeta, __ubuf__ float* pX, __ubuf__ float* pF,
    uint32_t xyzStride, bool useOrtho)
{
    NsNeighborListPbc::NsMicro::WrapMicroCalcFrac(pMeta, pX, pF, xyzStride, useOrtho);
}

static __aicore__ inline void WrapFastAxpyRow(
    __ubuf__ float* pX, __ubuf__ float* pSrcQ, uint32_t xyzStride, uint32_t qStride,
    float c0, float c1, float c2, bool skipZero)
{
    if (!skipZero || c0 != 0.0f) vaxpy(pX, pSrcQ, c0, 1U, 1U, 1U, 8U, 8U);
    if (!skipZero || c1 != 0.0f) vaxpy(pX + xyzStride, pSrcQ + qStride, c1, 1U, 1U, 1U, 8U, 8U);
    if (!skipZero || c2 != 0.0f) vaxpy(pX + 2U * xyzStride, pSrcQ + 2U * qStride, c2, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void WrapFastSubOrtho(
    __ubuf__ const float* pMeta, __ubuf__ float* pX, __ubuf__ float* pQ,
    __ubuf__ float* pQHi, __ubuf__ float* pQLo, uint32_t xyzStride, bool needQLo, bool vecSafeOnly)
{
    const DfPair s0 = DfSplit(pMeta[0]), s4 = DfSplit(pMeta[4]), s8 = DfSplit(pMeta[8]);
    if (vecSafeOnly) {
        WrapFastAxpyRow(pX, pQ, xyzStride, xyzStride, -s0.hi, -s4.hi, -s8.hi, false);
        if (s0.lo != 0.0f || s4.lo != 0.0f || s8.lo != 0.0f) {
            WrapFastAxpyRow(pX, pQ, xyzStride, xyzStride, -s0.lo, -s4.lo, -s8.lo, false);
        }
        return;
    }
    const uint32_t nHL = (s0.lo != 0.0f || s4.lo != 0.0f || s8.lo != 0.0f) ? 2U : 1U;
    const uint32_t nQ = needQLo ? 2U : 1U;
    #pragma clang loop unroll(disable)
    for (uint32_t hl = 0U; hl < nHL; ++hl) {
        float c0 = (hl == 0U) ? (-s0.hi) : (-s0.lo);
        float c4 = (hl == 0U) ? (-s4.hi) : (-s4.lo);
        float c8 = (hl == 0U) ? (-s8.hi) : (-s8.lo);
        #pragma clang loop unroll(disable)
        for (uint32_t qp = 0U; qp < nQ; ++qp) {
            __ubuf__ float* pSrcQ = needQLo ? ((qp == 0U) ? pQHi : pQLo) : pQ;
            WrapFastAxpyRow(pX, pSrcQ, xyzStride, xyzStride, c0, c4, c8, true);
        }
    }
}

static __aicore__ inline void WrapFastSubTri(
    __ubuf__ const float* pMeta, __ubuf__ float* pX, __ubuf__ float* pQ,
    __ubuf__ float* pQHi, __ubuf__ float* pQLo, uint32_t xyzStride, bool needQLo, bool vecSafeOnly)
{
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        const DfPair s0 = DfSplit(pMeta[r * 3U]), s1 = DfSplit(pMeta[r * 3U + 1U]), s2 = DfSplit(pMeta[r * 3U + 2U]);
        if (vecSafeOnly) {
            WrapFastAxpyRow(pX, pQ + r * xyzStride, xyzStride, 0U, -s0.hi, -s1.hi, -s2.hi, false);
            if (s0.lo != 0.0f || s1.lo != 0.0f || s2.lo != 0.0f) {
                WrapFastAxpyRow(pX, pQ + r * xyzStride, xyzStride, 0U, -s0.lo, -s1.lo, -s2.lo, false);
            }
            continue;
        }
        const uint32_t nHL = (s0.lo != 0.0f || s1.lo != 0.0f || s2.lo != 0.0f) ? 2U : 1U;
        const uint32_t nQ = needQLo ? 2U : 1U;
        #pragma clang loop unroll(disable)
        for (uint32_t hl = 0U; hl < nHL; ++hl) {
            float c0 = (hl == 0U) ? (-s0.hi) : (-s0.lo);
            float c1 = (hl == 0U) ? (-s1.hi) : (-s1.lo);
            float c2 = (hl == 0U) ? (-s2.hi) : (-s2.lo);
            #pragma clang loop unroll(disable)
            for (uint32_t qp = 0U; qp < nQ; ++qp) {
                __ubuf__ float* pSrcQ = (needQLo ? ((qp == 0U) ? pQHi : pQLo) : pQ) + r * xyzStride;
                WrapFastAxpyRow(pX, pSrcQ, xyzStride, 0U, c0, c1, c2, true);
            }
        }
    }
}

template <bool kVecSafeOnly>
static __aicore__ inline void WrapSingleBatchPass(
    __ubuf__ float* pMeta, __ubuf__ float* pX, __ubuf__ float* pF, __ubuf__ float* pQ,
    uint32_t xyzStride, uint64_t laneMask, uint64_t mask3, bool useOrtho, bool needQLo)
{
    set_vector_mask(0ULL, laneMask);
    WrapFastCalcFrac(pMeta, pX, pF, xyzStride, useOrtho);
    pipe_barrier(PIPE_V); set_vector_mask(0ULL, mask3);
    vconv_f322f32r(pQ, pF, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    if constexpr (!kVecSafeOnly) {
        if (needQLo) NsNeighborListPbc::NsMicro::WrapMicroSplitQ(pQ, pQ + 64U, pQ + 128U);
    }
    set_vector_mask(0ULL, laneMask);
    if (useOrtho) WrapFastSubOrtho(pMeta, pX, pQ, pQ + 64U, pQ + 128U, xyzStride, needQLo, kVecSafeOnly);
    else WrapFastSubTri(pMeta, pX, pQ, pQ + 64U, pQ + 128U, xyzStride, needQLo, kVecSafeOnly);
}

template <bool kIsTiny8, bool kAllowOrtho = true, bool kVecSafeOnly = false, bool kRtTiny = false>
static __aicore__ inline void WrapSingleBatchVec(
    uint32_t rStart, uint32_t rCnt, bool isOrtho, float maxFrac, bool isDualRt = false, bool isTiny8Rt = kIsTiny8)
{
    const bool t8 = kRtTiny ? isTiny8Rt : kIsTiny8;
    const uint32_t xyzStride = t8 ? 8U : 16U;
    const uint64_t laneMask = t8 ? 0xFFULL : 0xFFFFULL, mask3 = t8 ? 0xFFFFFFULL : 0xFFFFFFFFFFFFULL;
    __ubuf__ float* pMeta = UbAt<float>(OFF_BOXMETA), *pX = UbAt<float>(OFF_XYZ);
    __ubuf__ float* pF = UbAt<float>(OFF_DLO), *pQ = UbAt<float>(OFF_JLO);
    const bool vecSafe = kVecSafeOnly ? true : (maxFrac < 4096.0f);
    const uint32_t nPasses = kVecSafeOnly ? 1U : ((maxFrac >= 65536.0f) ? 2U : 1U);
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t pass = 0U; pass < nPasses; ++pass) {
        const bool needQLo = kVecSafeOnly ? false : ((!vecSafe) && (pass == 0U));
        WrapSingleBatchPass<kVecSafeOnly>(pMeta, pX, pF, pQ, xyzStride, laneMask, mask3, kAllowOrtho && isOrtho, needQLo);
        if constexpr (kVecSafeOnly) break;
    }
    if constexpr (kRtTiny) {
        if (isTiny8Rt) BuildDiffRowsRuntime<true>(rStart, rCnt, isDualRt);
        else BuildDiffRowsRuntime<false>(rStart, rCnt, isDualRt);
    } else {
        BuildDiffRowsRuntime<kIsTiny8>(rStart, rCnt, isDualRt);
    }
}

template <bool kIsTiny8, bool kRtTiny = false>
static __aicore__ inline void ApplyTriMic(uint8_t vReps8, bool isDualRt = false, bool isTiny8Rt = kIsTiny8)
{
    const bool t8 = kRtTiny ? isTiny8Rt : kIsTiny8;
    const uint32_t axSpan = t8 ? 64U : (isDualRt ? 128U : 256U);
    __ubuf__ float* pMeta = UbAt<float>(OFF_BOXMETA), *pDhiF = UbAt<float>(OFF_DHI);
    __ubuf__ float* pDloF = UbAt<float>(OFF_DLO), *pJloF = UbAt<float>(OFF_JLO);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        float m0 = pMeta[40U + r * 3U], m1 = pMeta[40U + r * 3U + 1U], m2 = pMeta[40U + r * 3U + 2U];
        if (r == 0U) {
            vmuls(pDloF, pDhiF, m0, vReps8, 1U, 1U, 8U, 8U);
            vmuls(pDloF + axSpan, pDhiF, m1, vReps8, 1U, 1U, 8U, 8U);
            vmuls(pDloF + 2U * axSpan, pDhiF, m2, vReps8, 1U, 1U, 8U, 8U);
        } else {
            vaxpy(pDloF, pDhiF + r * axSpan, m0, vReps8, 1U, 1U, 8U, 8U);
            vaxpy(pDloF + axSpan, pDhiF + r * axSpan, m1, vReps8, 1U, 1U, 8U, 8U);
            vaxpy(pDloF + 2U * axSpan, pDhiF + r * axSpan, m2, vReps8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
    if (t8) vconv_f322f32r(pJloF, pDloF, 3U, 1U, 1U, 8U, 8U);
    else {
        vconv_f322f32r(pJloF, pDloF, vReps8, 1U, 1U, 8U, 8U);
        vconv_f322f32r(pJloF + axSpan, pDloF + axSpan, vReps8, 1U, 1U, 8U, 8U);
        vconv_f322f32r(pJloF + 2U * axSpan, pDloF + 2U * axSpan, vReps8, 1U, 1U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        float a0 = -pMeta[r * 3U], a1 = -pMeta[r * 3U + 1U], a2 = -pMeta[r * 3U + 2U];
        vaxpy(pDhiF, pJloF + r * axSpan, a0, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(pDhiF + axSpan, pJloF + r * axSpan, a1, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(pDhiF + 2U * axSpan, pJloF + r * axSpan, a2, vReps8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

} // namespace NsTinyFast

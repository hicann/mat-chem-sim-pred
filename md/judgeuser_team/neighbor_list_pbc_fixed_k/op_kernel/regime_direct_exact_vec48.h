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
// Included inside namespace NsNeighborListPbc::NsDirect

template <bool kNearMode>
struct Vec48Off {
    static constexpr uint32_t kBase     = kNearMode ? kOffNearRepBase : kOffTieRepBase;
    static constexpr uint32_t kStride   = kNearMode ? kOffNearRepStride : kOffTieRepStride;
    static constexpr uint32_t kBufElems = kNearMode ? 1536U : 2112U;
    static constexpr uint32_t kDVHi     = kBase + 0U * kStride;
    static constexpr uint32_t kDVLo     = kBase + 1U * kStride;
    static constexpr uint32_t kW0       = kBase + 2U * kStride;
    static constexpr uint32_t kW1       = kBase + 3U * kStride;
    static constexpr uint32_t kW2       = kBase + 4U * kStride;
    static constexpr uint32_t kW3       = kBase + 5U * kStride;
    static constexpr uint32_t kW4       = kBase + 6U * kStride;
    static constexpr uint32_t kW5       = kBase + 7U * kStride;
    static constexpr uint32_t kD2Hi     = kBase + 8U * kStride;
    static constexpr uint32_t kD2Lo     = kNearMode ? (kD2Hi + 2560U) : (kD2Hi + 3072U);
    static constexpr uint32_t kRM0      = kD2Lo + 2560U;
    static constexpr uint32_t kRM1      = kRM0 + 256U;
    static constexpr uint32_t kRM2      = kRM0 + 512U;
};

template <bool kNearMode>
__aicore__ inline void ExactGatherTwoDiff(
    __ubuf__ uint8_t* pUB, __ubuf__ uint32_t* pIOffC, __ubuf__ uint32_t* pJOffC,
    uint32_t cLen, uint32_t nReps, bool hasXJLo)
{
    using O = Vec48Off<kNearMode>;
    const uint32_t cSpan = nReps << 6U, axBytes = cLen << 2U;
    const uint8_t r8 = static_cast<uint8_t>(nReps), r38 = static_cast<uint8_t>(nReps * 3U);
    const uint32_t baseXJ = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pUB + kOffXJ));
    const uint32_t baseXJLo = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pUB + kOffXJLo));
    __ubuf__ float* pDVHi = DUbAt<float>(pUB, O::kDVHi), *pDVLo = DUbAt<float>(pUB, O::kDVLo);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, O::kW0), *pW1 = DUbAt<float>(pUB, O::kW1);
    __ubuf__ float* pW2 = DUbAt<float>(pUB, O::kW2), *pW3 = DUbAt<float>(pUB, O::kW3);
    __ubuf__ float* pW4 = DUbAt<float>(pUB, O::kW4);
    set_vector_mask(~0ULL, ~0ULL);
    #pragma clang loop unroll(disable)
    for (uint32_t ax = 0U; ax < 3U; ++ax) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pW0 + ax * cSpan), pIOffC, baseXJ + ax * axBytes, 8U, r8);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pW1 + ax * cSpan), pJOffC, baseXJ + ax * axBytes, 8U, r8);
    }
    pipe_barrier(PIPE_V);
    vsub(pDVHi, pW0, pW1, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW2, pDVHi, pW0, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pDVHi, pW2, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pW4, pW1, pW2, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW0, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pDVLo, pW3, pW4, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    if (__builtin_expect(hasXJLo, 0)) {
        #pragma clang loop unroll(disable)
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pW0 + ax * cSpan), pIOffC, baseXJLo + ax * axBytes, 8U, r8);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pW1 + ax * cSpan), pJOffC, baseXJLo + ax * axBytes, 8U, r8);
        }
        pipe_barrier(PIPE_V);
        vsub(pW0, pW0, pW1, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(pDVLo, pDVLo, pW0, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
}

template <bool kNearMode>
__aicore__ inline void ExactInv48MulAdd(__ubuf__ uint8_t* pUB, uint32_t r, uint32_t cSpan, float ih, float il, uint8_t r8, bool& firstR)
{
    using O = Vec48Off<kNearMode>;
    const DfPair s = DfSplit(ih);
    float shi = s.hi, slo = s.lo, zeroF = 0.0f;
    __ubuf__ float* pT0 = DUbAt<float>(pUB, O::kW0), *pT1 = pT0 + cSpan, *pT2 = pT0 + 2U * cSpan;
    __ubuf__ float* pU0 = DUbAt<float>(pUB, O::kW5), *pU1 = pU0 + cSpan, *pU2 = pU0 + 2U * cSpan;
    __ubuf__ float* pD2Hi = DUbAt<float>(pUB, O::kD2Hi), *pD2Lo = DUbAt<float>(pUB, O::kD2Lo);
    __ubuf__ float* pVh = DUbAt<float>(pUB, O::kDVHi) + r * cSpan, *pVl = DUbAt<float>(pUB, O::kDVLo) + r * cSpan;
    __ubuf__ float* pVh_h = DUbAt<float>(pUB, O::kW3) + r * cSpan, *pVh_l = DUbAt<float>(pUB, O::kW4) + r * cSpan;
    vmuls(pT0, pVh, ih, r8, 1U, 1U, 8U, 8U);
    vmuls(pT1, pVh_h, shi, r8, 1U, 1U, 8U, 8U);
    vmuls(pT2, pVh_h, slo, r8, 1U, 1U, 8U, 8U);
    vmuls(pU0, pVh_l, slo, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pT1, pT1, pT0, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vaxpy(pT2, pVh_l, shi, r8, 1U, 1U, 8U, 8U);
    vaxpy(pU0, pVh, il, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pT1, pT1, pT2, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vaxpy(pU0, pVl, ih, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pT1, pT1, pU0, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    if (firstR) {
        vadds(pD2Hi, pT0, zeroF, r8, 1U, 1U, 8U, 8U);
        vadds(pD2Lo, pT1, zeroF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        firstR = false;
        return;
    }
    vadd(pU0, pD2Hi, pT0, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pD2Lo, pD2Lo, pT1, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pU1, pU0, pD2Hi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pU2, pU0, pU1, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pT2, pT0, pU1, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pU2, pD2Hi, pU2, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(pD2Hi, pU0, zeroF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pU2, pU2, pT2, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pD2Lo, pD2Lo, pU2, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

template <bool kNearMode>
__aicore__ inline void ExactComputeNInv48(
    __ubuf__ uint8_t* pUB, __ubuf__ const float* pMeta, const float* invH, __ubuf__ float* pN, uint32_t nReps)
{
    using O = Vec48Off<kNearMode>;
    const uint32_t cSpan = nReps << 6U;
    const uint8_t r8 = static_cast<uint8_t>(nReps), r38 = static_cast<uint8_t>(nReps * 3U);
    __ubuf__ float* pDVHi = DUbAt<float>(pUB, O::kDVHi), *pW3 = DUbAt<float>(pUB, O::kW3), *pW4 = DUbAt<float>(pUB, O::kW4);
    __ubuf__ float* pT0 = DUbAt<float>(pUB, O::kW0), *pT1 = pT0 + cSpan, *pT2 = pT0 + 2U * cSpan;
    __ubuf__ float* pD2Hi = DUbAt<float>(pUB, O::kD2Hi), *pD2Lo = DUbAt<float>(pUB, O::kD2Lo);
    __ubuf__ uint8_t* pRM0 = DUbAt<uint8_t>(pUB, O::kRM0), *pRM1 = DUbAt<uint8_t>(pUB, O::kRM1), *pRM2 = DUbAt<uint8_t>(pUB, O::kRM2);
    vshr(reinterpret_cast<__ubuf__ uint32_t*>(pW3), reinterpret_cast<__ubuf__ uint32_t*>(pDVHi), uint32_t(12U), r38, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vshl(reinterpret_cast<__ubuf__ uint32_t*>(pW3), reinterpret_cast<__ubuf__ uint32_t*>(pW3), uint32_t(12U), r38, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(pW4, pDVHi, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    float zeroF = 0.0f, pHalf = 0.5f, nHalf = -0.5f, pOne = 1.0f, nOne = -1.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c < 3U; ++c) {
        bool firstR = true;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < 3U; ++r) {
            float ih = invH[r * 3U + c], il = pMeta[25U + r * 3U + c];
            if (ih != 0.0f || il != 0.0f) ExactInv48MulAdd<kNearMode>(pUB, r, cSpan, ih, il, r8, firstR);
        }
        vadd(pT0, pD2Hi, pD2Lo, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vsub(pT1, pT0, pD2Hi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vsub(pD2Lo, pD2Lo, pT1, r8, 1U, 1U, 1U, 8U, 8U, 8U);
        __ubuf__ float* pNc = pN + c * cSpan;
        vconv_f322f32r(pNc, pT0, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vsub(pT0, pT0, pNc, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vcmpvs_eq(pRM0, pT0, pHalf, r8, 1U, 1U, 8U, 8U);
        vcmpvs_gt(pRM1, pD2Lo, zeroF, r8, 1U, 1U, 8U, 8U);
        vcmpvs_eq(pRM2, pT0, nHalf, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(pRM0), reinterpret_cast<__ubuf__ uint16_t*>(pRM0),
             reinterpret_cast<__ubuf__ uint16_t*>(pRM1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vcmpvs_lt(pRM1, pD2Lo, zeroF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(pRM2), reinterpret_cast<__ubuf__ uint16_t*>(pRM2),
             reinterpret_cast<__ubuf__ uint16_t*>(pRM1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vector_dup(pT1, pOne, r8, 1U, 1U, 8U, 0U);
        vector_dup(pT2, nOne, r8, 1U, 1U, 8U, 0U); pipe_barrier(PIPE_V);
        set_cmpmask(DUbAt<float>(pUB, kOffConstSel) + 16U);
        vsel(pT1, pT1, pRM0, r8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
        vsel(pT2, pT2, pRM2, r8, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
        vadd(pNc, pNc, pT1, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        vadd(pNc, pNc, pT2, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
}

template <bool kNearMode>
__aicore__ inline void ExactComputeNFast(__ubuf__ uint8_t* pUB, const float* invH, __ubuf__ float* pN, uint32_t nReps)
{
    using O = Vec48Off<kNearMode>;
    const uint32_t cSpan = nReps << 6U;
    const uint8_t r8 = static_cast<uint8_t>(nReps), r38 = static_cast<uint8_t>(nReps * 3U);
    __ubuf__ float* pDVHi = DUbAt<float>(pUB, O::kDVHi), *pW0 = DUbAt<float>(pUB, O::kW0);
    bool invInit[3] = {false, false, false};
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        __ubuf__ float* pSrc = pDVHi + r * cSpan;
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < 3U; ++c) {
            float mv = invH[r * 3U + c];
            if (mv == 0.0f) continue;
            if (!invInit[c]) { vmuls(pW0 + c * cSpan, pSrc, mv, r8, 1U, 1U, 8U, 8U); invInit[c] = true; }
            else { vaxpy(pW0 + c * cSpan, pSrc, mv, r8, 1U, 1U, 8U, 8U); }
        }
        pipe_barrier(PIPE_V);
    }
    vconv_f322f32r(pN, pW0, r38, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

template <bool kNearMode>
__aicore__ inline void ExactSubBoxFast(__ubuf__ uint8_t* pUB, const float* boxV, uint32_t nReps, bool allBoxExact)
{
    using O = Vec48Off<kNearMode>;
    const uint32_t cSpan = nReps << 6U;
    const uint8_t r8 = static_cast<uint8_t>(nReps), r38 = static_cast<uint8_t>(nReps * 3U);
    __ubuf__ float* pDVHi = DUbAt<float>(pUB, O::kDVHi), *pDVLo = DUbAt<float>(pUB, O::kDVLo);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, O::kW0), *pW1 = DUbAt<float>(pUB, O::kW1);
    __ubuf__ float* pW2 = DUbAt<float>(pUB, O::kW2), *pW3 = DUbAt<float>(pUB, O::kW3);
    __ubuf__ float* pW4 = DUbAt<float>(pUB, O::kW4), *pW5 = DUbAt<float>(pUB, O::kW5);
    bool hInit[3] = {false, false, false}, oInit[3] = {false, false, false};
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        __ubuf__ float* pNr = pW2 + r * cSpan;
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < 3U; ++c) {
            const DfPair s = allBoxExact ? DfMake(boxV[r * 3U + c], 0.0f) : DfSplit(boxV[r * 3U + c]);
            float hv = -s.hi, ov = -s.lo;
            if (hv != 0.0f) {
                if (!hInit[c]) { vmuls(pW0 + c * cSpan, pNr, hv, r8, 1U, 1U, 8U, 8U); hInit[c] = true; }
                else { vaxpy(pW0 + c * cSpan, pNr, hv, r8, 1U, 1U, 8U, 8U); }
            }
            if (!allBoxExact && ov != 0.0f) {
                if (!oInit[c]) { vmuls(pW1 + c * cSpan, pNr, ov, r8, 1U, 1U, 8U, 8U); oInit[c] = true; }
                else { vaxpy(pW1 + c * cSpan, pNr, ov, r8, 1U, 1U, 8U, 8U); }
            }
        }
        pipe_barrier(PIPE_V);
    }
    if (!allBoxExact) {
        float zeroZ = 0.0f; bool needLoZero = false;
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < 3U; ++c) {
            if (!oInit[c]) { vector_dup(pW1 + c * cSpan, zeroZ, r8, 1U, 1U, 8U, 0U); needLoZero = true; }
        }
        if (needLoZero) pipe_barrier(PIPE_V);
        vadd(pDVLo, pDVLo, pW1, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    vadd(pW2, pDVHi, pW0, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW2, pDVHi, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW2, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW5, pW0, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pDVHi, pW4, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW4, pW4, pW5, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW4, pDVLo, pW4, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pDVHi, pW2, pW4, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pDVHi, pW2, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pDVLo, pW4, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

template <bool kNearMode>
__aicore__ inline void ExactSubBoxSlow(__ubuf__ uint8_t* pUB, const float* boxV, uint32_t nReps)
{
    using O = Vec48Off<kNearMode>;
    const uint32_t cSpan = nReps << 6U, nReps3 = nReps * 3U;
    const uint8_t r8 = static_cast<uint8_t>(nReps);
    __ubuf__ float* pDVLo = DUbAt<float>(pUB, O::kDVLo), *pW0 = DUbAt<float>(pUB, O::kW0), *pW1 = DUbAt<float>(pUB, O::kW1);
    AscendC::LocalTensor<float> tDVHi(AscendC::TPosition::VECCALC, O::kDVHi, O::kBufElems);
    AscendC::LocalTensor<float> tDVLo(AscendC::TPosition::VECCALC, O::kDVLo, O::kBufElems);
    AscendC::LocalTensor<float> tW0(AscendC::TPosition::VECCALC, O::kW0, O::kBufElems);
    AscendC::LocalTensor<float> tW2(AscendC::TPosition::VECCALC, O::kW2, O::kBufElems);
    AscendC::LocalTensor<float> tW3(AscendC::TPosition::VECCALC, O::kW3, O::kBufElems);
    AscendC::LocalTensor<float> tW4(AscendC::TPosition::VECCALC, O::kW4, O::kBufElems);
    AscendC::LocalTensor<float> tW5(AscendC::TPosition::VECCALC, O::kW5, O::kBufElems);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        const DfPair s0 = DfSplit(boxV[r * 3U + 0U]);
        const DfPair s1 = DfSplit(boxV[r * 3U + 1U]);
        const DfPair s2 = DfSplit(boxV[r * 3U + 2U]);
        float h0 = -s0.hi, h1 = -s1.hi, h2 = -s2.hi, o0 = -s0.lo, o1 = -s1.lo, o2 = -s2.lo;
        __ubuf__ float* pNr = pW1 + r * cSpan;
        vmuls(pW0, pNr, h0, r8, 1U, 1U, 8U, 8U);
        vmuls(pW0 + cSpan, pNr, h1, r8, 1U, 1U, 8U, 8U);
        vmuls(pW0 + 2U * cSpan, pNr, h2, r8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        VecTwoSumAddOff(tDVHi, tDVLo, tW0, tW0, tW2, tW3, tW4, tW5, nReps3, false);
        if (o0 != 0.0f || o1 != 0.0f || o2 != 0.0f) {
            if (o0 != 0.0f) vaxpy(pDVLo, pNr, o0, r8, 1U, 1U, 8U, 8U);
            if (o1 != 0.0f) vaxpy(pDVLo + cSpan, pNr, o1, r8, 1U, 1U, 8U, 8U);
            if (o2 != 0.0f) vaxpy(pDVLo + 2U * cSpan, pNr, o2, r8, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
    }
    VecDfRenormOff(tDVHi, tDVLo, tW2, tW3, nReps3);
}

template <bool kNearMode>
__aicore__ inline void ExactSquareAndSum3(__ubuf__ uint8_t* pUB, uint32_t nReps)
{
    using O = Vec48Off<kNearMode>;
    const uint32_t cSpan = nReps << 6U;
    const uint8_t r8 = static_cast<uint8_t>(nReps), r38 = static_cast<uint8_t>(nReps * 3U);
    __ubuf__ float* pDVHi = DUbAt<float>(pUB, O::kDVHi), *pDVLo = DUbAt<float>(pUB, O::kDVLo);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, O::kW0), *pW1 = DUbAt<float>(pUB, O::kW1);
    __ubuf__ float* pW2 = DUbAt<float>(pUB, O::kW2), *pW3 = DUbAt<float>(pUB, O::kW3);
    __ubuf__ float* pW4 = DUbAt<float>(pUB, O::kW4), *pW5 = DUbAt<float>(pUB, O::kW5);
    __ubuf__ float* pD2Hi = DUbAt<float>(pUB, O::kD2Hi), *pD2Lo = DUbAt<float>(pUB, O::kD2Lo);
    vshr(reinterpret_cast<__ubuf__ uint32_t*>(pW2), reinterpret_cast<__ubuf__ uint32_t*>(pDVHi), uint32_t(12U), r38, 1U, 1U, 8U, 8U, false);
    vmul(pW0, pDVHi, pDVHi, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(pW4, pDVHi, pDVLo, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vshl(reinterpret_cast<__ubuf__ uint32_t*>(pW2), reinterpret_cast<__ubuf__ uint32_t*>(pW2), uint32_t(12U), r38, 1U, 1U, 8U, 8U);
    vadd(pW4, pW4, pW4, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pDVHi, pW2, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmul(pW1, pW2, pW2, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(pW5, pW2, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(pW4, pW3, pW3, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW1, pW1, pW0, r38, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pW5, pW5, pW5, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW1, pW1, pW5, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW1, pW1, pW4, r38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    __ubuf__ float* pA1 = pW0 + cSpan, *pA2 = pW0 + 2U * cSpan, *pL1 = pW1 + cSpan, *pL2 = pW1 + 2U * cSpan;
    vadd(pW2, pW0, pA1, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pDVLo, pW1, pL1, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW2, pW0, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pDVLo, pDVLo, pL2, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW2, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW5, pA1, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pDVHi, pW2, pA2, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW0, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW3, pDVHi, pW2, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW4, pW4, pW5, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW0, pDVHi, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW5, pA2, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pDVLo, pDVLo, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW0, pW2, pW0, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW0, pW0, pW5, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW4, pDVLo, pW0, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pD2Hi, pDVHi, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pD2Hi, pDVHi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pD2Lo, pW4, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

template <bool kNearMode>
__aicore__ inline void ExactFinishNearMask(__ubuf__ uint8_t* pUB, __ubuf__ const float* pMeta, uint8_t r8)
{
    using O = Vec48Off<kNearMode>;
    __ubuf__ float* pD2Hi = DUbAt<float>(pUB, O::kD2Hi), *pD2Lo = DUbAt<float>(pUB, O::kD2Lo);
    float rCutSqHi = pMeta[11U], rCutSqLo = pMeta[12U];
    __ubuf__ uint8_t* pRM0 = DUbAt<uint8_t>(pUB, O::kRM0), *pRM1 = DUbAt<uint8_t>(pUB, O::kRM1), *pRM2 = DUbAt<uint8_t>(pUB, O::kRM2);
    vcmpvs_lt(pRM0, pD2Hi, rCutSqHi, r8, 1U, 1U, 8U, 8U);
    vcmpvs_eq(pRM1, pD2Hi, rCutSqHi, r8, 1U, 1U, 8U, 8U);
    vcmpvs_lt(pRM2, pD2Lo, rCutSqLo, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(pRM1), reinterpret_cast<__ubuf__ uint16_t*>(pRM1),
         reinterpret_cast<__ubuf__ uint16_t*>(pRM2), 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(pRM0), reinterpret_cast<__ubuf__ uint16_t*>(pRM0),
        reinterpret_cast<__ubuf__ uint16_t*>(pRM1), 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

template <bool kNearMode>
__aicore__ inline void ExactFinishOutput(__ubuf__ uint8_t* pUB, __ubuf__ const float* pMeta, __ubuf__ float* pOutD32, uint32_t nReps)
{
    using O = Vec48Off<kNearMode>;
    const uint8_t r8 = static_cast<uint8_t>(nReps);
    if constexpr (kNearMode) { (void)pOutD32; ExactFinishNearMask<kNearMode>(pUB, pMeta, r8); return; }
    __ubuf__ float* pD2Hi = DUbAt<float>(pUB, O::kD2Hi), *pD2Lo = DUbAt<float>(pUB, O::kD2Lo);
    __ubuf__ float* pDVHi = DUbAt<float>(pUB, O::kDVHi), *pDVLo = DUbAt<float>(pUB, O::kDVLo);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, O::kW0), *pW1 = DUbAt<float>(pUB, O::kW1);
    __ubuf__ float* pW2 = DUbAt<float>(pUB, O::kW2), *pW3 = DUbAt<float>(pUB, O::kW3);
    __ubuf__ float* pW4 = DUbAt<float>(pUB, O::kW4), *pW5 = DUbAt<float>(pUB, O::kW5);
    float tinyF = 1.0e-30f, negOneF = -1.0f, twoF = 2.0f;
    vsqrt(pW4, pD2Hi, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vshr(reinterpret_cast<__ubuf__ uint32_t*>(pW2), reinterpret_cast<__ubuf__ uint32_t*>(pW4), uint32_t(12U), r8, 1U, 1U, 8U, 8U, false);
    vmul(pDVLo, pW4, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pDVHi, pW4, pW4, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vshl(reinterpret_cast<__ubuf__ uint32_t*>(pW2), reinterpret_cast<__ubuf__ uint32_t*>(pW2), uint32_t(12U), r8, 1U, 1U, 8U, 8U);
    vsub(pW0, pD2Hi, pDVLo, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vmaxs(pDVHi, pDVHi, tinyF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW4, pW2, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vrec(pD2Hi, pDVHi, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vmul(pW1, pW2, pW2, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(pW5, pW2, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(pW3, pW3, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(pDVHi, pDVHi, pD2Hi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW1, pW1, pDVLo, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(pW5, pW5, pW5, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(pW3, pD2Lo, pW3, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(pDVHi, pDVHi, negOneF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW1, pW1, pW5, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(pDVHi, pDVHi, twoF, r8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW1, pW3, pW1, r8, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(pD2Hi, pD2Hi, pDVHi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW0, pW0, pW1, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmul(pW0, pW0, pD2Hi, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pOutD32, pW4, pW0, r8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

template <bool kNearMode>
__aicore__ inline void RunVec48ExactChunk(
    __ubuf__ uint8_t* pUB, __ubuf__ float* pMeta, __ubuf__ uint32_t* pIOffC, __ubuf__ uint32_t* pJOffC,
    __ubuf__ float* pOutD32, uint32_t cLen, uint32_t nReps, bool hasXJLo,
    bool fastBoxSum, bool allBoxExact, bool useInv48 = false)
{
    using O = Vec48Off<kNearMode>;
    ExactGatherTwoDiff<kNearMode>(pUB, pIOffC, pJOffC, cLen, nReps, hasXJLo);
    const bool noWrap = (pMeta[14U] > 0.5f);
    if (__builtin_expect(!noWrap, 1)) {
        float invH[9], boxV[9];
        #pragma clang loop unroll(full)
        for (uint32_t m = 0U; m < 9U; ++m) { boxV[m] = pMeta[m]; invH[m] = pMeta[16U + m]; }
        __ubuf__ float* pN = DUbAt<float>(pUB, fastBoxSum ? O::kW2 : O::kW1);
        if (kNearMode && __builtin_expect(useInv48, 0)) {
            ExactComputeNInv48<kNearMode>(pUB, pMeta, invH, pN, nReps);
        } else {
            ExactComputeNFast<kNearMode>(pUB, invH, pN, nReps);
        }
        if (__builtin_expect(fastBoxSum, 1)) ExactSubBoxFast<kNearMode>(pUB, boxV, nReps, allBoxExact);
        else ExactSubBoxSlow<kNearMode>(pUB, boxV, nReps);
    }
    ExactSquareAndSum3<kNearMode>(pUB, nReps);
    ExactFinishOutput<kNearMode>(pUB, pMeta, pOutD32, nReps);
}

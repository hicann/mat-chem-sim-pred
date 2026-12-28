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

static __aicore__ inline bool TrySterbenzCenterTri(__ubuf__ uint8_t* pUB, uint32_t cLen, uint32_t cReps, uint32_t cReps3)
{
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta), *pXJ = DUbAt<float>(pUB, kOffXJ);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, kOffPrepW0), *pW1 = DUbAt<float>(pUB, kOffPrepW1), *pSHi = DUbAt<float>(pUB, kOffPrepSHi);
    const uint8_t cR8 = static_cast<uint8_t>(cReps), cR38 = static_cast<uint8_t>(cReps3);
    const float p0x = pXJ[0U], p0y = pXJ[cLen], p0z = pXJ[2U * cLen];
    float nx = -p0x, ny = -p0y, nz = -p0z;
    vadds(pW0, pXJ, nx, cR8, 1U, 1U, 8U, 8U);
    vadds(pW0 + cLen, pXJ + cLen, ny, cR8, 1U, 1U, 8U, 8U);
    vadds(pW0 + 2U * cLen, pXJ + 2U * cLen, nz, cR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vabs(pW1, pW0, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmax(pSHi, pW1, cR38, 1U, 1U, 8U, Order_t::VALUE_INDEX);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float maxD[3] = {0.0f, 0.0f, 0.0f};
    #pragma clang loop unroll(disable)
    for (uint32_t ax = 0U; ax < 3U; ++ax) {
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < cReps; ++r) {
            const float v = pSHi[(ax * cReps + r) << 1U];
            if (v > maxD[ax]) maxD[ax] = v;
        }
    }
    float maxAllD = (maxD[0] > maxD[1]) ? maxD[0] : maxD[1];
    if (maxD[2] > maxAllD) maxAllD = maxD[2];
    const float a0x = (p0x < 0.0f) ? (-p0x) : p0x, a0y = (p0y < 0.0f) ? (-p0y) : p0y, a0z = (p0z < 0.0f) ? (-p0z) : p0z;
    if (!((maxAllD * pMeta[13U] < 1.5f) && (maxD[0] <= 0.5f * a0x) && (maxD[1] <= 0.5f * a0y) && (maxD[2] <= 0.5f * a0z))) return false;
    float zeroF = 0.0f;
    vadds(pXJ, pW0, zeroF, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    return true;
}

static __aicore__ inline void WrapTriMulInv(__ubuf__ const float* pMeta, __ubuf__ float* pSrc, __ubuf__ float* pW0, uint32_t cLen, uint8_t cR8)
{
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        float i0 = pMeta[16U + r * 3U], i1 = pMeta[16U + r * 3U + 1U], i2 = pMeta[16U + r * 3U + 2U];
        if (r == 0U) {
            vmuls(pW0, pSrc, i0, cR8, 1U, 1U, 8U, 8U);
            vmuls(pW0 + cLen, pSrc, i1, cR8, 1U, 1U, 8U, 8U);
            vmuls(pW0 + 2U * cLen, pSrc, i2, cR8, 1U, 1U, 8U, 8U);
        } else {
            if (i0 != 0.0f) vaxpy(pW0, pSrc + r * cLen, i0, cR8, 1U, 1U, 8U, 8U);
            if (i1 != 0.0f) vaxpy(pW0 + cLen, pSrc + r * cLen, i1, cR8, 1U, 1U, 8U, 8U);
            if (i2 != 0.0f) vaxpy(pW0 + 2U * cLen, pSrc + r * cLen, i2, cR8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ inline void WrapTriFastDf(__ubuf__ uint8_t* pUB, uint32_t cLen, uint32_t cReps, uint32_t cReps3)
{
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta), *pXJ = DUbAt<float>(pUB, kOffXJ), *pXJLo = DUbAt<float>(pUB, kOffXJLo);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, kOffPrepW0), *pW1 = DUbAt<float>(pUB, kOffPrepW1), *pW2 = DUbAt<float>(pUB, kOffPrepW2);
    __ubuf__ float* pW3 = DUbAt<float>(pUB, kOffPrepW3), *pW4 = DUbAt<float>(pUB, kOffPrepW4), *pW5 = DUbAt<float>(pUB, kOffPrepW5);
    __ubuf__ float* pSHi = DUbAt<float>(pUB, kOffPrepSHi), *pSLo = DUbAt<float>(pUB, kOffPrepSLo);
    const uint8_t cR8 = static_cast<uint8_t>(cReps), cR38 = static_cast<uint8_t>(cReps3);
    WrapTriMulInv(pMeta, pXJ, pW0, cLen, cR8);
    vconv_f322f32r(pW1, pW0, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        const DfPair s0 = DfSplit(pMeta[r * 3U]), s1 = DfSplit(pMeta[r * 3U + 1U]), s2 = DfSplit(pMeta[r * 3U + 2U]);
        float h0 = s0.hi, h1 = s1.hi, h2 = s2.hi, l0 = s0.lo, l1 = s1.lo, l2 = s2.lo;
        __ubuf__ float* pQr = pW1 + r * cLen;
        if (r == 0U) {
            vmuls(pSHi, pQr, h0, cR8, 1U, 1U, 8U, 8U); vmuls(pSHi + cLen, pQr, h1, cR8, 1U, 1U, 8U, 8U); vmuls(pSHi + 2U * cLen, pQr, h2, cR8, 1U, 1U, 8U, 8U);
            vmuls(pSLo, pQr, l0, cR8, 1U, 1U, 8U, 8U); vmuls(pSLo + cLen, pQr, l1, cR8, 1U, 1U, 8U, 8U); vmuls(pSLo + 2U * cLen, pQr, l2, cR8, 1U, 1U, 8U, 8U);
        } else {
            if (h0 != 0.0f) vaxpy(pSHi, pQr, h0, cR8, 1U, 1U, 8U, 8U);
            if (h1 != 0.0f) vaxpy(pSHi + cLen, pQr, h1, cR8, 1U, 1U, 8U, 8U);
            if (h2 != 0.0f) vaxpy(pSHi + 2U * cLen, pQr, h2, cR8, 1U, 1U, 8U, 8U);
            if (l0 != 0.0f) vaxpy(pSLo, pQr, l0, cR8, 1U, 1U, 8U, 8U);
            if (l1 != 0.0f) vaxpy(pSLo + cLen, pQr, l1, cR8, 1U, 1U, 8U, 8U);
            if (l2 != 0.0f) vaxpy(pSLo + 2U * cLen, pQr, l2, cR8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
    vsub(pW0, pXJ, pSHi, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW0, pXJ, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW0, pW3, cR38, 1U, 1U, 1U, 8U, 8U, 8U); vadd(pW5, pSHi, pW3, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pXJ, pW4, cR38, 1U, 1U, 1U, 8U, 8U, 8U); vsub(pXJ, pW0, pSLo, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW2, pW4, pW5, cR38, 1U, 1U, 1U, 8U, 8U, 8U); vsub(pW3, pXJ, pW0, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pXJ, pW3, cR38, 1U, 1U, 1U, 8U, 8U, 8U); vadd(pW5, pSLo, pW3, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW0, pW4, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW4, pW4, pW5, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pXJLo, pW2, pW4, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(pW0, pXJ, pXJLo, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pW3, pW0, pXJ, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pXJLo, pXJLo, pW3, cR38, 1U, 1U, 1U, 8U, 8U, 8U);
    float zeroF = 0.0f;
    vadds(pXJ, pW0, zeroF, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    pMeta[62U] = 1.0f; pMeta[56U] = pMeta[63U] * 3.0e-7f;
}

static __aicore__ inline void WrapTriExactRow(
    __ubuf__ const float* pMeta, __ubuf__ float* pW0, __ubuf__ float* pQP, __ubuf__ float* pQLo, __ubuf__ float* pSLo,
    uint32_t r, uint32_t cLen, uint32_t cReps3, bool needQLo)
{
    AscendC::LocalTensor<float> tW0(AscendC::TPosition::VECCALC, kOffPrepW0, 768U);
    AscendC::LocalTensor<float> tW2(AscendC::TPosition::VECCALC, kOffPrepW2, 768U);
    AscendC::LocalTensor<float> tW3(AscendC::TPosition::VECCALC, kOffPrepW3, 768U);
    AscendC::LocalTensor<float> tW4(AscendC::TPosition::VECCALC, kOffPrepW4, 768U);
    AscendC::LocalTensor<float> tW5(AscendC::TPosition::VECCALC, kOffPrepW5, 768U);
    AscendC::LocalTensor<float> tSHi(AscendC::TPosition::VECCALC, kOffPrepSHi, 768U);
    AscendC::LocalTensor<float> tSLo(AscendC::TPosition::VECCALC, kOffPrepSLo, 768U);
    const uint8_t cR8 = static_cast<uint8_t>(cLen >> 6U);
    const DfPair s0 = DfSplit(pMeta[r * 3U]), s1 = DfSplit(pMeta[r * 3U + 1U]), s2 = DfSplit(pMeta[r * 3U + 2U]);
    float h0 = -s0.hi, h1 = -s1.hi, h2 = -s2.hi, l0 = -s0.lo, l1 = -s1.lo, l2 = -s2.lo;
    vmuls(pW0, pQP + r * cLen, h0, cR8, 1U, 1U, 8U, 8U);
    vmuls(pW0 + cLen, pQP + r * cLen, h1, cR8, 1U, 1U, 8U, 8U);
    vmuls(pW0 + 2U * cLen, pQP + r * cLen, h2, cR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    VecTwoSumAddOff(tSHi, tSLo, tW0, tW0, tW2, tW3, tW4, tW5, cReps3, false);
    if (s0.lo != 0.0f || s1.lo != 0.0f || s2.lo != 0.0f) {
        vmuls(pW0, pQP + r * cLen, l0, cR8, 1U, 1U, 8U, 8U);
        vmuls(pW0 + cLen, pQP + r * cLen, l1, cR8, 1U, 1U, 8U, 8U);
        vmuls(pW0 + 2U * cLen, pQP + r * cLen, l2, cR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        VecTwoSumAddOff(tSHi, tSLo, tW0, tW0, tW2, tW3, tW4, tW5, cReps3, false);
    }
    if (!needQLo) return;
    vmuls(pW0, pQLo + r * cLen, h0, cR8, 1U, 1U, 8U, 8U);
    vmuls(pW0 + cLen, pQLo + r * cLen, h1, cR8, 1U, 1U, 8U, 8U);
    vmuls(pW0 + 2U * cLen, pQLo + r * cLen, h2, cR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    VecTwoSumAddOff(tSHi, tSLo, tW0, tW0, tW2, tW3, tW4, tW5, cReps3, false);
    if (s0.lo != 0.0f) vaxpy(pSLo, pQLo + r * cLen, l0, cR8, 1U, 1U, 8U, 8U);
    if (s1.lo != 0.0f) vaxpy(pSLo + cLen, pQLo + r * cLen, l1, cR8, 1U, 1U, 8U, 8U);
    if (s2.lo != 0.0f) vaxpy(pSLo + 2U * cLen, pQLo + r * cLen, l2, cR8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((noinline)) void WrapTriclinicFastOrExactCold(
    uint32_t cLen, uint32_t cReps, uint32_t cReps3, float maxFrac, float maxPos)
{
    (void)maxPos;
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    if (__builtin_expect(TrySterbenzCenterTri(pUB, cLen, cReps, cReps3), 1)) return;
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta);
    if (__builtin_expect(maxFrac < 64.0f && pMeta[63U] <= 16.0f * pMeta[57U], 1)) { WrapTriFastDf(pUB, cLen, cReps, cReps3); return; }
    __ubuf__ float* pXJ = DUbAt<float>(pUB, kOffXJ), *pXJLo = DUbAt<float>(pUB, kOffXJLo);
    __ubuf__ float* pW0 = DUbAt<float>(pUB, kOffPrepW0), *pW1 = DUbAt<float>(pUB, kOffPrepW1);
    __ubuf__ float* pSHi = DUbAt<float>(pUB, kOffPrepSHi), *pSLo = DUbAt<float>(pUB, kOffPrepSLo);
    __ubuf__ float* pQHi = DUbAt<float>(pUB, kOffPrepQHi), *pQLo = DUbAt<float>(pUB, kOffPrepQLo);
    const uint8_t cR8 = static_cast<uint8_t>(cReps), cR38 = static_cast<uint8_t>(cReps3);
    float zeroF = 0.0f;
    vadds(pSHi, pXJ, zeroF, cR38, 1U, 1U, 8U, 8U); vector_dup(pSLo, zeroF, cR38, 1U, 1U, 8U, 0U); pipe_barrier(PIPE_V);
    AscendC::LocalTensor<float> tSHi(AscendC::TPosition::VECCALC, kOffPrepSHi, 768U), tSLo(AscendC::TPosition::VECCALC, kOffPrepSLo, 768U);
    AscendC::LocalTensor<float> tW2(AscendC::TPosition::VECCALC, kOffPrepW2, 768U), tW3(AscendC::TPosition::VECCALC, kOffPrepW3, 768U);
    #pragma clang loop unroll(disable)
    for (uint32_t pass = 0U, nP = (maxFrac >= 65536.0f) ? 2U : 1U; pass < nP; ++pass) {
        WrapTriMulInv(pMeta, pSHi, pW0, cLen, cR8);
        vconv_f322f32r(pW1, pW0, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        const bool needQLo = (pass == 0U) && (maxFrac >= 4096.0f);
        if (needQLo) {
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(pQHi), reinterpret_cast<__ubuf__ uint32_t*>(pW1), 12U, cR38, 1U, 1U, 8U, 8U, false); pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(pQHi), reinterpret_cast<__ubuf__ uint32_t*>(pQHi), 12U, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
            vsub(pQLo, pW1, pQHi, cR38, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        }
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < 3U; ++r) WrapTriExactRow(pMeta, pW0, needQLo ? pQHi : pW1, pQLo, pSLo, r, cLen, cReps3, needQLo);
        VecDfRenormOff(tSHi, tSLo, tW2, tW3, cReps3);
    }
    vadds(pXJ, pSHi, zeroF, cR38, 1U, 1U, 8U, 8U); vadds(pXJLo, pSLo, zeroF, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    pMeta[62U] = 1.0f; pMeta[56U] = pMeta[63U] * 1.2e-7f;
}

static __aicore__ inline float AbsF32D(float v) { return (v < 0.0f) ? (-v) : v; }

static __aicore__ inline void UpdateTriAxisStats(
    __ubuf__ const float* pMeta, __ubuf__ const float* pMin0, const float* p0,
    uint32_t cReps, uint32_t ax, bool& sterbenzOk, bool& noWrap,
    float& maxAbsDf0, float& maxAbsD0, float& maxFrac, float& maxPos)
{
    __ubuf__ const float* pMax0 = pMin0 + 64U, *pMin1 = pMin0 + 128U, *pMax1 = pMin0 + 192U;
    float mnD = pMin0[(ax * cReps) << 1U], mxD = pMax0[(ax * cReps) << 1U];
    float mnF = pMin1[(ax * cReps) << 1U], mxF = pMax1[(ax * cReps) << 1U];
    #pragma clang loop unroll(disable)
    for (uint32_t r = 1U; r < cReps; ++r) {
        const uint32_t i = (ax * cReps + r) << 1U;
        if (pMin0[i] < mnD) mnD = pMin0[i]; if (pMax0[i] > mxD) mxD = pMax0[i];
        if (pMin1[i] < mnF) mnF = pMin1[i]; if (pMax1[i] > mxF) mxF = pMax1[i];
    }
    const float mad = (AbsF32D(mnD) > AbsF32D(mxD)) ? AbsF32D(mnD) : AbsF32D(mxD);
    if (mad > maxAbsD0) maxAbsD0 = mad;
    if (AbsF32D(p0[ax]) > 0.0f && mad > 0.5f * AbsF32D(p0[ax])) sterbenzOk = false;
    const float px0 = AbsF32D(p0[ax] + mnD), px1 = AbsF32D(p0[ax] + mxD);
    if (px0 > maxPos) maxPos = px0; if (px1 > maxPos) maxPos = px1;
    if ((mxF - mnF) >= 0.490f) noWrap = false;
    const float af0 = AbsF32D(mnF), af1 = AbsF32D(mxF);
    if (af0 > maxAbsDf0) maxAbsDf0 = af0; if (af1 > maxAbsDf0) maxAbsDf0 = af1;
    const float f0c = p0[0] * pMeta[16U + ax] + p0[1] * pMeta[19U + ax] + p0[2] * pMeta[22U + ax];
    const float fl0 = AbsF32D(f0c + mnF), fl1 = AbsF32D(f0c + mxF);
    if (fl0 > maxFrac) maxFrac = fl0; if (fl1 > maxFrac) maxFrac = fl1;
}

static __aicore__ inline void ComputeTriSpanStats(
    __ubuf__ const float* pMeta, __ubuf__ const float* pMin0, const float* p0, uint32_t cReps,
    bool& sterbenzOk, bool& noWrap, float& maxAbsDf0, float& maxAbsD0, float& maxFrac, float& maxPos)
{
    sterbenzOk = true; noWrap = (pMeta[63U] * pMeta[13U] < 100.0f);
    maxAbsDf0 = 0.0f; maxAbsD0 = 0.0f; maxFrac = 0.0f; maxPos = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t ax = 0U; ax < 3U; ++ax) {
        UpdateTriAxisStats(pMeta, pMin0, p0, cReps, ax, sterbenzOk, noWrap, maxAbsDf0, maxAbsD0, maxFrac, maxPos);
    }
}

static __aicore__ __attribute__((noinline)) void PrepareBatchTriCold(__ubuf__ uint8_t* pUB, uint32_t cLen, float rCut)
{
    const uint32_t cReps = cLen >> 6U, cReps3 = cReps * 3U;
    const uint8_t cR8 = static_cast<uint8_t>(cReps), cR38 = static_cast<uint8_t>(cReps3);
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta), *pPosChunk = DUbAt<float>(pUB, kOffPosChunk);
    __ubuf__ float* pXJF = DUbAt<float>(pUB, kOffXJ), *pTW0 = DUbAt<float>(pUB, kOffPrepW0);
    __ubuf__ float* pTW1 = DUbAt<float>(pUB, kOffPrepW1), *pMin0 = DUbAt<float>(pUB, kOffPrepW2);
    const float p0[3] = { pPosChunk[0U], pPosChunk[1U], pPosChunk[2U] };
    float np0x = -p0[0], np0y = -p0[1], np0z = -p0[2], zeroF = 0.0f;
    set_vector_mask(~0ULL, ~0ULL);
    vadds(pTW0, pXJF, np0x, cR8, 1U, 1U, 8U, 8U);
    vadds(pTW0 + cLen, pXJF + cLen, np0y, cR8, 1U, 1U, 8U, 8U);
    vadds(pTW0 + 2U * cLen, pXJF + 2U * cLen, np0z, cR8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmin(pMin0, pTW0, cR38, 1U, 1U, 8U, Order_t::VALUE_INDEX);
    vcmax(pMin0 + 64U, pTW0, cR38, 1U, 1U, 8U, Order_t::VALUE_INDEX);
    ComputeBoxInvDirect(pMeta, rCut);
    WrapTriMulInv(pMeta, pTW0, pTW1, cLen, cR8);
    vcmin(pMin0 + 128U, pTW1, cR38, 1U, 1U, 8U, Order_t::VALUE_INDEX);
    vcmax(pMin0 + 192U, pTW1, cR38, 1U, 1U, 8U, Order_t::VALUE_INDEX);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    bool sterbenzOk = true, noWrap = false;
    float maxAbsDf0 = 0.0f, maxAbsD0 = 0.0f, maxFrac = 0.0f, maxPos = 0.0f;
    ComputeTriSpanStats(pMeta, pMin0, p0, cReps, sterbenzOk, noWrap, maxAbsDf0, maxAbsD0, maxFrac, maxPos);
    if (noWrap) {
        pMeta[14U] = 1.0f; pMeta[55U] = sterbenzOk ? maxAbsD0 : maxPos;
        if (sterbenzOk) { vadds(pXJF, pTW0, zeroF, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V); }
        return;
    }
    pMeta[55U] = pMeta[63U];
    if (maxFrac >= 1.5f) {
        if (sterbenzOk && maxAbsDf0 < 1.5f) {
            vadds(pXJF, pTW0, zeroF, cR38, 1U, 1U, 8U, 8U);
            if (cLen == 64U) vadds(DUbAt<float>(pUB, kOffFJ64), pTW1, zeroF, cR38, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
        } else {
            WrapTriclinicFastOrExactCold(cLen, cReps, cReps3, maxFrac, maxPos);
            if (cLen == 64U) WrapTriMulInv(pMeta, pXJF, DUbAt<float>(pUB, kOffFJ64), cLen, cR8);
        }
    } else if (cLen == 64U) { vadds(DUbAt<float>(pUB, kOffFJ64), pTW1, zeroF, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V); }
}

template <uint32_t kCLen>
__aicore__ inline void PrepareBatchDirect(
    __ubuf__ uint8_t* pUB, bool firstBatch, GM_ADDR posAddr, GM_ADDR boxAddr, uint32_t N, float rCut, uint32_t bCur)
{
    constexpr uint32_t cReps = kCLen >> 6U, cReps3 = cReps * 3U;
    constexpr uint8_t cR8 = static_cast<uint8_t>(cReps), cR38 = static_cast<uint8_t>(cReps3);
    __ubuf__ float* pMeta = DUbAt<float>(pUB, kOffBoxMeta), *pPosChunk = DUbAt<float>(pUB, kOffPosChunk);
    if (!firstBatch) pipe_barrier(PIPE_ALL);
    copy_gm_to_ubuf_align_b32(pMeta, reinterpret_cast<__gm__ float*>(boxAddr) + bCur * 9U, 0, 1, 36U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if ((N & 7U) == 0U) copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pPosChunk), reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(posAddr) + bCur * N * 3U), 0, 1, static_cast<uint16_t>((N * 3U) >> 3U), 0, 0);
    else copy_gm_to_ubuf_align_b32(pPosChunk, reinterpret_cast<__gm__ float*>(posAddr) + bCur * N * 3U, 0, 1, N * 12U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    if (firstBatch) InitDirectStaticTables<kCLen>(pUB, N);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (firstBatch) wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ const uint32_t* pMetaU = reinterpret_cast<__ubuf__ const uint32_t*>(pMeta);
    const bool isOrthoFast = (((pMetaU[1] | pMetaU[2] | pMetaU[3] | pMetaU[5] | pMetaU[6] | pMetaU[7]) & 0x7FFFFFFFU) == 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    const uint32_t posBaseB = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pPosChunk));
    __ubuf__ uint32_t* pXJU = DUbAt<uint32_t>(pUB, kOffXJ), *pOffU = DUbAt<uint32_t>(pUB, kOffGatherX);
    set_vector_mask(~0ULL, ~0ULL);
    vgather(pXJU, pOffU, posBaseB, 8U, cR8); vgather(pXJU + kCLen, pOffU, posBaseB + 4U, 8U, cR8); vgather(pXJU + 2U * kCLen, pOffU, posBaseB + 8U, 8U, cR8);
    pipe_barrier(PIPE_V);
    if (!isOrthoFast) { PrepareBatchTriCold(pUB, kCLen, rCut); return; }
    ComputeBoxInvDirect(pMeta, rCut);
    __ubuf__ float* pXJF = DUbAt<float>(pUB, kOffXJ), *pTW0 = DUbAt<float>(pUB, kOffPrepW0);
    float i0F = pMeta[16U], i4F = pMeta[20U], i8F = pMeta[24U];
    vmuls(pTW0, pXJF, i0F, cR8, 1U, 1U, 8U, 8U); vmuls(pTW0 + kCLen, pXJF + kCLen, i4F, cR8, 1U, 1U, 8U, 8U); vmuls(pTW0 + 2U * kCLen, pXJF + 2U * kCLen, i8F, cR8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V); vconv_f322f32f(pTW0, pTW0, cR38, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    const DfPair sl0 = DfSplit(pMeta[0U]), sl1 = DfSplit(pMeta[4U]), sl2 = DfSplit(pMeta[8U]);
    float nh0 = -sl0.hi, nh1 = -sl1.hi, nh2 = -sl2.hi;
    vaxpy(pXJF, pTW0, nh0, cR8, 1U, 1U, 8U, 8U); vaxpy(pXJF + kCLen, pTW0 + kCLen, nh1, cR8, 1U, 1U, 8U, 8U); vaxpy(pXJF + 2U * kCLen, pTW0 + 2U * kCLen, nh2, cR8, 1U, 1U, 8U, 8U);
    if (sl0.lo != 0.0f || sl1.lo != 0.0f || sl2.lo != 0.0f) {
        pipe_barrier(PIPE_V);
        if (sl0.lo != 0.0f) { float nl0 = -sl0.lo; vaxpy(pXJF, pTW0, nl0, cR8, 1U, 1U, 8U, 8U); }
        if (sl1.lo != 0.0f) { float nl1 = -sl1.lo; vaxpy(pXJF + kCLen, pTW0 + kCLen, nl1, cR8, 1U, 1U, 8U, 8U); }
        if (sl2.lo != 0.0f) { float nl2 = -sl2.lo; vaxpy(pXJF + 2U * kCLen, pTW0 + 2U * kCLen, nl2, cR8, 1U, 1U, 8U, 8U); }
    }
    pipe_barrier(PIPE_V);
}

} // namespace NsDirect
} // namespace NsNeighborListPbc

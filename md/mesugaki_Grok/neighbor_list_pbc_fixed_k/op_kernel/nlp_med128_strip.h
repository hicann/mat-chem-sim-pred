/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace neighbor_v5 {

struct Med128BatchState {
    FastBox fb;
    GM_ADDR idxGm;
    GM_ADDR distGm;
    GM_ADDR numGm;
    int64_t bufBaseG;
    int32_t b;
    int32_t N;
    int32_t K;
    int32_t nPad;
    int32_t maxOutAtoms;
    int32_t qBatchMax;
    int32_t maxQAll;
    int32_t bufCnt;
    float epsCut2;
    float epsTie;
    float halfThresh;
    float halfBand48;
    uint64_t validLo;
    uint64_t validHi;
    uint8_t nReps;
    bool vecPackK;
    bool w7Init;
    bool extremeMed;
    bool didPreWrap48;
    bool didFastWrap;
    bool checkedFastWrap;
    bool hugeWrap;
};

static __aicore__ __attribute__((always_inline)) inline void Med128InitStaticTables(int32_t nPad)
{
    using namespace med128_ub;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(M_EVEN), 0x55555555, 3, 1, 1, 8, 8);
    vector_dup(UbI32(M_ODD), static_cast<int32_t>(0xAAAAAAAAu), 3, 1, 1, 8, 8);
    vector_dup(UbF32(POSINF), PosInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbF32(NEGINF), NegInfF(), 1, 1, 1, 8, 8);
    vector_dup(UbI32(NEG1), -1, 1, 1, 1, 8, 8);
    vector_dup(UbU32(SHIFT1 + 32u), 0xFFFFFFFFu, 1, 1, 1, 8, 8);
    vector_dup(UbU32(SHIFT1 + 256u), 0xFFFFFFFFu, 1, 1, 1, 8, 8);
    __ubuf__ uint64_t* pSh = UbU64(SHIFT1);
    pSh[0] = 0xFFFFFFFFFFFFFFFEULL;
    for (int32_t k = 1; k < 4; ++k) pSh[k] = 0xFFFFFFFFFFFFFFFFULL;
    __ubuf__ uint64_t* pm0 = UbU64(M0);
    __ubuf__ uint64_t* pm1 = UbU64(M1);
    __ubuf__ uint64_t* pm2 = UbU64(M2);
    constexpr uint64_t S3A = 0x9249249249249249ULL;
    constexpr uint64_t S3B = 0x4924924924924924ULL;
    constexpr uint64_t S3C = 0x2492492492492492ULL;
#pragma clang loop unroll(disable)
    for (int32_t j = 0; j < 2; ++j) {
        int32_t o = j * 3;
        pm0[o + 0] = S3A; pm0[o + 1] = S3B; pm0[o + 2] = S3C;
        pm1[o + 0] = S3C; pm1[o + 1] = S3A; pm1[o + 2] = S3B;
        pm2[o + 0] = S3B; pm2[o + 1] = S3C; pm2[o + 2] = S3A;
    }
    __ubuf__ int32_t* pi32 = UbI32(IDX_I32);
#pragma clang loop unroll(disable)
    for (int32_t i = 0; i < 16; ++i) pi32[i] = i;
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(UbI32(IDX_I32 + 64u), UbI32(IDX_I32), 16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(UbI32(IDX_I32 + 128u), UbI32(IDX_I32), 32, 1, 1, 1, 8, 8);
    ResetMaskAll();
    if (nPad == 128) {
        pipe_barrier(PIPE_V);
        vadds(UbI32(IDX_I32 + 256u), UbI32(IDX_I32), 64, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Med128PrepBatchPosOrtho(
    const FastBox& fb, uint8_t nReps)
{
    using namespace med128_ub;
    uint32_t pH[3] = {PXH, PYH, PZH};
    uint32_t pL[3] = {PXL, PYL, PZL};
    uint32_t rA[3] = {RF_A0, RF_A1, RF_A2};
    float invD[3] = {fb.inv[0], fb.inv[4], fb.inv[8]};
    float boxD[3] = {fb.L[0], fb.L[4], fb.L[8]};
#pragma clang loop unroll(disable)
    for (int32_t a = 0; a < 3; ++a) {
        float lh, ll;
        Split12F(-boxD[a], lh, ll);
        vmuls(UbF32(rA[a]), UbF32(pH[a]), invD[a] * 0.5f, nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f32r(UbF32(rA[a]), UbF32(rA[a]), nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(UbF32(rA[a]), UbF32(rA[a]), 2.0f, nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(UbF32(pH[a]), UbF32(rA[a]), lh, nReps, 1, 1, 8, 8);
        vabs(UbF32(pL[a]), UbF32(rA[a]), nReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (ll != 0.0f) {
            vaxpy(UbF32(pH[a]), UbF32(rA[a]), ll, nReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    vmax(UbF32(PXL), UbF32(PXL), UbF32(PYL), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(PXL), UbF32(PXL), UbF32(PZL), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8(CMP_SCR), UbF32(PXL), 0.5f, nReps, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void Med128PrepBatchPosTric(
    Med128BatchState& st)
{
    using namespace med128_ub;
    uint8_t nReps = st.nReps;
    const FastBox& fb = st.fb;
    ComputeTricFracPipeV(fb, PXH, PYH, PZH, UH0, UH1, UH2, nReps);
    vabs(UbF32(PXL), UbF32(UH0), nReps, 1, 1, 8, 8);
    vabs(UbF32(PYL), UbF32(UH1), nReps, 1, 1, 8, 8);
    vabs(UbF32(PZL), UbF32(UH2), nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(PXL), UbF32(PXL), UbF32(PYL), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(PXL), UbF32(PXL), UbF32(PZL), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8(CMP_SCR), UbF32(PXL), 0.95f, nReps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint64_t uOob = UbU64(CMP_SCR)[0];
    if ((st.nPad >> 6) > 1) uOob |= UbU64(CMP_SCR)[1];
    if (uOob != 0ULL) {
        Med128FastPreWrapTric(fb, nReps);
    } else {
        st.didFastWrap = false;
        st.checkedFastWrap = true;
    }
}

static __aicore__ __attribute__((always_inline)) inline void Med128PrepBatch(
    Med128BatchState& st, float rc)
{
    using namespace med128_ub;
    InitFastBox<true>(st.fb, UbF32(BOX), rc);
    ZeroPadAndDeinterleavePos3(RAW_POS, PXH, PYH, PZH, M0, M1, M2, st.N, st.nPad, st.nReps);
    st.didPreWrap48 = false;
    st.didFastWrap = false;
    st.checkedFastWrap = false;
    st.halfBand48 = 1e-5f;
    st.hugeWrap = false;
    st.extremeMed = (st.fb.condEst > 128.0f);
    float capL = (st.fb.maxL > 128.0f) ? 128.0f : st.fb.maxL;
    float condT = (st.fb.condEst > 2.0f) ? (st.fb.condEst * 0.5f) : 1.0f;
    if (condT > 8.0f) condT = 8.0f;
    float errD = st.fb.isOrtho ? (rc * 5e-6f + capL * 5e-7f + 2e-6f)
                               : (rc * 5e-5f + st.fb.maxL * (st.fb.isNearOrtho ? 1.5e-6f : (2.5e-6f * condT)) + 1e-5f);
    st.epsCut2 = 2.0f * rc * errD + errD * errD;
    st.epsTie = st.fb.isOrtho ? (rc * 1.5e-6f + capL * 1.5e-7f + 1.5e-6f)
                              : (st.fb.isNearOrtho ? (rc * 3e-6f + st.fb.maxL * 3.0e-7f + 2e-6f)
                                                   : (rc * 4e-6f + st.fb.maxL * (6.0e-7f * condT) + 3e-6f));
    float halfBand = st.fb.condEst * 4e-6f + 2e-5f;
    if (halfBand > 0.005f) halfBand = 0.005f;
    st.halfThresh = 0.5f - halfBand;
    if (st.extremeMed) {
        Med128DoExtremePreWrap(st.fb, st.N, st.nReps, st.halfBand48, st.hugeWrap);
        st.didPreWrap48 = true; st.didFastWrap = true; st.checkedFastWrap = true;
    } else if (st.fb.isOrtho) {
        Med128PrepBatchPosOrtho(st.fb, st.nReps);
    } else {
        Med128PrepBatchPosTric(st);
    }
    Med128BrcbPosAndU(st.fb.isOrtho, st.nPad);
    vector_dup(UbU32(CMP_PTR), CMP_SURV, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(CMP_PTR));
}

static __aicore__ __attribute__((always_inline)) inline void Med128BuildStripNotSelfAndDiff(
    const Med128BatchState& st, int32_t iBase, int32_t qb, uint8_t mU16Reps)
{
    using namespace med128_ub;
    int32_t wordsPerRow64 = st.nPad >> 6;
    __ubuf__ uint64_t* pNS = UbU64(CMP_NOTSELF);
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < qb; ++q) {
        int32_t ai = iBase + q;
        if (wordsPerRow64 == 1) {
            pNS[q] = st.validLo & ~(1ULL << ai);
        } else {
            uint64_t m0 = st.validLo, m1 = st.validHi;
            if (ai < 64) m0 &= ~(1ULL << ai);
            else m1 &= ~(1ULL << (ai - 64));
            pNS[q * 2 + 0] = m0;
            pNS[q * 2 + 1] = m1;
        }
    }
    int32_t zeroEnd = static_cast<int32_t>(mU16Reps) * 32;
#pragma clang loop unroll(disable)
    for (int32_t w = qb * wordsPerRow64; w < zeroEnd; ++w) pNS[w] = 0ULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    set_mask_norm();
    ResetMaskAll();
    uint32_t bOff = static_cast<uint32_t>(iBase) * 32u;
    uint8_t qRep = static_cast<uint8_t>(qb);
    uint8_t dstStepV = static_cast<uint8_t>(st.nPad >> 3);
#pragma clang loop unroll(disable)
    for (uint32_t half = 0u; half < static_cast<uint32_t>(st.nPad >> 6); ++half) {
        uint32_t hOff = half * 256u;
        vsub(UbF32(W0 + hOff), UbF32(NPXH + bOff), UbF32(PXH + hOff), qRep, 1, 0, 1, dstStepV, 1, 0);
        vsub(UbF32(W1 + hOff), UbF32(NPYH + bOff), UbF32(PYH + hOff), qRep, 1, 0, 1, dstStepV, 1, 0);
        vsub(UbF32(W2 + hOff), UbF32(NPZH + bOff), UbF32(PZH + hOff), qRep, 1, 0, 1, dstStepV, 1, 0);
        if (!st.fb.isOrtho) {
            vsub(UbF32(W3 + hOff), UbF32(NUH0 + bOff), UbF32(UH0 + hOff), qRep, 1, 0, 1, dstStepV, 1, 0);
            vsub(UbF32(W4 + hOff), UbF32(NUH1 + bOff), UbF32(UH1 + hOff), qRep, 1, 0, 1, dstStepV, 1, 0);
            vsub(UbF32(W5 + hOff), UbF32(NUH2 + bOff), UbF32(UH2 + hOff), qRep, 1, 0, 1, dstStepV, 1, 0);
        }
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Med128EvalStripPbcAndMasks(
    const Med128BatchState& st, uint8_t totReps, uint8_t mU16Reps)
{
    using namespace med128_ub;
    const FastBox& fb = st.fb;
    vector_dup(UbU32(CMP_HALF), 0u, mU16Reps, 1, 1, 8, 8);
    if (fb.isOrtho) {
        vmuls(UbF32(W3), UbF32(W0), static_cast<float>(fb.inv[0]), totReps, 1, 1, 8, 8);
        vmuls(UbF32(W4), UbF32(W1), static_cast<float>(fb.inv[4]), totReps, 1, 1, 8, 8);
        vmuls(UbF32(W5), UbF32(W2), static_cast<float>(fb.inv[8]), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f32r(UbF32(W3), UbF32(W3), totReps, 1, 1, 8, 8);
        vconv_f322f32r(UbF32(W4), UbF32(W4), totReps, 1, 1, 8, 8);
        vconv_f322f32r(UbF32(W5), UbF32(W5), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(UbF32(W0), UbF32(W3), -fb.L[0], totReps, 1, 1, 8, 8);
        vaxpy(UbF32(W1), UbF32(W4), -fb.L[4], totReps, 1, 1, 8, 8);
        vaxpy(UbF32(W2), UbF32(W5), -fb.L[8], totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (!fb.anyNeedHalf) {
        vconv_f322f32r(UbF32(W3), UbF32(W3), totReps, 1, 1, 8, 8);
        vconv_f322f32r(UbF32(W4), UbF32(W4), totReps, 1, 1, 8, 8);
        vconv_f322f32r(UbF32(W5), UbF32(W5), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        uint32_t kw[3] = {W3, W4, W5};
#pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 3; ++r) {
            float l0 = fb.L[r * 3 + 0], l1 = fb.L[r * 3 + 1], l2 = fb.L[r * 3 + 2];
            if (l0 != 0.0f) vaxpy(UbF32(W0), UbF32(kw[r]), -l0, totReps, 1, 1, 8, 8);
            if (l1 != 0.0f) vaxpy(UbF32(W1), UbF32(kw[r]), -l1, totReps, 1, 1, 8, 8);
            if (l2 != 0.0f) vaxpy(UbF32(W2), UbF32(kw[r]), -l2, totReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    } else {
        Med128TricHalfPass(fb, totReps, mU16Reps, st.halfThresh);
    }
    vmul(UbF32(W6), UbF32(W0), UbF32(W0), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(W6), UbF32(W1), UbF32(W1), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(W6), UbF32(W2), UbF32(W2), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (fb.maxL > 128.0f) Med128BigBoxHalfCheck(fb.rcGuard2, totReps, mU16Reps, (!fb.isOrtho && fb.anyNeedHalf));
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
}

}  // namespace neighbor_v5

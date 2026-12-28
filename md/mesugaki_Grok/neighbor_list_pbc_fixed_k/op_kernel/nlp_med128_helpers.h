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

__attribute__((noinline)) __aicore__ inline void Med128TricHalfPass(
    const FastBox& fb, uint8_t totReps, uint8_t mU16Reps, float halfThresh)
{
    using namespace med128_ub;
    uint32_t dfB[3] = {W3, W4, W5};
    for (int32_t r = 0; r < 3; ++r) {
        vconv_f322f32r(UbF32(W6), UbF32(dfB[r]), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (fb.L[r * 3 + 0] != 0.0f) vaxpy(UbF32(W0), UbF32(W6), -fb.L[r * 3 + 0], totReps, 1, 1, 8, 8);
        if (fb.L[r * 3 + 1] != 0.0f) vaxpy(UbF32(W1), UbF32(W6), -fb.L[r * 3 + 1], totReps, 1, 1, 8, 8);
        if (fb.L[r * 3 + 2] != 0.0f) vaxpy(UbF32(W2), UbF32(W6), -fb.L[r * 3 + 2], totReps, 1, 1, 8, 8);
        if (fb.needHalf[r]) {
            vsub(UbF32(dfB[r]), UbF32(dfB[r]), UbF32(W6), totReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vabs(UbF32(dfB[r]), UbF32(dfB[r]), totReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vcmpvs_gt(UbU8(CMP2), UbF32(dfB[r]), halfThresh, totReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vor(UbU16(CMP_HALF), UbU16(CMP_HALF), UbU16(CMP2), mU16Reps, 1, 1, 1, 8, 8, 8);
        }
        if (fb.maxL > 128.0f) vabs(UbF32(dfB[r]), UbF32(W6), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline void Med128OrthoSort(
    float epsTie, int32_t nPad, int32_t qb, uint8_t totReps, uint8_t mU16Reps)
{
    using namespace med128_ub;
    vmuls(UbF32(NEGD), UbF32(W6), -1.0f, totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32(NEGD), UbF32(NEGD), UbF32(NEGINF), totReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(S_IDX), UbF32(W7), UbF32(NEG1), totReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT_A), UbF32(NEGD), UbU32(S_IDX), qb * (nPad >> 5));
    pipe_barrier(PIPE_V);
    MrgSortStride64Or128(SORT_A, SORT_B, qb, nPad);
    Med128UnpackAndDetectTies(SORT_B, W0, W1, W2, qb * nPad, totReps, mU16Reps, true, epsTie);
}

static __aicore__ __attribute__((always_inline)) inline void Med128PreSortFixWord(
    FastBox& fb, float xi, float yi, float zi, int32_t q, int32_t nPad, int32_t w, uint32_t gm)
{
    using namespace med128_ub;
    const __ubuf__ float* pRaw = UbF32(RAW_POS);
    __ubuf__ float* pD2 = UbF32(W6);
    __ubuf__ uint32_t* pSurv = UbU32(CMP_SURV);
    int32_t nWords = nPad >> 5;
    while (gm != 0u) {
        int32_t bit = FastCtz32(gm);
        gm &= (gm - 1u);
        int32_t j = (w << 5) + bit;
        int32_t slot = q * nPad + j;
        float exD = 0.0f;
        bool newK = ExactPairFastRaw(fb, xi, yi, zi, pRaw[j * 3], pRaw[j * 3 + 1], pRaw[j * 3 + 2],
                                     ScalarSqrtApprox(pD2[slot]), exD);
        if (newK) {
            pD2[slot] = exD * exD;
            pSurv[q * nWords + w] |= (1u << bit);
        } else {
            pSurv[q * nWords + w] &= ~(1u << bit);
        }
    }
}

__attribute__((noinline)) __aicore__ inline void Med128PreSortSmallGuardFix(
    FastBox& fb, int32_t iBase, int32_t qb, int32_t nPad)
{
    using namespace med128_ub;
    const __ubuf__ uint32_t* pGrdW = UbU32(CMP_HALF);
    const __ubuf__ float* pRaw = UbF32(RAW_POS);
    int32_t nWords = nPad >> 5;
    for (int32_t q = 0; q < qb; ++q) {
        int32_t ai = iBase + q;
        float xi = pRaw[ai * 3 + 0], yi = pRaw[ai * 3 + 1], zi = pRaw[ai * 3 + 2];
        for (int32_t w = 0; w < nWords; ++w) {
            uint32_t gm = pGrdW[q * nWords + w];
            if (gm != 0u) Med128PreSortFixWord(fb, xi, yi, zi, q, nPad, w, gm);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void Med128PostSortSmallGuardFix(
    FastBox& fb, int32_t iBase, int32_t qb, int32_t nPad,
    uint8_t totReps, uint8_t mU16Reps, float epsTie)
{
    Med128PreSortSmallGuardFix(fb, iBase, qb, nPad);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    ResetMaskAll();
    Med128OrthoSort(epsTie, nPad, qb, totReps, mU16Reps);
}

static __aicore__ __attribute__((always_inline)) inline int32_t Med128ScanTiesN64(
    int32_t qb, int32_t K)
{
    using namespace med128_ub;
    const __ubuf__ uint64_t* pTie64 = UbU64(CMP0);
    const __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    uint64_t m64 = ((K >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << K) - 1ULL)) & 0x7FFFFFFFFFFFFFFFULL;
    int32_t nTiedRows = 0;
    for (int32_t q = 0; q < qb; ++q) {
        int32_t vc = rowVCnt[q], hi = 0;
        uint64_t t0 = pTie64[q] & 0x7FFFFFFFFFFFFFFFULL;
        uint64_t active = t0 & m64;
        if (active != 0ULL) {
            if (K < 64 && ((t0 >> (K - 1)) & 1ULL) != 0ULL) {
                hi = (K - 1) + FastCtz64(~(t0 >> (K - 1))) + 1;
            } else {
                hi = FastMsb64(active) + 2;
            }
            if (hi > vc) hi = vc;
            if (hi > 0) ++nTiedRows;
        }
        rowHi[q] = hi;
    }
    return nTiedRows;
}

static __aicore__ __attribute__((always_inline)) inline int32_t Med128TieHi128Row(
    uint64_t t0, uint64_t t1Raw, uint64_t act0, uint64_t act1, int32_t K)
{
    uint64_t t1 = t1Raw & 0x7FFFFFFFFFFFFFFFULL;
    if (K < 64 && ((t0 >> (K - 1)) & 1ULL) != 0ULL) {
        uint64_t sh = t0 >> (K - 1);
        int32_t run = (sh == 0xFFFFFFFFFFFFFFFFULL) ? (64 - (K - 1)) : FastCtz64(~sh);
        int32_t limB = (K - 1) + run;
        if (limB == 64 && (t1 & 1ULL) != 0ULL) limB = 64 + FastCtz64(~t1);
        return limB + 1;
    }
    if (K == 64 && (t0 >> 63) != 0ULL) {
        return 64 + (((t1 & 1ULL) != 0ULL) ? FastCtz64(~t1) : 0) + 1;
    }
    if (K > 64 && K < 128 && ((t1Raw >> (K - 65)) & 1ULL) != 0ULL) {
        return (K - 1) + FastCtz64(~(t1 >> (K - 65))) + 1;
    }
    return (act1 != 0ULL) ? (64 + FastMsb64(act1) + 2) : (FastMsb64(act0) + 2);
}

static __aicore__ __attribute__((always_inline)) inline int32_t Med128ScanTiesN128(
    int32_t qb, int32_t K)
{
    using namespace med128_ub;
    const __ubuf__ uint64_t* pTie64 = UbU64(CMP0);
    const __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    uint64_t kLoMask = (K >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << K) - 1ULL);
    uint64_t kHiMask = (K <= 64) ? 0ULL : ((K >= 128) ? 0x7FFFFFFFFFFFFFFFULL : ((1ULL << (K - 64)) - 1ULL));
    int32_t nTiedRows = 0;
    for (int32_t q = 0; q < qb; ++q) {
        int32_t vc = rowVCnt[q], hi = 0;
        uint64_t t0 = pTie64[q * 2 + 0], t1Raw = pTie64[q * 2 + 1];
        uint64_t act0 = t0 & kLoMask;
        uint64_t act1 = (kHiMask != 0ULL) ? (t1Raw & kHiMask) : 0ULL;
        if ((act0 | act1) != 0ULL) {
            hi = Med128TieHi128Row(t0, t1Raw, act0, act1, K);
            if (hi > vc) hi = vc;
            if (hi > 0) ++nTiedRows;
        }
        rowHi[q] = hi;
    }
    return nTiedRows;
}

__attribute__((noinline)) __aicore__ inline void Med128TieScanAndFix(
    FastBox& fb, Med128Ctx& ctx, bool hasMoreStrips,
    bool& checkedFastWrap, bool& directPacked, bool& needSVBeforePack)
{
    using namespace med128_ub;
    int32_t nTiedRows = (ctx.nPad == 64) ? Med128ScanTiesN64(ctx.qb, ctx.K) : Med128ScanTiesN128(ctx.qb, ctx.K);
    if (nTiedRows == 0) return;
    if (nTiedRows <= 16 && Med128SmallTieFixup(fb, ctx.iBase, ctx.qb, ctx.K, ctx.nPad)) {
        needSVBeforePack = true;
        return;
    }
    if (!checkedFastWrap) {
        checkedFastWrap = true;
        uint64_t wOr = UbU64(CMP_SCR)[0];
        if ((ctx.nPad >> 6) > 1) wOr |= UbU64(CMP_SCR)[1];
        ctx.didFastWrap = (wOr != 0ULL);
    }
    directPacked = Med128DenseTieRefine(fb, ctx);
    needSVBeforePack = (!directPacked && ctx.anyRej);
    if (hasMoreStrips) {
        set_mask_norm();
        ResetMaskAll();
        vector_dup(UbU32(CMP_PTR), CMP_SURV, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_cmpmask(UbU32(CMP_PTR));
    }
}

static __aicore__ __attribute__((always_inline)) inline bool Med128FastPreWrapAccumRows(
    const FastBox& fb, uint8_t nReps)
{
    using namespace med128_ub;
    uint32_t mBuf[3] = {RF_A0, RF_A1, RF_A2};
    bool anyLL = false;
    for (int32_t r = 0; r < 3; ++r) {
        float lh0, ll0, lh1, ll1, lh2, ll2;
        Split12F(-fb.L[r * 3 + 0], lh0, ll0);
        Split12F(-fb.L[r * 3 + 1], lh1, ll1);
        Split12F(-fb.L[r * 3 + 2], lh2, ll2);
        if (lh0 != 0.0f) vaxpy(UbF32(RF_DXH), UbF32(mBuf[r]), lh0, nReps, 1, 1, 8, 8);
        if (lh1 != 0.0f) vaxpy(UbF32(RF_DYH), UbF32(mBuf[r]), lh1, nReps, 1, 1, 8, 8);
        if (lh2 != 0.0f) vaxpy(UbF32(RF_DZH), UbF32(mBuf[r]), lh2, nReps, 1, 1, 8, 8);
        if (ll0 != 0.0f) { anyLL = true; vaxpy(UbF32(RF_K0), UbF32(mBuf[r]), ll0, nReps, 1, 1, 8, 8); }
        if (ll1 != 0.0f) { anyLL = true; vaxpy(UbF32(RF_K1), UbF32(mBuf[r]), ll1, nReps, 1, 1, 8, 8); }
        if (ll2 != 0.0f) { anyLL = true; vaxpy(UbF32(RF_K2), UbF32(mBuf[r]), ll2, nReps, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V);
    }
    return anyLL;
}

__attribute__((noinline)) __aicore__ inline void Med128FastPreWrapTric(
    const FastBox& fb, uint8_t nReps)
{
    using namespace med128_ub;
    vmuls(UbF32(RF_A0), UbF32(UH0), 0.5f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A1), UbF32(UH1), 0.5f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A2), UbF32(UH2), 0.5f, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(RF_A0), UbF32(RF_A0), nReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(RF_A1), UbF32(RF_A1), nReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(RF_A2), UbF32(RF_A2), nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32(RF_A0), UbF32(RF_A0), 2.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A1), UbF32(RF_A1), 2.0f, nReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A2), UbF32(RF_A2), 2.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(RF_DXH), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(RF_DYH), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(RF_DZH), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(RF_K0), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(RF_K1), 0.0f, nReps, 1, 1, 8, 8);
    vector_dup(UbF32(RF_K2), 0.0f, nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32(UH0), UbF32(UH0), UbF32(RF_A0), nReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(UH1), UbF32(UH1), UbF32(RF_A1), nReps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32(UH2), UbF32(UH2), UbF32(RF_A2), nReps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(PXL), UbF32(RF_A0), nReps, 1, 1, 8, 8);
    vabs(UbF32(PYL), UbF32(RF_A1), nReps, 1, 1, 8, 8);
    vabs(UbF32(PZL), UbF32(RF_A2), nReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(PXL), UbF32(PXL), UbF32(PYL), nReps, 1, 1, 1, 8, 8, 8);
    bool anyLL = Med128FastPreWrapAccumRows(fb, nReps);
    vmax(UbF32(PXL), UbF32(PXL), UbF32(PZL), nReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PXH), UbF32(PXH), UbF32(RF_DXH), nReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PYH), UbF32(PYH), UbF32(RF_DYH), nReps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32(PZH), UbF32(PZH), UbF32(RF_DZH), nReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (anyLL) {
        vadd(UbF32(PXH), UbF32(PXH), UbF32(RF_K0), nReps, 1, 1, 1, 8, 8, 8);
        vadd(UbF32(PYH), UbF32(PYH), UbF32(RF_K1), nReps, 1, 1, 1, 8, 8, 8);
        vadd(UbF32(PZH), UbF32(PZH), UbF32(RF_K2), nReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vcmpvs_gt(UbU8(CMP_SCR), UbF32(PXL), 0.5f, nReps, 1, 1, 8, 8);
}

__aicore__ __attribute__((always_inline)) inline void Med128BigBoxHalfCheck(
    float rcGuard2, uint8_t totReps, uint8_t mU16Reps, bool alreadyAbs)
{
    using namespace med128_ub;
    if (!alreadyAbs) {
        vabs(UbF32(W3), UbF32(W3), totReps, 1, 1, 8, 8);
        vabs(UbF32(W4), UbF32(W4), totReps, 1, 1, 8, 8);
        vabs(UbF32(W5), UbF32(W5), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vmax(UbF32(W3), UbF32(W3), UbF32(W4), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(W3), UbF32(W3), UbF32(W5), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8(CMP2), UbF32(W3), 0.5f, totReps, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(CMP0), UbF32(W6), rcGuard2, totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP2), UbU16(CMP2), UbU16(CMP0), mU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP_HALF), UbU16(CMP_HALF), UbU16(CMP2), mU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__attribute__((noinline)) __aicore__ inline void Med128DoExtremePreWrap(
    FastBox& fb, int32_t N, uint8_t nReps, float& halfBand48, bool& hugeWrap)
{
    using namespace med128_ub;
    PreWrapBufs pwb = {
        PXH, PYH, PZH, PXH, PYH, PZH, PXL, PYL, PZL,
        UH0, UH1, UH2, UL0, UL1, UL2,
        RF_FI, RF_FJ, RF_IBYTE, RF_JBYTE, RF_OUTD, RF_DXH,
        RF_DYH, RF_DZH, RF_DXL, RF_DYL, RF_DZL, RF_K0, CMP_SCR
    };
    PreWrapAtoms48PipeV(fb, pwb, N, nReps, halfBand48, hugeWrap);
}

__attribute__((noinline)) __aicore__ inline bool Med128HandleGuardPath(
    FastBox& fb, int32_t mode,
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int64_t& bufBaseG, int32_t b, int32_t N, int32_t K, int32_t nPad,
    int32_t maxOutAtoms, int32_t& bufCnt, int32_t iBase, int32_t qb,
    uint8_t nReps, uint8_t totReps, uint8_t mU16Reps, float epsTie,
    bool vecPackK, bool hasMoreStrips,
    bool& checkedFastWrap, bool& didFastWrap,
    bool& didPreWrap48, float& halfBand48, bool& hugeWrap)
{
    using namespace med128_ub;
    int32_t wordsPerRow64 = nPad >> 6;
    if (!checkedFastWrap) {
        checkedFastWrap = true;
        if (mode == 0) { SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); }
        uint64_t wOr = UbU64(CMP_SCR)[0];
        if (wordsPerRow64 > 1) wOr |= UbU64(CMP_SCR)[1];
        didFastWrap = (wOr != 0ULL);
    }
    if (mode == 1 || mode == 2) {
        const __ubuf__ uint64_t* pGrd64 = UbU64(CMP_HALF);
        int32_t totGuardPairs = 0;
        for (int32_t w = 0; w < qb * wordsPerRow64; ++w) {
            if (pGrd64[w] != 0ULL) totGuardPairs += FastPop64(pGrd64[w]);
        }
        if (totGuardPairs <= 32 && !didPreWrap48) {
            if (mode == 1) Med128PostSortSmallGuardFix(fb, iBase, qb, nPad, totReps, mU16Reps, epsTie);
            else Med128PreSortSmallGuardFix(fb, iBase, qb, nPad);
            return false;
        }
    }
    Med128Ctx ctx = {
        idxGm, distGm, numGm, bufBaseG, b, N, K, nPad, nPad, maxOutAtoms, bufCnt,
        iBase, qb, halfBand48, nReps, didFastWrap, vecPackK, didPreWrap48, hugeWrap, false, (mode == 3)
    };
    Med128GuardedRefine(fb, ctx);
    bufBaseG = ctx.bufBaseG; bufCnt = ctx.bufCnt;
    didPreWrap48 = ctx.didPreWrap48; halfBand48 = ctx.halfBand48; hugeWrap = ctx.hugeWrap;
    if (hasMoreStrips) {
        set_mask_norm();
        ResetMaskAll();
        vector_dup(UbU32(CMP_PTR), CMP_SURV, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_cmpmask(UbU32(CMP_PTR));
    }
    return true;
}

}  // namespace neighbor_v5

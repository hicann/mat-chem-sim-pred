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

static __aicore__ __attribute__((always_inline)) inline void MedFastWrapStripPbc(
    const FastBox& fb, uint8_t totReps)
{
    using namespace med_ub;
    if (fb.isOrtho) {
        vmuls(UbF32(T3), UbF32(T0), static_cast<float>(fb.inv[0]), totReps, 1, 1, 8, 8);
        vmuls(UbF32(T4), UbF32(T1), static_cast<float>(fb.inv[4]), totReps, 1, 1, 8, 8);
        vmuls(UbF32(T5), UbF32(T2), static_cast<float>(fb.inv[8]), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f32r(UbF32(T3), UbF32(T3), totReps, 1, 1, 8, 8);
        vconv_f322f32r(UbF32(T4), UbF32(T4), totReps, 1, 1, 8, 8);
        vconv_f322f32r(UbF32(T5), UbF32(T5), totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(UbF32(T0), UbF32(T3), -fb.L[0], totReps, 1, 1, 8, 8);
        vaxpy(UbF32(T1), UbF32(T4), -fb.L[4], totReps, 1, 1, 8, 8);
        vaxpy(UbF32(T2), UbF32(T5), -fb.L[8], totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    vconv_f322f32r(UbF32(T3), UbF32(T3), totReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T4), UbF32(T4), totReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T5), UbF32(T5), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t kw[3] = {T3, T4, T5};
#pragma clang loop unroll(disable)
    for (int32_t r = 0; r < 3; ++r) {
        float l0 = fb.L[r * 3 + 0], l1 = fb.L[r * 3 + 1], l2 = fb.L[r * 3 + 2];
        if (l0 != 0.0f) vaxpy(UbF32(T0), UbF32(kw[r]), -l0, totReps, 1, 1, 8, 8);
        if (l1 != 0.0f) vaxpy(UbF32(T1), UbF32(kw[r]), -l1, totReps, 1, 1, 8, 8);
        if (l2 != 0.0f) vaxpy(UbF32(T2), UbF32(kw[r]), -l2, totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void MedFastEvalStripD2(
    const FastBox& fb, int32_t curI, int32_t qb, int32_t N, int32_t nPad, uint8_t nReps, uint8_t totReps)
{
    using namespace med_ub;
    const __ubuf__ float* pX = UbF32(PXH);
    const __ubuf__ float* pY = UbF32(PYH);
    const __ubuf__ float* pZ = UbF32(PZH);
    const __ubuf__ float* pU0 = UbF32(UH0);
    const __ubuf__ float* pU1 = UbF32(UH1);
    const __ubuf__ float* pU2 = UbF32(UH2);
    set_mask_norm();
    ResetMaskAll();
    for (int32_t q = 0; q < qb; ++q) {
        int32_t ai = curI + q;
        uint32_t qOff = static_cast<uint32_t>(q * nPad) * 4u;
        vadds(UbF32(T0 + qOff), UbF32(NPXH), static_cast<float>(pX[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T1 + qOff), UbF32(NPYH), static_cast<float>(pY[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T2 + qOff), UbF32(NPZH), static_cast<float>(pZ[ai]), nReps, 1, 1, 8, 8);
        if (!fb.isOrtho) {
            vadds(UbF32(T3 + qOff), UbF32(NUH0), static_cast<float>(pU0[ai]), nReps, 1, 1, 8, 8);
            vadds(UbF32(T4 + qOff), UbF32(NUH1), static_cast<float>(pU1[ai]), nReps, 1, 1, 8, 8);
            vadds(UbF32(T5 + qOff), UbF32(NUH2), static_cast<float>(pU2[ai]), nReps, 1, 1, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
    MedFastWrapStripPbc(fb, totReps);
    vmul(UbF32(T6), UbF32(T0), UbF32(T0), totReps, 1, 1, 1, 8, 8, 8);
    MedBuildNotSelfMasks(curI, qb, N, nPad);
    pipe_barrier(PIPE_V);
    vmla(UbF32(T6), UbF32(T1), UbF32(T1), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(UbF32(T6), UbF32(T2), UbF32(T2), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void MedFastMarkBigBoxHalf(
    const FastBox& fb, int32_t qb, int32_t nPad, uint8_t nReps, uint8_t totReps, uint8_t mU16Reps)
{
    using namespace med_ub;
    vabs(UbF32(T3), UbF32(T3), totReps, 1, 1, 8, 8);
    vabs(UbF32(T4), UbF32(T4), totReps, 1, 1, 8, 8);
    vabs(UbF32(T5), UbF32(T5), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(T3), UbF32(T3), UbF32(T4), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32(T3), UbF32(T3), UbF32(T5), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t q = 0; q < qb; ++q) {
        uint32_t mOff = static_cast<uint32_t>(q) * 128u;
        uint32_t vOff = static_cast<uint32_t>(q * nPad) * 4u;
        vcmpvs_gt(UbU8(S_K1 + mOff), UbF32(T3 + vOff), 0.5f, nReps, 1, 1, 8, 8);
        vcmpvs_lt(UbU8(S_K2 + mOff), UbF32(T6 + vOff), static_cast<float>(fb.rcGuard2), nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vand(UbU16(S_K1), UbU16(S_K1), UbU16(S_K2), mU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP_HALF), UbU16(CMP_HALF), UbU16(S_K1), mU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void MedFastEvalStripMasks(
    const FastBox& fb, int32_t qb, int32_t nPad, uint8_t nReps, uint8_t totReps, uint8_t mU16Reps,
    float epsCut2, int32_t stripSurv[8], int32_t& maxSurv, uint64_t& anyG64)
{
    using namespace med_ub;
    vadds(UbF32(T0), UbF32(T6), -fb.rc2, totReps, 1, 1, 8, 8);
    for (int32_t q = 0; q < qb; ++q) {
        vcmpvs_lt(UbU8(CMP_SURV + static_cast<uint32_t>(q) * 128u),
                  UbF32(T6 + static_cast<uint32_t>(q * nPad) * 4u), static_cast<float>(fb.rc2), nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vabs(UbF32(T0), UbF32(T0), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t q = 0; q < qb; ++q) {
        vcmpvs_lt(UbU8(CMP_HALF + static_cast<uint32_t>(q) * 128u),
                  UbF32(T0 + static_cast<uint32_t>(q * nPad) * 4u), epsCut2, nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (fb.maxL > 128.0f) MedFastMarkBigBoxHalf(fb, qb, nPad, nReps, totReps, mU16Reps);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    vand(UbU16(CMP_SURV), UbU16(CMP_SURV), UbU16(CMP_NOTSELF), mU16Reps, 1, 1, 1, 8, 8, 8);
    vand(UbU16(CMP_HALF), UbU16(CMP_HALF), UbU16(CMP_NOTSELF), mU16Reps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t wordsPerRow64 = nPad >> 6;
    anyG64 = 0ULL;
    maxSurv = 0;
    for (int32_t q = 0; q < qb; ++q) {
        const __ubuf__ uint64_t* pg = UbU64(CMP_HALF + static_cast<uint32_t>(q) * 128u);
        const __ubuf__ uint64_t* ps = UbU64(CMP_SURV + static_cast<uint32_t>(q) * 128u);
        int32_t vc = 0;
        for (int32_t w = 0; w < wordsPerRow64; ++w) { anyG64 |= pg[w]; vc += FastPop64(ps[w]); }
        stripSurv[q] = vc;
        if (vc > maxSurv) maxSurv = vc;
    }
}

static __aicore__ __attribute__((always_inline)) inline void MedFastUnpackAndDetectTies(
    uint32_t sortedOff, int32_t packR, uint8_t pReps, float epsTie)
{
    using namespace med_ub;
    UnpackSortedPairsAbs(sortedOff, T0, T1, M_EVEN, M_ODD, packR, pReps);
    vcmpvs_lt(UbU8(CMP1), UbF32(T0), 3.4e38f, pReps, 1, 1, 8, 8);
    vsqrt(UbF32(T0), UbF32(T0), pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(packR));
    vreducev2(UbU32(T2), UbU32(T0), UbU32(SHIFT1), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vsub(UbF32(T2), UbF32(T2), UbF32(T0), pReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP0), UbF32(T2), epsTie, pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP0), UbU16(CMP0), UbU16(CMP1), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void MedFastSortAndDetectTies(
    int32_t qb, int32_t N, int32_t nPad, int32_t stride, uint8_t totReps,
    float epsTie, const int32_t stripSurv[8])
{
    using namespace med_ub;
    int32_t packR = qb * stride;
    uint8_t pReps = static_cast<uint8_t>((packR + 63) >> 6);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbF32(S_D2), NegInfF(), pReps, 1, 1, 8, 8);
    vector_dup(UbI32(S_IDX), -1, pReps, 1, 1, 8, 8);
    vmuls(UbF32(T6), UbF32(T6), -1.0f, totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    uint32_t rowByteStride = static_cast<uint32_t>(stride) * 4u;
    for (int32_t q = 0; q < qb; ++q) {
        if (stripSurv[q] <= 0) continue;
        uint32_t dOff = static_cast<uint32_t>(q) * rowByteStride;
        uint32_t srcM = CMP_SURV + static_cast<uint32_t>(q) * 128u;
        uint32_t srcV = T6 + static_cast<uint32_t>(q * nPad) * 4u;
        vreducev2(UbU32(S_D2 + dOff), UbU32(srcV), UbU32(srcM), 1, 1, 0, 8, 0);
        vreducev2(UbU32(S_IDX + dOff), UbU32(IDX_I32), UbU32(srcM), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT_A), UbF32(S_D2), UbU32(S_IDX), qb * (stride >> 5));
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = SORT_A;
    if (stride == 64 || stride == 128) {
        MrgSortStride64Or128(SORT_A, SORT_B, qb, stride);
        sortedOff = SORT_B;
    }
    MedFastUnpackAndDetectTies(sortedOff, packR, pReps, epsTie);
}

static __aicore__ __attribute__((always_inline)) inline bool MedFastCheckAnyActiveTie(
    int32_t qb, int32_t K, int32_t stride, const int32_t stripSurv[8])
{
    using namespace med_ub;
    if (stride == 32) {
        const __ubuf__ uint32_t* pT = UbU32(CMP0);
        uint32_t kM = (K >= 32) ? 0x7FFFFFFFu : ((1u << K) - 1u);
        for (int32_t q = 0; q < qb; ++q) {
            if (stripSurv[q] > 1 && (pT[q] & kM) != 0u) return true;
        }
        return false;
    }
    if (stride == 64) {
        const __ubuf__ uint64_t* pT = UbU64(CMP0);
        uint64_t kM = (K >= 64) ? 0x7FFFFFFFFFFFFFFFULL : ((1ULL << K) - 1ULL);
        for (int32_t q = 0; q < qb; ++q) {
            if (stripSurv[q] > 1 && (pT[q] & kM) != 0ULL) return true;
        }
        return false;
    }
    const __ubuf__ uint64_t* pT = UbU64(CMP0);
    uint64_t m0 = (K >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << K) - 1ULL);
    uint64_t m1 = (K <= 64) ? 0ULL : ((K >= 128) ? 0x7FFFFFFFFFFFFFFFULL : ((1ULL << (K - 64)) - 1ULL));
    for (int32_t q = 0; q < qb; ++q) {
        if (stripSurv[q] > 1 && (((pT[q * 2 + 0] & m0) | (pT[q * 2 + 1] & m1)) != 0ULL)) return true;
    }
    return false;
}

static __aicore__ __attribute__((always_inline)) inline void MedFastPackStripOut(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t curI, int32_t qb, int32_t stride,
    bool vecPackK, bool needSVBeforePack, const int32_t stripSurv[8],
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    if (vecPackK) {
        if (needSVBeforePack) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
        if (bufCnt + qb > maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                          K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + curI);
        }
        uint32_t oByte = static_cast<uint32_t>(bufCnt * K) * 4u;
        PackBatchedStrideToK(OUT_IDX + oByte, OUT_DIST + oByte, T1, T0, qb, K, stride);
        for (int32_t q = 0; q < qb; ++q) UbI32(OUT_NUM)[bufCnt + q] = stripSurv[q] < K ? stripSurv[q] : K;
        bufCnt += qb;
        if (bufCnt == maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                          K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + curI + qb);
        }
        return;
    }
    float pinf = PosInfF();
    const __ubuf__ float* pSD = UbF32(T0);
    const __ubuf__ int32_t* pSI = UbI32(T1);
    for (int32_t q = 0; q < qb; ++q) {
        if (bufCnt == maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                          K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + curI + q);
        }
        int32_t take = stripSurv[q] < K ? stripSurv[q] : K;
        __ubuf__ int32_t* oI = UbI32(OUT_IDX) + bufCnt * K;
        __ubuf__ float* oD = UbF32(OUT_DIST) + bufCnt * K;
        const __ubuf__ int32_t* si = pSI + q * stride;
        const __ubuf__ float* sd = pSD + q * stride;
        for (int32_t k = 0; k < take; ++k) { oI[k] = si[k]; oD[k] = sd[k]; }
        for (int32_t k = take; k < K; ++k) { oI[k] = -1; oD[k] = pinf; }
        UbI32(OUT_NUM)[bufCnt] = take;
        ++bufCnt;
    }
}

static __aicore__ __attribute__((always_inline)) inline bool MedFastFinishSortedStrip(
    FastBox& fb, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t nPad, int32_t curI, int32_t qb, int32_t maxSurv,
    uint8_t totReps, float epsTie, bool vecPackK, int32_t stripSurv[8],
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    int32_t stride = (maxSurv <= 32) ? 32 : ((maxSurv <= 64) ? 64 : 128);
    MedFastSortAndDetectTies(qb, N, nPad, stride, totReps, epsTie, stripSurv);
    if (fb.isOrtho && UbF32(T0)[0] == 0.0f) return false;
    bool needSVBeforePack = false;
    if (MedFastCheckAnyActiveTie(qb, K, stride, stripSurv)) {
        if (!MedFastActiveTieFix(fb, curI, qb, K, stride, stripSurv)) return false;
        needSVBeforePack = true;
    }
    MedFastPackStripOut(idxGm, distGm, numGm, b, N, K, curI, qb, stride,
                        vecPackK, needSVBeforePack, stripSurv, maxOutAtoms, bufBaseG, bufCnt);
    return true;
}

__attribute__((noinline)) __aicore__ inline int32_t MedFastAllPairsRange(
    FastBox& fb, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t nPad, uint8_t nReps, int32_t qBatchMax,
    int32_t iStart, int32_t iEnd, bool vecPackK,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    float errD = fb.rc * 5e-5f + fb.maxL * (fb.isOrtho ? 1.0e-6f : 2.5e-6f) + 1e-5f;
    float epsCut2 = 2.0f * fb.rc * errD + errD * errD;
    float epsTie = fb.isOrtho ? (fb.rc * 2e-6f + fb.maxL * 1.5e-7f + 2e-6f)
                              : (fb.rc * 5e-6f + fb.maxL * 2.5e-6f + 5e-6f);
    int32_t curI = iStart;
    while (curI < iEnd) {
        int32_t qb = iEnd - curI;
        if (qb > qBatchMax) qb = qBatchMax;
        uint8_t totReps = static_cast<uint8_t>((qb * nPad) >> 6);
        uint8_t mU16Reps = static_cast<uint8_t>((qb + 1) >> 1);
        MedFastEvalStripD2(fb, curI, qb, N, nPad, nReps, totReps);
        int32_t stripSurv[8], maxSurv = 0;
        uint64_t anyG64 = 0ULL;
        MedFastEvalStripMasks(fb, qb, nPad, nReps, totReps, mU16Reps, epsCut2, stripSurv, maxSurv, anyG64);
        if (anyG64 != 0ULL && !MedFastSmallGuardFix(fb, curI, qb, nPad, stripSurv, maxSurv)) return curI;
        if (maxSurv > 128) {
            MedFastLargeCtx lc = {idxGm, distGm, numGm, b, N, K, nPad, curI, qb, maxOutAtoms, totReps, epsTie};
            int32_t doneQ = MedFastLargeSurvStrip(fb, lc, stripSurv, bufBaseG, bufCnt);
            curI += doneQ;
            if (doneQ < qb) return curI;
            continue;
        }
        if (maxSurv == 0) {
            MedTric48EmitEmptyMega(idxGm, distGm, numGm, b, N, K, curI, qb, maxOutAtoms, bufBaseG, bufCnt);
            curI += qb;
            continue;
        }
        if (!MedFastFinishSortedStrip(fb, idxGm, distGm, numGm, b, N, K, nPad, curI, qb, maxSurv,
                                      totReps, epsTie, vecPackK, stripSurv, maxOutAtoms, bufBaseG, bufCnt)) {
            return curI;
        }
        curI += qb;
    }
    return curI;
}

}  // namespace neighbor_v5

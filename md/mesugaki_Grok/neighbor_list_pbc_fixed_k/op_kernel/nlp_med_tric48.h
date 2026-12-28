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

__attribute__((noinline)) __aicore__ inline bool MedHasOnlyTinyRaw(uint32_t raw, int32_t N)
{
    const __ubuf__ uint32_t* p = UbU32(raw);
    uint32_t nonzero = 0u;
    for (int32_t a = 0; a < N * 3; ++a) {
        uint32_t v = p[a] & 0x7FFFFFFFu;
        if (v > 0x21800000u) return false;
        nonzero |= v;
    }
    return nonzero != 0u;
}

static __aicore__ __attribute__((always_inline)) inline void MedTinyRawEvalAtom(
    const Real L[9], Real rc2, const __ubuf__ uint64_t* frac,
    int32_t N, int32_t K, int32_t ai,
    __ubuf__ uint64_t* key, __ubuf__ int32_t* indices, int32_t& take)
{
    take = 0;
    for (int32_t aj = 0; aj < N; ++aj) {
        if (ai == aj) continue;
        Real df[3], dv[3];
        for (int32_t ax = 0; ax < 3; ++ax) {
            Real fi, fj;
            fi.bits = frac[ai * 3 + ax];
            fj.bits = frac[aj * 3 + ax];
            bool negI = (fi.bits >> 63) && !fi.IsZero();
            bool negJ = (fj.bits >> 63) && !fj.IsZero();
            df[ax] = negI != negJ ? Real() : RealAdd(fi, -fj);
        }
        for (int32_t ax = 0; ax < 3; ++ax) {
            dv[ax] = RealFma(df[2], L[ax + 6], RealFma(df[1], L[ax + 3], RealMul(df[0], L[ax])));
        }
        Real sq = RealAdd(RealAdd(RealMul(dv[0], dv[0]), RealMul(dv[1], dv[1])), RealMul(dv[2], dv[2]));
        if (!(sq < rc2)) continue;
        uint64_t distanceKey = static_cast<uint64_t>(TinyRootToF32Bits(TinyRootReal(sq)));
        int32_t insert = take;
        if (insert == K) {
            if (distanceKey >= key[K - 1]) continue;
            insert = K - 1;
        } else {
            ++take;
        }
        while (insert > 0 && key[insert - 1] > distanceKey) {
            key[insert] = key[insert - 1];
            indices[insert] = indices[insert - 1];
            --insert;
        }
        key[insert] = distanceKey;
        indices[insert] = aj;
    }
}

__attribute__((noinline)) __aicore__ inline void MedTinyRawRangeGen(
    FastBox& fb, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t i0, int32_t i1,
    uint32_t rawOff, uint32_t keyOff, uint32_t idxScrOff, uint32_t fracOff,
    uint32_t outIdxOff, uint32_t outDistOff, uint32_t outNumOff,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    PipeBarrier<PIPE_ALL>();
    EnsureRealBoxRaw(fb.L, fb.isOrtho, fb.rc, fb.realReady);
    Real inv[9], L[9], rc2;
    for (int32_t t = 0; t < 9; ++t) {
        inv[t].bits = UbU64(UB_REAL_RI)[t];
        L[t].bits = UbU64(UB_REAL_RL)[t];
    }
    rc2.bits = UbU64(UB_REAL_RC2)[0];
    __ubuf__ uint64_t* frac = UbU64(fracOff);
    const __ubuf__ uint32_t* raw = UbU32(rawOff);
    for (int32_t a = 0; a < N; ++a) {
        Real x = RealFromF32Bits(raw[a * 3]);
        Real y = RealFromF32Bits(raw[a * 3 + 1]);
        Real z = RealFromF32Bits(raw[a * 3 + 2]);
        for (int32_t ax = 0; ax < 3; ++ax) {
            frac[a * 3 + ax] = RealFma(z, inv[ax + 6], RealFma(y, inv[ax + 3], RealMul(x, inv[ax]))).bits;
        }
    }
    __ubuf__ uint64_t* key = UbU64(keyOff);
    __ubuf__ int32_t* indices = UbI32(idxScrOff);
    for (int32_t ai = i0; ai < i1; ++ai) {
        int32_t take = 0;
        MedTinyRawEvalAtom(L, rc2, frac, N, K, ai, key, indices, take);
        __ubuf__ int32_t* outI = UbI32(outIdxOff) + bufCnt * K;
        __ubuf__ uint32_t* outD = UbU32(outDistOff) + bufCnt * K;
        for (int32_t k = 0; k < K; ++k) {
            outI[k] = k < take ? indices[k] : -1;
            outD[k] = k < take ? static_cast<uint32_t>(key[k]) : 0x7F800000u;
        }
        UbI32(outNumOff)[bufCnt] = take;
        ++bufCnt;
        if (bufCnt == maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, outIdxOff, outDistOff, outNumOff,
                          K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + ai + 1);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void MedTinyRawRange(
    FastBox& fb, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t i0, int32_t i1,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    MedTinyRawRangeGen(fb, idxGm, distGm, numGm, b, N, K, i0, i1,
                       RAW_POS, T0, T1, T3, OUT_IDX, OUT_DIST, OUT_NUM,
                       maxOutAtoms, bufBaseG, bufCnt);
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48ApplyBoxShifts(
    const FastBox& fb, uint8_t totReps)
{
    using namespace med_ub;
    if (fb.L[0] != 0.0f) vaxpy(UbF32(T0), UbF32(T7), -fb.L[0], totReps, 1, 1, 8, 8);
    if (fb.L[1] != 0.0f) vaxpy(UbF32(T1), UbF32(T7), -fb.L[1], totReps, 1, 1, 8, 8);
    if (fb.L[2] != 0.0f) vaxpy(UbF32(T2), UbF32(T7), -fb.L[2], totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (fb.L[3] != 0.0f) vaxpy(UbF32(T0), UbF32(T8), -fb.L[3], totReps, 1, 1, 8, 8);
    if (fb.L[4] != 0.0f) vaxpy(UbF32(T1), UbF32(T8), -fb.L[4], totReps, 1, 1, 8, 8);
    if (fb.L[5] != 0.0f) vaxpy(UbF32(T2), UbF32(T8), -fb.L[5], totReps, 1, 1, 8, 8);
    if (fb.anyNeedHalf) {
        vabs(UbF32(T3), UbF32(T3), totReps, 1, 1, 8, 8);
        vabs(UbF32(T4), UbF32(T4), totReps, 1, 1, 8, 8);
        vabs(UbF32(T5), UbF32(T5), totReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (fb.L[6] != 0.0f) vaxpy(UbF32(T0), UbF32(T9), -fb.L[6], totReps, 1, 1, 8, 8);
    if (fb.L[7] != 0.0f) vaxpy(UbF32(T1), UbF32(T9), -fb.L[7], totReps, 1, 1, 8, 8);
    if (fb.L[8] != 0.0f) vaxpy(UbF32(T2), UbF32(T9), -fb.L[8], totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48EvalStripD2(
    const FastBox& fb, int32_t curI, int32_t qb, int32_t N, int32_t nPad, uint8_t nReps)
{
    using namespace med_ub;
    uint8_t totReps = static_cast<uint8_t>((qb * nPad) >> 6);
    set_mask_norm();
    ResetMaskAll();
    for (int32_t q = 0; q < qb; ++q) {
        int32_t ai = curI + q;
        uint32_t qOff = static_cast<uint32_t>(q * nPad) * 4u;
        vadds(UbF32(T0 + qOff), UbF32(NPXH), static_cast<float>(UbF32(PXH)[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T1 + qOff), UbF32(NPYH), static_cast<float>(UbF32(PYH)[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T2 + qOff), UbF32(NPZH), static_cast<float>(UbF32(PZH)[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T3 + qOff), UbF32(NUH0), static_cast<float>(UbF32(UH0)[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T4 + qOff), UbF32(NUH1), static_cast<float>(UbF32(UH1)[ai]), nReps, 1, 1, 8, 8);
        vadds(UbF32(T5 + qOff), UbF32(NUH2), static_cast<float>(UbF32(UH2)[ai]), nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32(T7), UbF32(T3), totReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T8), UbF32(T4), totReps, 1, 1, 8, 8);
    vconv_f322f32r(UbF32(T9), UbF32(T5), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (fb.anyNeedHalf) {
        vsub(UbF32(T3), UbF32(T3), UbF32(T7), totReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(T4), UbF32(T4), UbF32(T8), totReps, 1, 1, 1, 8, 8, 8);
        vsub(UbF32(T5), UbF32(T5), UbF32(T9), totReps, 1, 1, 1, 8, 8, 8);
    }
    MedTric48ApplyBoxShifts(fb, totReps);
    vmul(UbF32(T0), UbF32(T0), UbF32(T0), totReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(T1), UbF32(T1), UbF32(T1), totReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32(T2), UbF32(T2), UbF32(T2), totReps, 1, 1, 1, 8, 8, 8);
    MedBuildNotSelfMasks(curI, qb, N, nPad);
    pipe_barrier(PIPE_V);
    vadd(UbF32(T6), UbF32(T0), UbF32(T1), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32(T6), UbF32(T6), UbF32(T2), totReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48MarkSurv(
    const FastBox& fb, int32_t qb, int32_t nPad, uint8_t nReps)
{
    using namespace med_ub;
    uint8_t mU16Reps = static_cast<uint8_t>((qb + 1) >> 1);
    for (int32_t q = 0; q < qb; ++q) {
        uint32_t mOff = static_cast<uint32_t>(q) * 128u;
        uint32_t vOff = static_cast<uint32_t>(q * nPad) * 4u;
        vcmpvs_lt(UbU8(CMP_SURV + mOff), UbF32(T6 + vOff), static_cast<float>(fb.rcGuard2), nReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (fb.anyNeedHalf) {
        uint32_t dfBuf[3] = {T3, T4, T5};
        for (int32_t ax = 0; ax < 3; ++ax) {
            if (!fb.needHalf[ax]) continue;
            for (int32_t q = 0; q < qb; ++q) {
                uint32_t mOff = static_cast<uint32_t>(q) * 128u;
                uint32_t vOff = static_cast<uint32_t>(q * nPad) * 4u;
                vcmpvs_gt(UbU8(CMP_HALF + mOff), UbF32(dfBuf[ax] + vOff), 0.499f, nReps, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            vor(UbU16(CMP_SURV), UbU16(CMP_SURV), UbU16(CMP_HALF), mU16Reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    vand(UbU16(CMP_SURV), UbU16(CMP_SURV), UbU16(CMP_NOTSELF), mU16Reps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline bool MedTric48AccumStrip(
    int32_t& curI, int32_t qb, int32_t N,
    int32_t megaSurv[64], int32_t megaOff[64], int32_t& megaAtoms, int32_t& flatTot)
{
    using namespace med_ub;
    int32_t nWords32 = (N + 31) >> 5;
    const __ubuf__ uint8_t* pSurvM = UbU8(CMP_SURV);
    int32_t stripSurv[8];
    int32_t stripPad = 0;
    for (int32_t q = 0; q < qb; ++q) {
        const __ubuf__ uint32_t* rw = reinterpret_cast<const __ubuf__ uint32_t*>(pSurvM + q * 128);
        int32_t cnt = 0;
        for (int32_t w = 0; w < nWords32; ++w) cnt += __builtin_popcount(rw[w]);
        stripSurv[q] = cnt;
        stripPad += (cnt + 7) & ~7;
    }
    if (megaAtoms > 0 && (flatTot + stripPad > 1024 || megaAtoms + qb > 64)) return false;
    int32_t takeQ = 0;
    set_mask_count();
    for (int32_t q = 0; q < qb; ++q) {
        int32_t mS = stripSurv[q];
        int32_t padS = (mS + 7) & ~7;
        if (megaAtoms > 0 && flatTot + padS > 1024) break;
        int32_t ai = curI + q;
        megaSurv[megaAtoms] = mS;
        megaOff[megaAtoms] = flatTot;
        if (mS > 0) {
            uint32_t dOff = static_cast<uint32_t>(flatTot) * 4u;
            uint32_t srcM = CMP_SURV + static_cast<uint32_t>(q) * 128u;
            set_vector_mask(0ULL, static_cast<uint64_t>(N));
            vreducev2(UbU32(S_IDX + dOff), UbU32(IDX_I32), UbU32(srcM), 1, 1, 0, 8, 0);
            set_vector_mask(0ULL, static_cast<uint64_t>(mS));
            vector_dup(UbI32(S_I + dOff), ai, 1, 1, 1, 8, 8);
        }
        flatTot += padS;
        ++megaAtoms;
        ++takeQ;
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    curI += takeQ;
    return (takeQ == qb);
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48EmitEmptyMega(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t megaStart, int32_t megaAtoms,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    for (int32_t s = 0; s < megaAtoms; ++s) {
        int32_t ai = megaStart + s;
        __ubuf__ int32_t* oI = UbI32(OUT_IDX) + bufCnt * K;
        __ubuf__ float* oD = UbF32(OUT_DIST) + bufCnt * K;
        WriteRowNoVS(oD, oI, T0, T1, 0, K);
        UbI32(OUT_NUM)[bufCnt] = 0;
        ++bufCnt;
        if (bufCnt == maxOutAtoms) {
            FlushTier1Out(idxGm, distGm, numGm, OUT_IDX, OUT_DIST, OUT_NUM,
                          K, bufBaseG, bufCnt, static_cast<int64_t>(b) * N + ai + 1);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48SortSub31(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t megaStart, int32_t c0, int32_t subCnt,
    const int32_t megaSurv[64], const int32_t megaOff[64], bool vecPackK,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    int32_t packR = subCnt * 32;
    uint8_t pReps = static_cast<uint8_t>((packR + 63) >> 6);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbF32(T0), NegInfF(), pReps, 1, 1, 8, 8);
    vector_dup(UbI32(T1), -1, pReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    for (int32_t s = 0; s < subCnt; ++s) {
        int32_t mS = megaSurv[c0 + s];
        if (mS <= 0) continue;
        uint32_t sOff = static_cast<uint32_t>(megaOff[c0 + s]) * 4u;
        uint32_t dOff = static_cast<uint32_t>(s) * 128u;
        set_vector_mask(0ULL, static_cast<uint64_t>(mS));
        vadds(UbF32(T0 + dOff), UbF32(S_D2 + sOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(UbI32(T1 + dOff), UbI32(S_K0 + sOff), 0, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT_A), UbF32(T0), UbU32(T1), subCnt);
    pipe_barrier(PIPE_V);
    MedUnpackAndDetectTies(SORT_A, packR, pReps);
    __ubuf__ int32_t* pSI = UbI32(T1);
    bool anyTieMod = false;
    int32_t takeArr[32];
    for (int32_t s = 0; s < subCnt; ++s) {
        int32_t vCnt = __builtin_popcount(UbU32(CMP1)[s]);
        uint32_t tm = UbU32(CMP0)[s];
        if (tm != 0u && vCnt > 1) {
            anyTieMod = true;
            SortExactTiesFast(pSI + s * 32, tm, vCnt);
        }
        takeArr[s] = vCnt < K ? vCnt : K;
    }
    if (vecPackK && anyTieMod) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
    MedEmitPackedStrip(idxGm, distGm, numGm, b, N, K, megaStart + c0, subCnt, 32,
                       vecPackK, takeArr, maxOutAtoms, bufBaseG, bufCnt);
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48FinishMega(
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t megaStart, int32_t megaAtoms,
    const int32_t megaSurv[64], const int32_t megaOff[64], bool vecPackK,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    for (int32_t c0 = 0; c0 < megaAtoms; c0 += 32) {
        int32_t subCnt = megaAtoms - c0;
        if (subCnt > 32) subCnt = 32;
        int32_t maxSubSurv = 0;
        for (int32_t s = 0; s < subCnt; ++s) {
            if (megaSurv[c0 + s] > maxSubSurv) maxSubSurv = megaSurv[c0 + s];
        }
        if (maxSubSurv <= 31) {
            MedTric48SortSub31(idxGm, distGm, numGm, b, N, K, megaStart, c0, subCnt,
                               megaSurv, megaOff, vecPackK, maxOutAtoms, bufBaseG, bufCnt);
        } else if (maxSubSurv <= 128) {
            MedTricBatchLargeSurv(idxGm, distGm, numGm, b, N, K, megaStart, c0, subCnt,
                                  megaSurv, megaOff, maxSubSurv, vecPackK, maxOutAtoms, bufBaseG, bufCnt);
        } else {
            MedTricLargeSurv(idxGm, distGm, numGm, b, N, K, megaStart, c0, subCnt,
                             megaSurv, megaOff, maxOutAtoms, bufBaseG, bufCnt);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline bool MedTric48TryTinyRaw(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t iStart, int32_t iEnd,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    if (!(fb.isOrtho && fb.L[0] >= 3.01f * fb.rc && fb.L[4] >= 3.01f * fb.rc && fb.L[8] >= 3.01f * fb.rc)) {
        return false;
    }
    PipeBarrier<PIPE_ALL>();
    CopyGmToUbBytes(posGm, posBatchByte, RAW_POS, static_cast<uint32_t>(N) * 12u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if (!MedHasOnlyTinyRaw(RAW_POS, N)) return false;
    MedTinyRawRange(fb, idxGm, distGm, numGm, b, N, K, iStart, iEnd, maxOutAtoms, bufBaseG, bufCnt);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void MedTric48AccumMega(
    const FastBox& fb, int32_t iEnd, int32_t N, int32_t nPad, uint8_t nReps, int32_t qBatchMax,
    int32_t& curI, int32_t& megaAtoms, int32_t& flatTot, int32_t megaSurv[64], int32_t megaOff[64])
{
    using namespace med_ub;
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(S_I), 0, 16, 1, 1, 8, 8);
    vector_dup(UbI32(S_IDX), 0, 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    while (curI < iEnd && megaAtoms < 64) {
        int32_t qb = iEnd - curI;
        if (qb > qBatchMax) qb = qBatchMax;
        if (megaAtoms + qb > 64) qb = 64 - megaAtoms;
        MedTric48EvalStripD2(fb, curI, qb, N, nPad, nReps);
        MedTric48MarkSurv(fb, qb, nPad, nReps);
        if (!MedTric48AccumStrip(curI, qb, N, megaSurv, megaOff, megaAtoms, flatTot)) break;
    }
}

__attribute__((noinline)) __aicore__ inline void MedTric48Range(
    FastBox& fb, GM_ADDR posGm, int64_t posBatchByte,
    GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t b, int32_t N, int32_t K, int32_t nPad, uint8_t nReps, int32_t qBatchMax,
    int32_t iStart, int32_t iEnd,
    bool didPreWrap, float halfBand48, bool hugeWrap, bool vecPackK,
    int32_t maxOutAtoms, int64_t& bufBaseG, int32_t& bufCnt)
{
    using namespace med_ub;
    if (MedTric48TryTinyRaw(fb, posGm, posBatchByte, idxGm, distGm, numGm,
                            b, N, K, iStart, iEnd, maxOutAtoms, bufBaseG, bufCnt)) {
        return;
    }
    WrappedRefineBufs wrb = {
        PXH, PYH, PZH, PXL, PYL, PZL, UH0, UH1, UH2, UL0, UL1, UL2,
        S_I, S_IDX, S_D2, S_K0, S_K0, S_K1, S_K2,
        T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, SORT_A, SORT_B, CMP0, CMP1
    };
    uint32_t origX = didPreWrap ? 0xFFFFFFFFu : PXH;
    uint32_t origY = didPreWrap ? 0xFFFFFFFFu : PYH;
    uint32_t origZ = didPreWrap ? 0xFFFFFFFFu : PZH;
    int32_t curI = iStart;
    while (curI < iEnd) {
        int32_t megaStart = curI, megaAtoms = 0, flatTot = 0;
        int32_t megaSurv[64], megaOff[64];
        MedTric48AccumMega(fb, iEnd, N, nPad, nReps, qBatchMax, curI, megaAtoms, flatTot, megaSurv, megaOff);
        if (flatTot == 0) {
            MedTric48EmitEmptyMega(idxGm, distGm, numGm, b, N, K, megaStart, megaAtoms, maxOutAtoms, bufBaseG, bufCnt);
            continue;
        }
        RefineFlat48WrappedPipeV(fb, wrb, flatTot, didPreWrap, halfBand48, hugeWrap, origX, origY, origZ, posGm, posBatchByte);
        MedTric48FinishMega(idxGm, distGm, numGm, b, N, K, megaStart, megaAtoms, megaSurv, megaOff, vecPackK, maxOutAtoms, bufBaseG, bufCnt);
    }
    set_mask_norm();
    ResetMaskAll();
}

}  // namespace neighbor_v5

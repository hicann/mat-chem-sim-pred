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

static __aicore__ __attribute__((always_inline)) inline bool Med128CallGuardPath(
    Med128BatchState& st, int32_t mode, int32_t iBase, int32_t i1, int32_t qb,
    uint8_t totReps, uint8_t mU16Reps)
{
    return Med128HandleGuardPath(
        st.fb, mode, st.idxGm, st.distGm, st.numGm, st.bufBaseG, st.b, st.N, st.K, st.nPad,
        st.maxOutAtoms, st.bufCnt, iBase, qb, st.nReps, totReps, mU16Reps, st.epsTie,
        st.vecPackK, iBase + st.qBatchMax < i1,
        st.checkedFastWrap, st.didFastWrap, st.didPreWrap48, st.halfBand48, st.hugeWrap);
}

static __aicore__ __attribute__((always_inline)) inline int32_t Med128CountStripSurv(
    int32_t qb, int32_t wordsPerRow64)
{
    using namespace med128_ub;
    int32_t maxSurv = 0;
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < qb; ++q) {
        int32_t vc = FastPop64(UbU64(CMP_SURV)[q * wordsPerRow64]);
        if (wordsPerRow64 > 1) vc += FastPop64(UbU64(CMP_SURV)[q * 2 + 1]);
        UbI32(UB_ROW_VCNT)[q] = vc;
        if (vc > maxSurv) maxSurv = vc;
    }
    return maxSurv;
}

static __aicore__ __attribute__((always_inline)) inline bool Med128StripTricBranch(
    Med128BatchState& st, int32_t iBase, int32_t i1, int32_t qb, uint8_t totReps, uint8_t mU16Reps,
    int32_t& packStride, bool& needFp32Sort, bool& sortRecompute,
    bool& needVSBeforeScalar, bool& didTricDirect)
{
    using namespace med128_ub;
    int32_t wordsPerRow64 = st.nPad >> 6;
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if (!st.checkedFastWrap) {
        st.checkedFastWrap = true;
        uint64_t wOr = UbU64(CMP_SCR)[0];
        if (wordsPerRow64 > 1) wOr |= UbU64(CMP_SCR)[1];
        st.didFastWrap = (wOr != 0ULL);
    }
    uint64_t anyG64 = 0ULL;
#pragma clang loop unroll(disable)
    for (int32_t w = 0; w < qb * wordsPerRow64; ++w) anyG64 |= UbU64(CMP_HALF)[w];
    if (anyG64 != 0ULL && Med128CallGuardPath(st, 2, iBase, i1, qb, totReps, mU16Reps)) return true;
    int32_t maxSurv = Med128CountStripSurv(qb, wordsPerRow64);
    if (maxSurv == 0) {
        Med128EmptyStripFill(st.idxGm, st.distGm, st.numGm, st.b, st.N, st.K, iBase, qb, st.maxOutAtoms, st.bufBaseG, st.bufCnt);
        return true;
    }
    if (maxSurv <= 32) {
        Med128Ctx ctx = {
            st.idxGm, st.distGm, st.numGm, st.bufBaseG, st.b, st.N, st.K, st.nPad, 32, st.maxOutAtoms, st.bufCnt,
            iBase, qb, st.halfBand48, st.nReps, st.didFastWrap, st.vecPackK, st.didPreWrap48, st.hugeWrap, false, false
        };
        needVSBeforeScalar = Med128TricDirect32(st.fb, ctx, maxSurv);
        st.didPreWrap48 = ctx.didPreWrap48; st.halfBand48 = ctx.halfBand48; st.hugeWrap = ctx.hugeWrap;
        packStride = 32;
        didTricDirect = true;
        return false;
    }
    if (!st.didFastWrap) {
        needFp32Sort = true;
        sortRecompute = false;
        return false;
    }
    Med128CallGuardPath(st, 3, iBase, i1, qb, totReps, mU16Reps);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline bool Med128StripOrthoBranch(
    Med128BatchState& st, int32_t iBase, int32_t i1, int32_t qb,
    uint8_t totReps, uint8_t mU16Reps, bool sortRecompute)
{
    using namespace med128_ub;
    if (!st.w7Init) {
        set_mask_norm();
        ResetMaskAll();
#pragma clang loop unroll(disable)
        for (int32_t q = 0; q < st.maxQAll; ++q) {
            vadds(UbI32(W7 + static_cast<uint32_t>(q * st.nPad) * 4u), UbI32(IDX_I32), 0, st.nReps, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        st.w7Init = true;
    }
    Med128OrthoSort(st.epsTie, st.nPad, qb, totReps, mU16Reps);
    if (!sortRecompute) return false;
    int32_t wordsPerRow64 = st.nPad >> 6;
    uint64_t anyG64 = 0ULL;
#pragma clang loop unroll(disable)
    for (int32_t w = 0; w < qb * wordsPerRow64; ++w) anyG64 |= UbU64(CMP_HALF)[w];
    if (anyG64 != 0ULL && Med128CallGuardPath(st, 1, iBase, i1, qb, totReps, mU16Reps)) return true;
    (void)Med128CountStripSurv(qb, wordsPerRow64);
    return false;
}

static __aicore__ __attribute__((always_inline)) inline void Med128StripPackOut(
    Med128BatchState& st, int32_t iBase, int32_t i1, int32_t qb, int32_t packStride,
    bool directPacked, bool needSVBeforePack, bool needVSBeforeScalar, bool didTricDirect)
{
    using namespace med128_ub;
    if (st.vecPackK) {
        if (!directPacked) {
            if (needSVBeforePack) { SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); }
            uint32_t oByte = static_cast<uint32_t>(st.bufCnt * st.K) * 4u;
            PackBatchedStrideToKInline(OUT_IDX + oByte, OUT_DIST + oByte, W1, W0, qb, st.K, packStride);
        }
#pragma clang loop unroll(disable)
        for (int32_t q = 0; q < qb; ++q) {
            int32_t vc = UbI32(UB_ROW_VCNT)[q];
            UbI32(OUT_NUM)[st.bufCnt + q] = vc < st.K ? vc : st.K;
        }
        st.bufCnt += qb;
        if (st.bufCnt == st.maxOutAtoms) {
            Med128FlushOut(st.idxGm, st.distGm, st.numGm, st.K, st.bufBaseG, st.bufCnt,
                           static_cast<int64_t>(st.b) * st.N + iBase + qb);
        }
    } else {
        if (needVSBeforeScalar) { SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); }
        Med128ScalarPackStrip(st.idxGm, st.distGm, st.numGm, st.b, st.N, st.K,
                              iBase, qb, packStride, st.maxOutAtoms, st.bufBaseG, st.bufCnt);
    }
    if (didTricDirect && iBase + st.qBatchMax < i1) {
        set_mask_norm();
        ResetMaskAll();
        vector_dup(UbU32(CMP_PTR), CMP_SURV, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_cmpmask(UbU32(CMP_PTR));
    }
}

static __aicore__ __attribute__((always_inline)) inline void Med128BuildSurvAndCutMasks(
    const Med128BatchState& st, uint8_t totReps, uint8_t mU16Reps)
{
    using namespace med128_ub;
    vcmpvs_lt(UbU8(CMP_SURV), UbF32(W6), static_cast<float>(st.fb.rc2), totReps, 1, 1, 8, 8);
    vadds(UbF32(W2), UbF32(W6), -st.fb.rc2, totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP_SURV), UbU16(CMP_SURV), UbU16(CMP_NOTSELF), mU16Reps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32(W2), UbF32(W2), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8(CMP2), UbF32(W2), static_cast<float>(st.epsCut2), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP_HALF), UbU16(CMP_HALF), UbU16(CMP2), mU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP_HALF), UbU16(CMP_HALF), UbU16(CMP_NOTSELF), mU16Reps, 1, 1, 1, 8, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline bool Med128PostSortTieCheck(
    Med128BatchState& st, int32_t iBase, int32_t i1, int32_t qb,
    bool& directPacked, bool& needSVBeforePack)
{
    using namespace med128_ub;
    if (st.fb.isOrtho && UbF32(W0)[0] == 0.0f &&
        Med128MaybeTinyRaw(st.fb, st.idxGm, st.distGm, st.numGm, st.b, st.N, st.K, iBase, i1,
                           st.maxOutAtoms, st.bufBaseG, st.bufCnt)) {
        return true;
    }
    uint64_t anyT64 = 0ULL;
    int32_t totWords64 = qb * (st.nPad >> 6);
#pragma clang loop unroll(disable)
    for (int32_t w = 0; w < totWords64; ++w) anyT64 |= UbU64(CMP0)[w];
    if (anyT64 != 0ULL) {
        Med128Ctx ctx = {
            st.idxGm, st.distGm, st.numGm, st.bufBaseG, st.b, st.N, st.K, st.nPad, st.nPad, st.maxOutAtoms, st.bufCnt,
            iBase, qb, st.halfBand48, st.nReps, st.didFastWrap, st.vecPackK, st.didPreWrap48, st.hugeWrap, false, false
        };
        Med128TieScanAndFix(st.fb, ctx, iBase + st.qBatchMax < i1, st.checkedFastWrap, directPacked, needSVBeforePack);
        st.didFastWrap = ctx.didFastWrap;
        st.didPreWrap48 = ctx.didPreWrap48; st.halfBand48 = ctx.halfBand48; st.hugeWrap = ctx.hugeWrap;
    }
    return false;
}

static __aicore__ __attribute__((always_inline)) inline bool Med128ProcessOneStrip(
    Med128BatchState& st, int32_t iBase, int32_t i1)
{
    int32_t qb = i1 - iBase;
    if (qb > st.qBatchMax) qb = st.qBatchMax;
    int32_t totSlots = qb * st.nPad;
    uint8_t totReps = static_cast<uint8_t>(totSlots >> 6);
    uint8_t mU16Reps = static_cast<uint8_t>(((totSlots >> 3) + 255) >> 8);
    if (mU16Reps == 0) mU16Reps = 1;
    if (st.vecPackK && st.bufCnt + qb > st.maxOutAtoms) {
        Med128FlushOut(st.idxGm, st.distGm, st.numGm, st.K, st.bufBaseG, st.bufCnt,
                       static_cast<int64_t>(st.b) * st.N + iBase);
    }
    Med128BuildStripNotSelfAndDiff(st, iBase, qb, mU16Reps);
    Med128EvalStripPbcAndMasks(st, totReps, mU16Reps);
    if (st.extremeMed || st.fb.highCond) {
        Med128CallGuardPath(st, 0, iBase, i1, qb, totReps, mU16Reps);
        return false;
    }
    Med128BuildSurvAndCutMasks(st, totReps, mU16Reps);
    int32_t packStride = st.nPad;
    bool directPacked = false, needSVBeforePack = false, needVSBeforeScalar = false, didTricDirect = false;
    bool needFp32Sort = (st.fb.isOrtho || st.fb.isNearOrtho), sortRecompute = true;
    if (!needFp32Sort && Med128StripTricBranch(st, iBase, i1, qb, totReps, mU16Reps, packStride,
                                               needFp32Sort, sortRecompute, needVSBeforeScalar, didTricDirect)) {
        return false;
    }
    if (needFp32Sort && Med128StripOrthoBranch(st, iBase, i1, qb, totReps, mU16Reps, sortRecompute)) {
        return false;
    }
    if (!didTricDirect && Med128PostSortTieCheck(st, iBase, i1, qb, directPacked, needSVBeforePack)) {
        return true;
    }
    Med128StripPackOut(st, iBase, i1, qb, packStride, directPacked, needSVBeforePack, needVSBeforeScalar, didTricDirect);
    return false;
}

static __aicore__ __attribute__((always_inline)) inline void Med128InitBatchState(
    Med128BatchState& st, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t N, int32_t K, int64_t g0, int64_t g1)
{
    st.idxGm = idxGm; st.distGm = distGm; st.numGm = numGm;
    st.N = N; st.K = K;
    st.nPad = (N <= 64) ? 64 : 128;
    st.nReps = static_cast<uint8_t>(st.nPad >> 6);
    st.vecPackK = (K == 8 || K == 16 || K == 32 || K == 64 || K == 128);
    st.maxOutAtoms = 3072 / K;
    if (st.maxOutAtoms > 128) st.maxOutAtoms = 128;
    if (st.maxOutAtoms < 1) st.maxOutAtoms = 1;
    st.qBatchMax = (st.nPad == 64) ? 32 : 24;
    if (st.vecPackK && st.qBatchMax > st.maxOutAtoms) st.qBatchMax = st.maxOutAtoms;
    st.maxQAll = static_cast<int32_t>(g1 - g0);
    if (st.maxQAll > st.qBatchMax) st.maxQAll = st.qBatchMax;
    st.w7Init = false; st.bufBaseG = g0; st.bufCnt = 0;
    st.validLo = (N >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << N) - 1ULL);
    st.validHi = (N <= 64) ? 0ULL : ((N == 128) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << (N - 64)) - 1ULL));
}

__aicore__ inline void neighbor_med128_kernel_impl(
    GM_ADDR posGm, GM_ADDR boxGm, GM_ADDR idxGm, GM_ADDR distGm, GM_ADDR numGm,
    int32_t B, int32_t N, int32_t K, float rc, int32_t atomUnit, int32_t coresPerBatch)
{
    using namespace med128_ub;
    set_atomic_none();
    int64_t g0 = 0, g1 = 0;
    int32_t bStart = 0, bEnd = 0;
    if (!ComputeTier1WorkRange(B, N, atomUnit, coresPerBatch, g0, g1, bStart, bEnd)) return;
    copy_gm_to_ubuf_align_b32(UbF32(BOX),
                              reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(boxGm) + static_cast<int64_t>(bStart) * 36LL),
                              0, 1, 36u, 0, 0, 0, 0);
    CopyGmToUbBytes(posGm, static_cast<int64_t>(bStart) * N * 12LL, RAW_POS, static_cast<uint32_t>(N) * 12u);
    Med128BatchState st;
    Med128InitBatchState(st, idxGm, distGm, numGm, N, K, g0, g1);
    Med128InitStaticTables(st.nPad);
    for (int32_t b = bStart; b <= bEnd; ++b) {
        int32_t i0 = (b == bStart) ? static_cast<int32_t>(g0 - static_cast<int64_t>(b) * N) : 0;
        int32_t i1 = (b == bEnd) ? static_cast<int32_t>(g1 - static_cast<int64_t>(b) * N) : N;
        if (i0 >= i1) continue;
        st.b = b;
        if (b > bStart) Med128ReloadBatch(boxGm, posGm, b, N);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        Med128PrepBatch(st, rc);
        for (int32_t iBase = i0; iBase < i1; iBase += st.qBatchMax) {
            if (Med128ProcessOneStrip(st, iBase, i1)) break;
        }
    }
    Med128FlushOut(idxGm, distGm, numGm, K, st.bufBaseG, st.bufCnt, g1);
    PipeBarrier<PIPE_ALL>();
}

}  // namespace neighbor_v5

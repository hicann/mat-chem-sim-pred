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

static __aicore__ __attribute__((always_inline)) inline void Med128GuardedBuildCandMasks(
    const FastBox& fb, const Med128Ctx& ctx)
{
    using namespace med128_ub;
    int32_t qb = ctx.qb, nPad = ctx.nPad;
    int32_t totSlots = qb * nPad;
    uint8_t totReps = static_cast<uint8_t>(totSlots >> 6);
    uint8_t mU16Reps = static_cast<uint8_t>(((totSlots >> 3) + 255) >> 8);
    int32_t nWords = nPad >> 5;
    __ubuf__ uint32_t* rowCandM = UbU32(UB_ROW_CANDM);
    __ubuf__ int32_t* rowCandCnt = UbI32(UB_ROW_VCNT);
    if (ctx.survOnly) {
        const __ubuf__ uint32_t* pSurvW = UbU32(CMP_SURV);
        for (int32_t q = 0; q < qb; ++q) {
            for (int32_t w = 0; w < nWords; ++w) rowCandM[q * 4 + w] = pSurvW[q * nWords + w];
        }
        return;
    }
    set_mask_norm();
    ResetMaskAll();
    vcmpvs_lt(UbU8(CMP_EXP), UbF32(W6), static_cast<float>(fb.rcGuard2), totReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16(CMP_EXP), UbU16(CMP_EXP), UbU16(CMP_HALF), mU16Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP_EXP), UbU16(CMP_EXP), UbU16(CMP_NOTSELF), mU16Reps, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const __ubuf__ uint32_t* pCandW = UbU32(CMP_EXP);
    for (int32_t q = 0; q < qb; ++q) {
        int32_t c = 0;
        for (int32_t w = 0; w < nWords; ++w) {
            uint32_t mw = pCandW[q * nWords + w];
            rowCandM[q * 4 + w] = mw;
            c += FastPop32(mw);
        }
        rowCandCnt[q] = c;
    }
}

static __aicore__ __attribute__((always_inline)) inline void Med128GuardedSliceWindow(
    int32_t qStart, int32_t qb, int32_t& qEnd, int32_t& flatTot, int32_t& stride)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowCandCnt = UbI32(UB_ROW_VCNT);
    __ubuf__ int32_t* rowOff = UbI32(UB_ROW_OFF);
    qEnd = qStart;
    flatTot = 0;
    int32_t maxRowC = 0;
    while (qEnd < qb) {
        int32_t c = rowCandCnt[qEnd];
        int32_t pad8 = (c + 7) & ~7;
        int32_t newMax = c > maxRowC ? c : maxRowC;
        int32_t newStr = (newMax <= 32) ? 32 : ((newMax <= 64) ? 64 : 128);
        if (qEnd > qStart && (flatTot + pad8 > 1024 || (qEnd - qStart + 1) * newStr > 1536)) break;
        rowOff[qEnd - qStart] = flatTot;
        maxRowC = newMax;
        flatTot += pad8;
        ++qEnd;
        if (flatTot >= 1024) break;
    }
    stride = (maxRowC <= 32) ? 32 : ((maxRowC <= 64) ? 64 : 128);
}

static __aicore__ __attribute__((always_inline)) inline void Med128GuardedGatherAndRefine(
    FastBox& fb, const Med128Ctx& ctx, int32_t qStart, int32_t qCnt, int32_t flatTot)
{
    using namespace med128_ub;
    const __ubuf__ uint32_t* rowCandM = UbU32(UB_ROW_CANDM);
    const __ubuf__ int32_t* rowCandCnt = UbI32(UB_ROW_VCNT);
    const __ubuf__ int32_t* rowOff = UbI32(UB_ROW_OFF);
    int32_t nWords = ctx.nPad >> 5;
    for (int32_t q = 0; q < qCnt; ++q) {
        __ubuf__ uint32_t* pM = UbU32(CMP_EXP + static_cast<uint32_t>(q) * 32u);
        for (int32_t w = 0; w < nWords; ++w) pM[w] = rowCandM[(qStart + q) * 4 + w];
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    uint8_t fReps = static_cast<uint8_t>((flatTot + 63) >> 6);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(RF_FI), 0, fReps, 1, 1, 8, 8);
    vector_dup(UbI32(RF_FJ), 0, fReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(ctx.nPad));
    for (int32_t q = 0; q < qCnt; ++q) {
        if (rowCandCnt[qStart + q] <= 0) continue;
        uint32_t dOff = static_cast<uint32_t>(rowOff[q]) * 4u;
        vreducev2(UbU32(RF_FJ + dOff), UbU32(IDX_I32), UbU32(CMP_EXP + static_cast<uint32_t>(q) * 32u), 1, 1, 0, 8, 0);
    }
    for (int32_t q = 0; q < qCnt; ++q) {
        int32_t mS = rowCandCnt[qStart + q];
        if (mS <= 0) continue;
        uint32_t dOff = static_cast<uint32_t>(rowOff[q]) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(mS));
        vector_dup(UbI32(RF_FI + dOff), ctx.iBase + qStart + q, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    if (!fb.isOrtho && !ctx.didPreWrap48 && !ctx.hugeWrap) RefinePairs48TricFast(fb, flatTot);
    else RefinePairs48Ultra(fb, flatTot, ctx.didPreWrap48, ctx.halfBand48, ctx.hugeWrap);
}

static __aicore__ __attribute__((always_inline)) inline void Med128GuardedSortChunk(
    int32_t qStart, int32_t qCnt, int32_t flatTot, int32_t stride,
    uint8_t sRepsSort, uint8_t sMaskReps, uint32_t& dstD, uint32_t& dstI)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowCandCnt = UbI32(UB_ROW_VCNT);
    const __ubuf__ int32_t* rowOff = UbI32(UB_ROW_OFF);
    set_mask_norm();
    ResetMaskAll();
    uint8_t rReps = static_cast<uint8_t>((flatTot + 63) >> 6);
    vcmpvs_lt(UbU8(CMP2), UbF32(RF_OUTD), 3.4e38f, rReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A0), UbF32(RF_OUTD), -1.0f, rReps, 1, 1, 8, 8);
    vector_dup(UbU32(RF_A1), CMP2, 1, 1, 1, 8, 0);
    vector_dup(UbF32(W0), NegInfF(), sRepsSort, 1, 1, 8, 8);
    vector_dup(UbI32(W1), -1, sRepsSort, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(RF_A1));
    pipe_barrier(PIPE_V);
    vsel(UbF32(RF_A0), UbF32(RF_A0), UbF32(NEGINF), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(RF_FJ), UbF32(RF_FJ), UbF32(NEG1), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    set_mask_count();
    for (int32_t q = 0; q < qCnt; ++q) {
        int32_t mS = rowCandCnt[qStart + q];
        if (mS <= 0) continue;
        uint32_t sOff = static_cast<uint32_t>(rowOff[q]) * 4u;
        uint32_t dOff = static_cast<uint32_t>(q * stride) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(mS));
        vadds(UbF32(W0 + dOff), UbF32(RF_A0 + sOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(UbI32(W1 + dOff), UbI32(RF_FJ + sOff), 0, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SORT_B), UbF32(W0), UbU32(W1), qCnt * (stride >> 5));
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = SORT_B;
    if (stride == 64 || stride == 128) {
        MrgSortStride64Or128(SORT_B, SORT_A, qCnt, stride);
        sortedOff = SORT_A;
    }
    dstD = (sortedOff == SORT_A) ? W4 : W0;
    dstI = (sortedOff == SORT_A) ? W5 : W1;
    Med128UnpackAndDetectTies(sortedOff, dstD, dstI, W6, qCnt * stride, sRepsSort, sMaskReps, false, 0.0f);
}

static __aicore__ __attribute__((always_inline)) inline void Med128GuardedEmitChunk(
    Med128Ctx& ctx, int32_t qStart, int32_t qCnt, int32_t stride,
    uint32_t dstD, uint32_t dstI, bool anyTie)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* takeArr = UbI32(UB_NEW_VAL);
    if (ctx.vecPackK) {
        int32_t packed = 0;
        while (packed < qCnt) {
            int64_t nextG = static_cast<int64_t>(ctx.b) * ctx.N + ctx.iBase + qStart + packed;
            if (ctx.bufCnt == ctx.maxOutAtoms) {
                Med128FlushOut(ctx.idxGm, ctx.distGm, ctx.numGm, ctx.K, ctx.bufBaseG, ctx.bufCnt, nextG);
            }
            int32_t takeC = qCnt - packed;
            if (takeC > ctx.maxOutAtoms - ctx.bufCnt) takeC = ctx.maxOutAtoms - ctx.bufCnt;
            uint32_t oByte = static_cast<uint32_t>(ctx.bufCnt * ctx.K) * 4u;
            uint32_t sByte = static_cast<uint32_t>(packed * stride) * 4u;
            PackBatchedStrideToK(OUT_IDX + oByte, OUT_DIST + oByte, dstI + sByte, dstD + sByte, takeC, ctx.K, stride);
            for (int32_t s = 0; s < takeC; ++s) UbI32(OUT_NUM)[ctx.bufCnt + s] = takeArr[packed + s];
            ctx.bufCnt += takeC;
            packed += takeC;
            if (ctx.bufCnt == ctx.maxOutAtoms) {
                Med128FlushOut(ctx.idxGm, ctx.distGm, ctx.numGm, ctx.K, ctx.bufBaseG, ctx.bufCnt, nextG + takeC);
            }
        }
        return;
    }
    if (anyTie) { SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); }
    const __ubuf__ float* sd = UbF32(dstD);
    const __ubuf__ int32_t* si = UbI32(dstI);
    float pinf = PosInfF();
    for (int32_t q = 0; q < qCnt; ++q) {
        if (ctx.bufCnt == ctx.maxOutAtoms) {
            Med128FlushOut(ctx.idxGm, ctx.distGm, ctx.numGm, ctx.K, ctx.bufBaseG, ctx.bufCnt,
                           static_cast<int64_t>(ctx.b) * ctx.N + ctx.iBase + qStart + q);
        }
        int32_t take = takeArr[q];
        __ubuf__ int32_t* oi = UbI32(OUT_IDX) + ctx.bufCnt * ctx.K;
        __ubuf__ float* od = UbF32(OUT_DIST) + ctx.bufCnt * ctx.K;
        for (int32_t k = 0; k < take; ++k) { oi[k] = si[q * stride + k]; od[k] = sd[q * stride + k]; }
        for (int32_t k = take; k < ctx.K; ++k) { oi[k] = -1; od[k] = pinf; }
        UbI32(OUT_NUM)[ctx.bufCnt] = take;
        ++ctx.bufCnt;
    }
}

__attribute__((noinline)) __aicore__ inline void Med128GuardedRefine(FastBox& fb, Med128Ctx& ctx)
{
    using namespace med128_ub;
    Med128GuardedBuildCandMasks(fb, ctx);
    if ((ctx.didFastWrap || fb.highCond || (!ctx.survOnly && fb.anyNeedHalf)) && !ctx.didPreWrap48) {
        Med128EnsurePreWrap48(fb, ctx);
    }
    int32_t qStart = 0;
    while (qStart < ctx.qb) {
        int32_t qEnd = qStart, flatTot = 0, stride = 32;
        Med128GuardedSliceWindow(qStart, ctx.qb, qEnd, flatTot, stride);
        int32_t qCnt = qEnd - qStart;
        if (flatTot == 0) {
            Med128EmptyStripFill(ctx.idxGm, ctx.distGm, ctx.numGm, ctx.b, ctx.N, ctx.K,
                                 ctx.iBase + qStart, qCnt, ctx.maxOutAtoms, ctx.bufBaseG, ctx.bufCnt);
            qStart = qEnd;
            continue;
        }
        int32_t sSlots = qCnt * stride;
        uint8_t sRepsSort = static_cast<uint8_t>((sSlots + 63) >> 6);
        uint8_t sMaskReps = static_cast<uint8_t>(((sSlots >> 3) + 255) >> 8);
        if (sMaskReps == 0) sMaskReps = 1;
        Med128GuardedGatherAndRefine(fb, ctx, qStart, qCnt, flatTot);
        uint32_t dstD = W0, dstI = W1;
        Med128GuardedSortChunk(qStart, qCnt, flatTot, stride, sRepsSort, sMaskReps, dstD, dstI);
        __ubuf__ int32_t* takeArr = UbI32(UB_NEW_VAL);
        bool anyTie = false;
        for (int32_t q = 0; q < qCnt; ++q) {
            int32_t vCnt = 0;
            bool rowTie = false;
            Med128ReadValidAndTieRow(q, stride, vCnt, rowTie);
            takeArr[q] = vCnt < ctx.K ? vCnt : ctx.K;
            if (rowTie) anyTie = true;
        }
        if (anyTie) {
            uint32_t gPad = (dstD == W0) ? 0x10000u : 0x1C000u;
            uint32_t sa = (dstD == W0) ? 0x13000u : 0xA000u;
            uint32_t sb = (dstD == W0) ? 0x16000u : 0x10000u;
            BreakExactTiesPipeV(dstD, dstI, gPad, 0x22000u, 0x24000u, 0x26000u, sa, sb, qCnt, stride);
        }
        Med128GuardedEmitChunk(ctx, qStart, qCnt, stride, dstD, dstI, anyTie);
        qStart = qEnd;
    }
    set_mask_norm();
    ResetMaskAll();
}

}  // namespace neighbor_v5

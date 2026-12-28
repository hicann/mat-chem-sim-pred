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

__attribute__((noinline)) __aicore__ inline void Med128EnsurePreWrap48(FastBox& fb, Med128Ctx& ctx)
{
    using namespace med128_ub;
    if (ctx.didPreWrap48) return;
    int32_t N = ctx.N;
    uint8_t nReps = ctx.nReps;
    set_mask_norm();
    ResetMaskAll();
    Deinterleave3F32(RAW_POS, PXH, PYH, PZH, M0, M1, M2, N);
    if (nReps * 64 > N) {
        int32_t lastBlk = static_cast<int32_t>(nReps) * 64 - 64;
        uint64_t tailM = (~0ULL) << static_cast<uint32_t>(N - lastBlk);
        set_vector_mask(0ULL, tailM);
        uint32_t tOff = static_cast<uint32_t>(lastBlk) * 4u;
        vector_dup(UbF32(PXH + tOff), 0.0f, 1, 1, 1, 8, 8);
        vector_dup(UbF32(PYH + tOff), 0.0f, 1, 1, 1, 8, 8);
        vector_dup(UbF32(PZH + tOff), 0.0f, 1, 1, 1, 8, 8);
        ResetMaskAll();
        pipe_barrier(PIPE_V);
    }
    PreWrapBufs pwb = {
        PXH, PYH, PZH, PXH, PYH, PZH, PXL, PYL, PZL,
        UH0, UH1, UH2, UL0, UL1, UL2,
        RF_FI, RF_FJ, RF_IBYTE, RF_JBYTE, RF_OUTD, RF_DXH,
        RF_DYH, RF_DZH, RF_DXL, RF_DYL, RF_DZL, RF_K0, CMP_SCR
    };
    PreWrapAtoms48PipeV(fb, pwb, N, nReps, ctx.halfBand48, ctx.hugeWrap);
    Med128BrcbPosAndU(fb.isOrtho, ctx.nPad);
    pipe_barrier(PIPE_V);
    ctx.didPreWrap48 = true;
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieGatherAndRefine(
    FastBox& fb, const Med128Ctx& ctx, int32_t aStart, int32_t qCnt, int32_t flatTot)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    const __ubuf__ int32_t* actRows = UbI32(UB_ACT_ROWS);
    const __ubuf__ int32_t* rowOff = UbI32(UB_ROW_OFF);
    uint8_t fReps = static_cast<uint8_t>((flatTot + 63) >> 6);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(RF_FI), 0, fReps, 1, 1, 8, 8);
    vector_dup(UbI32(RF_FJ), 0, fReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    for (int32_t c = 0; c < qCnt; ++c) {
        int32_t q = actRows[aStart + c];
        int32_t m = rowHi[q];
        uint32_t dOff = static_cast<uint32_t>(rowOff[c]) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(m));
        vector_dup(UbI32(RF_FI + dOff), ctx.iBase + q, 1, 1, 1, 8, 8);
        vadds(UbI32(RF_FJ + dOff), UbI32(W1 + static_cast<uint32_t>(q * ctx.rowStride) * 4u), 0, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    if (!fb.isOrtho && !ctx.didPreWrap48 && !ctx.hugeWrap) {
        RefinePairs48TricFast(fb, flatTot);
    } else {
        RefinePairs48Ultra(fb, flatTot, ctx.didPreWrap48, ctx.halfBand48, ctx.hugeWrap);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieMaskValid(int32_t flatTot)
{
    using namespace med128_ub;
    set_mask_norm();
    ResetMaskAll();
    uint8_t rReps = static_cast<uint8_t>((flatTot + 63) >> 6);
    vcmpvs_lt(UbU8(CMP2), UbF32(RF_OUTD), 3.4e38f, rReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A2), UbF32(RF_OUTD), -1.0f, rReps, 1, 1, 8, 8);
    vector_dup(UbU32(RF_A3), CMP2, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32(RF_A3));
    pipe_barrier(PIPE_V);
    vsel(UbF32(RF_A2), UbF32(RF_A2), UbF32(NEGINF), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(RF_A1), UbF32(RF_FJ), UbF32(NEG1), rReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieSortBatch(
    int32_t aStart, int32_t qCnt, int32_t flatTot, int32_t stride,
    uint8_t sRepsSort, uint8_t sMaskReps)
{
    using namespace med128_ub;
    constexpr uint32_t SD_IN = 0x10000u, SI_IN = 0x11800u;
    constexpr uint32_t SA_TMP = 0x13000u, SB_TMP = 0x16000u;
    constexpr uint32_t SD_OUT = 0x19000u, SI_OUT = 0x1A800u, SD_SH = 0x1C000u;
    static_assert(SD_SH + 6144u <= W7, "DenseTie scratch overlaps W7");
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    const __ubuf__ int32_t* actRows = UbI32(UB_ACT_ROWS);
    const __ubuf__ int32_t* rowOff = UbI32(UB_ROW_OFF);
    Med128DenseTieMaskValid(flatTot);
    vector_dup(UbF32(SD_IN), NegInfF(), sRepsSort, 1, 1, 8, 8);
    vector_dup(UbI32(SI_IN), -1, sRepsSort, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    for (int32_t c = 0; c < qCnt; ++c) {
        int32_t m = rowHi[actRows[aStart + c]];
        uint32_t sOff = static_cast<uint32_t>(rowOff[c]) * 4u;
        uint32_t dOff = static_cast<uint32_t>(c * stride) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(m));
        vadds(UbF32(SD_IN + dOff), UbF32(RF_A2 + sOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(UbI32(SI_IN + dOff), UbI32(RF_A1 + sOff), 0, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    vbitsort(UbF32(SA_TMP), UbF32(SD_IN), UbU32(SI_IN), qCnt * (stride >> 5));
    pipe_barrier(PIPE_V);
    uint32_t sortedOff = SA_TMP;
    if (stride == 64 || stride == 128) {
        MrgSortStride64Or128(SA_TMP, SB_TMP, qCnt, stride);
        sortedOff = SB_TMP;
    }
    Med128UnpackAndDetectTies(sortedOff, SD_OUT, SI_OUT, SD_SH, qCnt * stride, sRepsSort, sMaskReps, false, 0.0f);
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieScatterBack(
    Med128Ctx& ctx, int32_t aStart, int32_t qCnt, int32_t stride, bool anyRej)
{
    using namespace med128_ub;
    constexpr uint32_t SD_OUT = 0x19000u, SI_OUT = 0x1A800u;
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    const __ubuf__ int32_t* actRows = UbI32(UB_ACT_ROWS);
    __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    const __ubuf__ int32_t* newValArr = UbI32(UB_NEW_VAL);
    set_mask_count();
    for (int32_t c = 0; c < qCnt; ++c) {
        int32_t q = actRows[aStart + c];
        int32_t m = rowHi[q];
        uint32_t sOff = static_cast<uint32_t>(c * stride) * 4u;
        uint32_t dOff = static_cast<uint32_t>(q * ctx.rowStride) * 4u;
        set_vector_mask(0ULL, static_cast<uint64_t>(m));
        vadds(UbF32(W0 + dOff), UbF32(SD_OUT + sOff), 0.0f, 1, 1, 1, 8, 8);
        vadds(UbI32(W1 + dOff), UbI32(SI_OUT + sOff), 0, 1, 1, 1, 8, 8);
    }
    set_mask_norm();
    ResetMaskAll();
    pipe_barrier(PIPE_V);
    if (anyRej) {
        ctx.anyRej = true;
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float pinf = PosInfF();
        for (int32_t c = 0; c < qCnt; ++c) {
            int32_t q = actRows[aStart + c];
            int32_t m = rowHi[q], nv = newValArr[c];
            if (nv >= m) continue;
            int32_t oldVC = rowVCnt[q];
            __ubuf__ float* sd = UbF32(W0) + q * ctx.rowStride;
            __ubuf__ int32_t* si = UbI32(W1) + q * ctx.rowStride;
            int32_t dst = nv;
            for (int32_t k = m; k < oldVC; ++k) { sd[dst] = sd[k]; si[dst] = si[k]; ++dst; }
            for (int32_t k = dst; k < oldVC; ++k) { sd[k] = pinf; si[k] = -1; }
            rowVCnt[q] = dst;
        }
    } else if (!ctx.vecPackK) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieSliceWindow(
    int32_t aStart, int32_t nAct, int32_t& aEnd, int32_t& flatTot, int32_t& stride)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    const __ubuf__ int32_t* actRows = UbI32(UB_ACT_ROWS);
    __ubuf__ int32_t* rowOff = UbI32(UB_ROW_OFF);
    aEnd = aStart;
    flatTot = 0;
    int32_t maxHi = 0;
    while (aEnd < nAct) {
        int32_t m = rowHi[actRows[aEnd]];
        int32_t pad8 = (m + 7) & ~7;
        int32_t newMax = m > maxHi ? m : maxHi;
        int32_t newStr = (newMax <= 32) ? 32 : ((newMax <= 64) ? 64 : 128);
        if (aEnd > aStart && (flatTot + pad8 > 1024 || (aEnd - aStart + 1) * newStr > 1536)) break;
        rowOff[aEnd - aStart] = flatTot;
        flatTot += pad8;
        maxHi = newMax;
        ++aEnd;
    }
    stride = (maxHi <= 32) ? 32 : ((maxHi <= 64) ? 64 : 128);
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieCollectActive(
    int32_t qb, int32_t K, int32_t& nAct, bool& allFullTopK)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    const __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    __ubuf__ int32_t* actRows = UbI32(UB_ACT_ROWS);
    nAct = 0;
    allFullTopK = true;
    for (int32_t q = 0; q < qb; ++q) {
        int32_t hi = rowHi[q];
        if (hi > 0) {
            actRows[nAct++] = q;
            int32_t needK = rowVCnt[q] < K ? rowVCnt[q] : K;
            if (hi < needK) allFullTopK = false;
        } else {
            allFullTopK = false;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Med128DenseTieScanWindow(
    int32_t aStart, int32_t qCnt, int32_t stride, bool& anyTie, bool& anyRej)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    const __ubuf__ int32_t* actRows = UbI32(UB_ACT_ROWS);
    __ubuf__ int32_t* newValArr = UbI32(UB_NEW_VAL);
    anyTie = false;
    anyRej = false;
    for (int32_t c = 0; c < qCnt; ++c) {
        int32_t m = rowHi[actRows[aStart + c]], nv = 0;
        bool rowTie = false;
        Med128ReadValidAndTieRow(c, stride, nv, rowTie);
        if (nv > m) nv = m;
        newValArr[c] = nv;
        if (nv < m) anyRej = true;
        if (rowTie) anyTie = true;
    }
}

__attribute__((noinline)) __aicore__ inline bool Med128DenseTieRefine(
    FastBox& fb, Med128Ctx& ctx)
{
    using namespace med128_ub;
    constexpr uint32_t SA_TMP = 0x13000u, SB_TMP = 0x16000u;
    constexpr uint32_t SD_OUT = 0x19000u, SI_OUT = 0x1A800u;
    if (ctx.didFastWrap && !ctx.didPreWrap48) Med128EnsurePreWrap48(fb, ctx);
    ctx.anyRej = false;
    int32_t nAct = 0;
    bool allFullTopK = true;
    Med128DenseTieCollectActive(ctx.qb, ctx.K, nAct, allFullTopK);
    int32_t aStart = 0;
    while (aStart < nAct) {
        int32_t aEnd = aStart, flatTot = 0, stride = 32;
        Med128DenseTieSliceWindow(aStart, nAct, aEnd, flatTot, stride);
        int32_t qCnt = aEnd - aStart;
        int32_t sSlots = qCnt * stride;
        uint8_t sRepsSort = static_cast<uint8_t>((sSlots + 63) >> 6);
        uint8_t sMaskReps = static_cast<uint8_t>(((sSlots >> 3) + 255) >> 8);
        if (sMaskReps == 0) sMaskReps = 1;
        Med128DenseTieGatherAndRefine(fb, ctx, aStart, qCnt, flatTot);
        Med128DenseTieSortBatch(aStart, qCnt, flatTot, stride, sRepsSort, sMaskReps);
        bool anyTie = false, anyRej = false;
        Med128DenseTieScanWindow(aStart, qCnt, stride, anyTie, anyRej);
        if (anyTie) BreakExactTiesPipeV(SD_OUT, SI_OUT, 0x10000u, 0x22000u, 0x24000u, 0x26000u, SA_TMP, SB_TMP, qCnt, stride);
        if (aStart == 0 && aEnd == nAct && nAct == ctx.qb && allFullTopK && ctx.vecPackK && !anyRej) {
            uint32_t oByte = static_cast<uint32_t>(ctx.bufCnt * ctx.K) * 4u;
            PackBatchedStrideToK(OUT_IDX + oByte, OUT_DIST + oByte, SI_OUT, SD_OUT, ctx.qb, ctx.K, stride);
            pipe_barrier(PIPE_V);
            return true;
        }
        Med128DenseTieScatterBack(ctx, aStart, qCnt, stride, anyRej);
        aStart = aEnd;
    }
    return false;
}

}  // namespace neighbor_v5

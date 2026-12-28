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

#include "cgtp_mix_phase1_helpers.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct Phase1LoopCtx {
    Phase1State st;
    __gm__ uint8_t* ws;
    uint32_t kcP8;
    uint16_t abStoreGap;
    uint32_t rnStatIdx[2];
    uint32_t prevRowG[8];
    uint32_t prevNr[8];
    float tileMaxRing[8];
    bool pendingScan[2];
    uint32_t scanRowG[2];
    uint32_t scanRnIdx[2];
};

static __attribute__((always_inline)) __aicore__ inline void Phase1HarvestOneStat(
    Phase1LoopCtx& ctx, uint32_t s) {
    if (s == 0U) wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    else         wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    ctx.st.rnStatReady[s] = false;
    uint32_t idx = ctx.rnStatIdx[s];
    __ubuf__ float* rs = UbAt<float>(UB_RN_STAT_R) + idx * 32U;
    float mx0 = rs[0], mx1 = rs[1], rnSum = rs[16] + rs[17];
    float mx = (mx0 > mx1) ? mx0 : mx1;
    bool fin = (rnSum == rnSum) && (rnSum < 3.402823466e+38f) &&
               (mx0 > 0.0f) && (mx1 > 0.0f) && (mx <= 0.125f * rnSum);
    ctx.tileMaxRing[idx] = fin ? mx : 0.0f;
}

static __attribute__((always_inline)) __aicore__ inline void Phase1HarvestStats(
    Phase1LoopCtx& ctx, uint32_t slot, bool doCheck, uint32_t chkIdx) {
    if (ctx.st.rnStatReady[slot]) Phase1HarvestOneStat(ctx, slot);
    if (!doCheck) return;
    if (ctx.st.rnStatReady[0] && ctx.rnStatIdx[0] == chkIdx) Phase1HarvestOneStat(ctx, 0U);
    if (ctx.st.rnStatReady[1] && ctx.rnStatIdx[1] == chkIdx) Phase1HarvestOneStat(ctx, 1U);
}

static __attribute__((always_inline)) __aicore__ inline void Phase1PrefetchNextAB(
    const Params& p, const Phase1LoopCtx& ctx, uint32_t step) {
    if (step + 1U >= ctx.st.numTiles) return;
    uint32_t nextSlot = (step + 1U) & 1U;
    uint32_t r0N = ctx.st.cRowStart + ((step + 1U) << 8);
    uint32_t mrN = (ctx.st.cRowStart + ctx.st.cRows - r0N < 256U) ? (ctx.st.cRowStart + ctx.st.cRows - r0N) : 256U;
    uint32_t nrN = (mrN > ctx.st.myOff) ? ((mrN - ctx.st.myOff < 128U) ? (mrN - ctx.st.myOff) : 128U) : 0U;
    if (nrN == 0U) return;
    if (step >= 1U) {
        if (nextSlot == 0U) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        else                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    }
    uint32_t rowGN = r0N + ctx.st.myOff;
    LoadBytesB32(UbAt<float>((nextSlot == 0U) ? UB_AIN0 : UB_AIN1), ctx.st.aGm + static_cast<uint64_t>(rowGN) * p.ca, nrN * p.ca * 4U);
    LoadBytesB32(UbAt<float>((nextSlot == 0U) ? UB_BIN0 : UB_BIN1), ctx.st.bGm + static_cast<uint64_t>(rowGN) * p.cb, nrN * p.cb * 4U);
    if (nextSlot == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    else                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
}

static __attribute__((always_inline)) __aicore__ inline void Phase1ComputeAbAndRn2(
    Phase1LoopCtx& ctx, uint32_t slot, uint32_t rnIdx, uint32_t prodNr, uint8_t sqReps) {
    uint32_t abAddr = (slot == 0U) ? UB_AB0 : UB_AB1;
    uint8_t nr8 = static_cast<uint8_t>(prodNr);
    vbrcb(UbAt<uint32_t>(abAddr), UbAt<uint32_t>(UB_APAD), 1, 8, nr8);
    vmul(UbAt<float>(UB_SQ_A), UbAt<float>(UB_APAD), UbAt<float>(UB_APAD), sqReps, 1, 1, 1, 8, 8, 8);
    vmul(UbAt<float>(UB_SQ_B), UbAt<float>(UB_BPAD), UbAt<float>(UB_BPAD), sqReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbAt<float>(abAddr), UbAt<float>(abAddr), UbAt<float>(UB_BPAD), nr8, 1, 1, 0, 8, 8, 1);
    vcgadd(UbAt<float>(UB_NORMA), UbAt<float>(UB_SQ_A), sqReps, 1, 1, 8);
    vcgadd(UbAt<float>(UB_NORMB), UbAt<float>(UB_SQ_B), sqReps, 1, 1, 8);
    if (slot == 0U) set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    else            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    pipe_barrier(PIPE_V);

    __ubuf__ float* rn2_s = UbAt<float>(UB_RN2_RING) + rnIdx * 128U;
    vmul(rn2_s, UbAt<float>(UB_NORMA), UbAt<float>(UB_NORMB), (prodNr > 64U) ? 2U : 1U, 1, 1, 1, 8, 8, 8);
    if (prodNr == 128U) {
        __ubuf__ float* rsDst = UbAt<float>(UB_RN_STAT_R) + rnIdx * 32U;
        pipe_barrier(PIPE_V);
        vcmax(rsDst, rn2_s, 2, 1, 1, 8, Order_t::ONLY_VALUE);
        vcadd(rsDst + 16U, rn2_s, 2, 1, 1, 8, 0);
        if (slot == 0U) set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        else            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        ctx.st.rnStatReady[slot] = true;
        ctx.rnStatIdx[slot] = rnIdx;
    }
}

static __attribute__((always_inline)) __aicore__ inline uint32_t Phase1ProduceTile(
    const Params& p, Phase1LoopCtx& ctx, uint32_t step, uint32_t slot) {
    uint32_t rnIdx = step & 7U;
    ctx.tileMaxRing[rnIdx] = 0.0f;
    Phase1PrefetchNextAB(p, ctx, step);
    uint32_t r0 = ctx.st.cRowStart + (step << 8);
    uint32_t mr = (ctx.st.cRowStart + ctx.st.cRows - r0 < 256U) ? (ctx.st.cRowStart + ctx.st.cRows - r0) : 256U;
    uint32_t prodNr = (mr > ctx.st.myOff) ? ((mr - ctx.st.myOff < 128U) ? (mr - ctx.st.myOff) : 128U) : 0U;
    ctx.prevRowG[rnIdx] = r0 + ctx.st.myOff;
    ctx.prevNr[rnIdx] = prodNr;
    if (prodNr == 0U) return 0U;

    uint8_t sqReps = static_cast<uint8_t>((prodNr + 7U) >> 3);
    if (slot == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    else            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    VecMask64();
    vgather(UbAt<uint32_t>(UB_APAD), UbAt<uint32_t>(UB_IDX_A), (slot == 0U) ? UB_AIN0 : UB_AIN1, 8, sqReps);
    vgather(UbAt<uint32_t>(UB_BPAD), (p.ca == p.cb) ? UbAt<uint32_t>(UB_IDX_A) : UbAt<uint32_t>(UB_IDX_B),
            (slot == 0U) ? UB_BIN0 : UB_BIN1, 8, sqReps);
    if (step + 2U < ctx.st.numTiles) {
        uint32_t r0N2 = ctx.st.cRowStart + ((step + 2U) << 8);
        uint32_t mrN2 = (ctx.st.cRowStart + ctx.st.cRows - r0N2 < 256U) ? (ctx.st.cRowStart + ctx.st.cRows - r0N2) : 256U;
        if (mrN2 > ctx.st.myOff) ReleaseAbSlotFlag(true, slot);
    }
    if (slot == 0U && ctx.st.hasPendingStore0) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); ctx.st.hasPendingStore0 = false; }
    if (slot == 1U && ctx.st.hasPendingStore1) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); ctx.st.hasPendingStore1 = false; }
    pipe_barrier(PIPE_V);
    Phase1ComputeAbAndRn2(ctx, slot, rnIdx, prodNr, sqReps);
    return prodNr;
}

static __attribute__((always_inline)) __aicore__ inline void Phase1StoreWsAb(
    Phase1LoopCtx& ctx, uint32_t step, uint32_t slot, uint32_t prodNr) {
    uint32_t abAddr = (slot == 0U) ? UB_AB0 : UB_AB1;
    if (slot == 0U) wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    else            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    __gm__ float* wsAbDst = reinterpret_cast<__gm__ float*>(ctx.ws + ((step & 3U) << 16)) +
                            static_cast<uint64_t>(ctx.st.myOff) * ctx.kcP8;
    if (ctx.kcP8 == 64U) {
        StoreBytesB32(wsAbDst, UbAt<float>(abAddr), prodNr * 256U);
    } else {
        copy_ubuf_to_gm_align_b32(wsAbDst, UbAt<float>(abAddr), 0, static_cast<uint16_t>(prodNr),
                                  ctx.kcP8 * 4U, 0, 0, ctx.abStoreGap, 0);
    }
    if (slot == 0U) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); ctx.st.hasPendingStore0 = true; }
    else            { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); ctx.st.hasPendingStore1 = true; }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1ScanHalfWords(
    const __ubuf__ uint64_t* m1, uint32_t nW128, uint64_t tailMask128,
    uint64_t metaH, uint32_t rowBase, uint32_t slotRn, uint32_t& qCnt, bool unroll4) {
    uint32_t w = 0U;
    if (unroll4) {
        for (; w + 4U <= nW128; w += 4U) {
            uint64_t f0 = ~m1[w + 0U], f1 = ~m1[w + 1U], f2 = ~m1[w + 2U], f3 = ~m1[w + 3U];
            if (w + 4U == nW128) f3 &= tailMask128;
            if ((f0 | f1 | f2 | f3) != 0ULL) qCnt = Push4WordsV4(f0, f1, f2, f3, metaH | w, rowBase, slotRn, qCnt);
        }
    }
    for (; w < nW128; ++w) {
        uint64_t failBits = (~m1[w]) & ((w + 1U < nW128) ? ~0ULL : tailMask128);
        if (failBits) qCnt = Push4WordsV4(failBits, 0ULL, 0ULL, 0ULL, metaH | w, rowBase, slotRn, qCnt);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1ScanPendingSlot(
    const Params& p, Phase1LoopCtx& ctx, uint32_t scanSlot, uint32_t& qCnt,
    uint32_t mode, uint32_t step, bool doProd, bool doCheck, uint32_t chkIdx) {
    if (!ctx.pendingScan[scanSlot]) return;
    if (scanSlot == 0U) wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    else                wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    ctx.pendingScan[scanSlot] = false;
    uint32_t sRowG = ctx.scanRowG[scanSlot], sRnIdx = ctx.scanRnIdx[scanSlot];
    __ubuf__ uint8_t* mskSc = UbAt<uint8_t>((scanSlot == 0U) ? UB_CMP_MSK1_0 : UB_CMP_MSK1_1);
    uint32_t slotRn = scanSlot | (sRnIdx << 2) | (ctx.st.halfTotal128 << 8);
    uint64_t metaBase = (static_cast<uint64_t>(p.width) << 16) | (static_cast<uint64_t>(ctx.st.invWidth) << 24);
    for (uint32_t h = 0U; h < 2U; ++h) {
        Phase1ScanHalfWords(reinterpret_cast<const __ubuf__ uint64_t*>(mskSc + h * 256U),
                            ctx.st.nW128, ctx.st.tailMask128,
                            metaBase | (static_cast<uint64_t>(h) << 48), sRowG + (h << 6), slotRn, qCnt, mode == 0U);
        if (qCnt >= Q_PK_CAP - 1600U) {
            __ubuf__ float* y2Sc = UbAt<float>((scanSlot == 0U) ? UB_Y2_0 : UB_Y2_1);
            uint32_t chkRowG = (mode == 0U) ? ctx.prevRowG[chkIdx] : 0U;
            uint32_t chkNr   = (mode == 0U) ? ctx.prevNr[chkIdx]   : 0U;
            Phase1OverflowFlush(p, ctx.st, qCnt, mode, step, doProd, doCheck, chkRowG, chkNr, sRowG, h, 2U, y2Sc);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1CheckTile(
    const Params& p, Phase1LoopCtx& ctx, uint32_t step, uint32_t chkSlot,
    uint32_t chkIdx, bool doProd, uint32_t& qCnt) {
    uint32_t cnr = ctx.prevNr[chkIdx], cRowG = ctx.prevRowG[chkIdx];
    __ubuf__ float*   y2Cur  = UbAt<float>((chkSlot == 0U) ? UB_Y2_0 : UB_Y2_1);
    __ubuf__ uint8_t* mskCur = UbAt<uint8_t>((chkSlot == 0U) ? UB_CMP_MSK1_0 : UB_CMP_MSK1_1);
    float tMax = ctx.tileMaxRing[chkIdx];

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    VecMask64();
    uint8_t allYReps = static_cast<uint8_t>((cnr * p.width + 63U) >> 6);
    vmul(y2Cur, UbAt<float>(UB_OUT_T), UbAt<float>(UB_OUT_T), allYReps, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    ctx.st.hasPendingOutRead = true;

    if (cnr == 128U && tMax > 0.0f) {
        uint8_t wReps = static_cast<uint8_t>(ctx.st.nW128);
        __ubuf__ float* tv1_p = UbAt<float>(UB_TV1);
        vmuls(tv1_p, UbAt<float>(UB_TH1_AOS), tMax, wReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpv_ge(mskCur,        y2Cur,                      tv1_p, wReps, 1, 1, 1, 8, 8, 8);
        vcmpv_ge(mskCur + 256U, y2Cur + ctx.st.halfTotal128, tv1_p, wReps, 1, 1, 1, 8, 8, 8);
        if (chkSlot == 0U) set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        else               set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        ctx.pendingScan[chkSlot] = true;
        ctx.scanRowG[chkSlot] = cRowG;
        ctx.scanRnIdx[chkSlot] = chkIdx;
    } else {
        Phase1SlowCheck(p, ctx.st, qCnt, step, doProd, cRowG, cnr, chkIdx, y2Cur, mskCur);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1InitCtx(
    Phase1LoopCtx& ctx, const __gm__ float* aGm, const __gm__ float* bGm, const __gm__ float* wGm,
    __gm__ float* outGm, __gm__ uint8_t* wsAll, const Params& p,
    uint32_t cid, uint32_t sub, uint32_t cRowStart, uint32_t cRows) {
    uint32_t op = (p.width <= 8U) ? 8U : ((p.width <= 16U) ? 16U : 32U);
    uint32_t halfTotal128 = 64U * p.width, remBits128 = halfTotal128 & 63U;
    ctx.st = {
        aGm, bGm, wGm, outGm, cRowStart, cRows, (cRows + 255U) >> 8,
        (sub == 0U) ? 0U : 128U, op, (65536U + p.width - 1U) / p.width,
        halfTotal128, (halfTotal128 + 63U) >> 6,
        (remBits128 == 0U) ? ~0ULL : ((1ULL << remBits128) - 1ULL),
        static_cast<uint8_t>(op >> 3), (p.ca >= 5U || p.cb >= 5U),
        false, false, false, {false, false}
    };
    ctx.ws = wsAll + static_cast<uint64_t>(cid) * CLUSTER_WS_BYTES;
    ctx.kcP8 = Align16(p.ca * 8U);
    ctx.abStoreGap = static_cast<uint16_t>((64U - ctx.kcP8) >> 3);
    ctx.rnStatIdx[0] = 0U; ctx.rnStatIdx[1] = 0U;
    ctx.pendingScan[0] = false; ctx.pendingScan[1] = false;
    ctx.scanRowG[0] = 0U; ctx.scanRowG[1] = 0U;
    ctx.scanRnIdx[0] = 0U; ctx.scanRnIdx[1] = 0U;
    for (uint32_t i = 0U; i < 8U; ++i) { ctx.prevRowG[i] = 0U; ctx.prevNr[i] = 0U; ctx.tileMaxRing[i] = 0.0f; }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1StepPipeline(
    const Params& p, Phase1LoopCtx& ctx, uint32_t step, uint32_t chkOff, uint32_t& qCnt) {
    bool doProd  = (step < ctx.st.numTiles);
    bool doCheck = (step >= chkOff) && ((step - chkOff) < ctx.st.numTiles);
    uint32_t chkT = doCheck ? (step - chkOff) : 0U;
    uint32_t slot = step & 1U, chkSlot = chkT & 1U, chkIdx = chkT & 7U;
    Phase1HarvestStats(ctx, slot, doCheck, chkIdx);
    uint32_t prodNr = doProd ? Phase1ProduceTile(p, ctx, step, slot) : 0U;
    if (doCheck) WaitDev69(chkT & 3U);
    if (doProd && prodNr > 0U) Phase1StoreWsAb(ctx, step, slot, prodNr);
    if (doProd) SyncMte3_03(step & 3U);
    if (doCheck && ctx.prevNr[chkIdx] > 0U) {
        if (ctx.st.hasPendingOutRead) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); ctx.st.hasPendingOutRead = false; }
        LoadBytesB32(UbAt<float>(UB_OUT_T), ctx.st.outGm + static_cast<uint64_t>(ctx.prevRowG[chkIdx]) * p.width,
                     ctx.prevNr[chkIdx] * p.width * 4U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    uint32_t prevScanSlot = doCheck ? (chkSlot ^ 1U) : slot;
    Phase1ScanPendingSlot(p, ctx, prevScanSlot, qCnt, 0U, step, doProd, doCheck, chkIdx);
    if (doCheck && ctx.prevNr[chkIdx] > 0U) Phase1CheckTile(p, ctx, step, chkSlot, chkIdx, doProd, qCnt);
}

static __attribute__((always_inline)) __aicore__ inline uint32_t CubeAivPhase1(
    const __gm__ float* aGm, const __gm__ float* bGm, const __gm__ float* wGm,
    __gm__ float* outGm, __gm__ uint8_t* wsAll,
    const Params& p, uint32_t cid, uint32_t sub, uint32_t cRowStart, uint32_t cRows) {
    Phase1LoopCtx ctx;
    Phase1InitCtx(ctx, aGm, bGm, wGm, outGm, wsAll, p, cid, sub, cRowStart, cRows);
    uint32_t qCnt = 0U;
    uint32_t chkOff = (ctx.st.numTiles < 4U) ? ctx.st.numTiles : 4U;
    uint32_t totalSteps = (ctx.st.numTiles == 0U) ? 0U : (ctx.st.numTiles + chkOff);
    for (uint32_t step = 0U; step < totalSteps; ++step) {
        Phase1StepPipeline(p, ctx, step, chkOff, qCnt);
    }
    Phase1ScanPendingSlot(p, ctx, 0U, qCnt, 2U, 0U, false, false, 0U);
    Phase1ScanPendingSlot(p, ctx, 1U, qCnt, 2U, 0U, false, false, 0U);
    if (ctx.st.hasPendingOutRead) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (ctx.st.hasPendingStore0)  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (ctx.st.hasPendingStore1)  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    if (ctx.st.rnStatReady[0])    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (ctx.st.rnStatReady[1])    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    return qCnt;
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19

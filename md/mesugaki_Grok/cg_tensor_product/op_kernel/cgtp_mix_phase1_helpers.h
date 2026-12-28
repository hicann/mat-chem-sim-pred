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

#include "cgtp_mix_phase0.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline void FlushLocalPackedOneCol(
    const Params& p, const __gm__ float* aGm, const __gm__ float* bGm,
    const __gm__ float* wGm, __gm__ float* outGm,
    const __ubuf__ uint32_t* qPk, uint32_t qCnt, uint32_t o, uint32_t g, uint32_t gcnt) {
    uint32_t K = p.ca * p.cb, kBytes = K * 4U, caBytes = p.ca * 4U, cbBytes = p.cb * 4U;
    uint32_t mo = o - UbAt<uint32_t>(UB_OFFSETS)[g];
    const __ubuf__ uint32_t* gp = UbAt<uint32_t>(UB_GPATHS) + UbAt<uint32_t>(UB_META + 128U)[g];
    __ubuf__ float* wBuf = UbAt<float>(0x00000U), *aBuf = UbAt<float>(0x08000U);
    __ubuf__ float* bBuf = UbAt<float>(0x08040U), *tmpUb = UbAt<float>(0x08080U);
    __ubuf__ float* oBuf = UbAt<float>(0x080C0U);
    volatile __ubuf__ float* su = UbAt<float>(0x080E0U);

    for (uint32_t pi = 0U; pi < gcnt; ++pi) {
        LoadBytesB32(wBuf + pi * 64U, wGm + (static_cast<uint64_t>(gp[pi]) * p.wm + mo) * K, kBytes);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    for (uint32_t i = 0U; i < qCnt; ++i) {
        uint32_t pk = qPk[i];
        if ((pk & 31U) != o) continue;
        uint64_t r64 = static_cast<uint64_t>(pk >> 5);
        LoadBytesB32(aBuf, aGm + r64 * p.ca, caBytes);
        LoadBytesB32(bBuf, bGm + r64 * p.cb, cbBytes);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        float exactAcc = 0.0f;
        for (uint32_t pi = 0U; pi < gcnt; ++pi) {
            const __ubuf__ float* wp = wBuf + pi * 64U;
            for (uint32_t c = 0U; c < p.ca; ++c) tmpUb[c] = Dot4HwFmaUb(bBuf, wp + c * p.cb, p.cb, su);
            exactAcc += Dot4HwFmaUb(tmpUb, aBuf, p.ca, su);
        }
        oBuf[0] = exactAcc;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        StoreBytesB32(outGm + r64 * p.width + o, oBuf, 4U);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    }
}

static __attribute__((noinline)) __aicore__ void FlushLocalPacked(
    const Params& p, const __gm__ float* aGm, const __gm__ float* bGm,
    const __gm__ float* wGm, __gm__ float* outGm,
    bool needFma, const __ubuf__ uint32_t* qPk, uint32_t qCnt) {
    (void)needFma;
    if (qCnt == 0U) return;
    __ubuf__ uint32_t* colGroupUb = UbAt<uint32_t>(UB_COL_GROUP);
    __ubuf__ uint32_t* gCntUb     = UbAt<uint32_t>(UB_GCNT);
    for (uint32_t o = 0U; o < p.width; ++o) {
        uint32_t g = colGroupUb[o], gcnt = gCntUb[g];
        if (gcnt == 0U) continue;
        bool hasAny = false;
        for (uint32_t i = 0U; i < qCnt; ++i) { if ((qPk[i] & 31U) == o) { hasAny = true; break; } }
        if (hasAny) FlushLocalPackedOneCol(p, aGm, bGm, wGm, outGm, qPk, qCnt, o, g, gcnt);
    }
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
}

static __attribute__((always_inline)) __aicore__ inline uint32_t PushCandidatesSingleV4(
    uint64_t failBits, uint32_t ww, uint32_t width, uint32_t invWidth, uint32_t rowBase,
    bool exactCheck, const __ubuf__ float* y2_p, const __ubuf__ float* rn2_s,
    const __ubuf__ float* th1Ub, __ubuf__ uint32_t* qPk, uint32_t qCnt) {
    while (failBits) {
        uint32_t bit = static_cast<uint32_t>(sff1(failBits));
        failBits &= (failBits - 1ULL);
        uint32_t idx = (ww << 6) + bit;
        uint32_t r = (idx * invWidth) >> 16;
        uint32_t o = idx - r * width;
        if (exactCheck && (y2_p[idx] >= rn2_s[r] * th1Ub[o])) continue;
        qPk[qCnt++] = ((rowBase + r) << 5) | o;
    }
    return qCnt;
}

static __attribute__((always_inline)) __aicore__ inline uint32_t Push4WordsV4(
    uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
    uint64_t meta, uint32_t rowBase, uint32_t slotRn, uint32_t qCnt) {
    uint32_t w        = static_cast<uint32_t>(meta & 0xFFFFULL);
    uint32_t width    = static_cast<uint32_t>((meta >> 16) & 0xFFULL);
    uint32_t invWidth = static_cast<uint32_t>((meta >> 24) & 0xFFFFFFULL);
    uint32_t h        = static_cast<uint32_t>((meta >> 48) & 1ULL);
    uint32_t scanSlot = slotRn & 1U;
    uint32_t sRnIdx   = (slotRn >> 2) & 7U;
    uint32_t halfTot  = slotRn >> 8;
    const __ubuf__ float* y2_p  = UbAt<float>((scanSlot == 0U) ? UB_Y2_0 : UB_Y2_1) + h * halfTot;
    const __ubuf__ float* rn2_s = UbAt<float>(UB_RN2_RING) + sRnIdx * 128U + (h << 6);
    const __ubuf__ float* th1Ub = UbAt<float>(UB_TH1);
    __ubuf__ uint32_t* qPk      = UbAt<uint32_t>(UB_Q_PK);
    uint64_t fs[4] = {f0, f1, f2, f3};
    for (uint32_t k = 0U; k < 4U; ++k) {
        if (fs[k]) qCnt = PushCandidatesSingleV4(fs[k], w + k, width, invWidth, rowBase, true, y2_p, rn2_s, th1Ub, qPk, qCnt);
    }
    return qCnt;
}

struct Phase1State {
    const __gm__ float* aGm;
    const __gm__ float* bGm;
    const __gm__ float* wGm;
    __gm__ float*       outGm;
    uint32_t cRowStart;
    uint32_t cRows;
    uint32_t numTiles;
    uint32_t myOff;
    uint32_t op;
    uint32_t invWidth;
    uint32_t halfTotal128;
    uint32_t nW128;
    uint64_t tailMask128;
    uint8_t  B;
    bool     needFma;
    bool     hasPendingStore0;
    bool     hasPendingStore1;
    bool     hasPendingOutRead;
    bool     rnStatReady[2];
};

static __attribute__((always_inline)) __aicore__ inline void Phase1OverflowDrainPending(
    Phase1State& st, uint32_t mode, uint32_t step, bool doProd, bool doCheck, uint32_t chkNr) {
    if (st.hasPendingStore0)  { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); st.hasPendingStore0 = false; }
    if (st.hasPendingStore1)  { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); st.hasPendingStore1 = false; }
    if (st.hasPendingOutRead) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); st.hasPendingOutRead = false; }
    if (mode == 0U && doProd && step + 1U < st.numTiles) {
        uint32_t ns = (step + 1U) & 1U;
        uint32_t r0N = st.cRowStart + ((step + 1U) << 8);
        uint32_t mrN = (st.cRowStart + st.cRows - r0N < 256U) ? (st.cRowStart + st.cRows - r0N) : 256U;
        if (mrN > st.myOff) {
            if (ns == 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            else          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
    }
    if (mode == 0U && doCheck && chkNr > 0U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    if (st.rnStatReady[0]) { wait_flag(PIPE_V, PIPE_S, EVENT_ID2); st.rnStatReady[0] = false; }
    if (st.rnStatReady[1]) { wait_flag(PIPE_V, PIPE_S, EVENT_ID3); st.rnStatReady[1] = false; }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1OverflowRestoreState(
    const Params& p, const Phase1State& st, uint32_t mode, uint32_t step,
    bool doProd, bool doCheck, uint32_t chkRowG, uint32_t chkNr) {
    if (mode == 2U) return;
    UbAt<float>(UB_AIN0)[128U * p.ca] = 0.0f; UbAt<float>(UB_AIN1)[128U * p.ca] = 0.0f;
    UbAt<float>(UB_BIN0)[128U * p.cb] = 0.0f; UbAt<float>(UB_BIN1)[128U * p.cb] = 0.0f;
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    BuildPhase1IdxOnly(p, st.op);
    BuildPhase1ThOnly(p, st.op, st.B);
    if (mode == 0U && doProd && step + 1U < st.numTiles) {
        uint32_t ns = (step + 1U) & 1U;
        uint32_t r0N = st.cRowStart + ((step + 1U) << 8);
        uint32_t mrN = (st.cRowStart + st.cRows - r0N < 256U) ? (st.cRowStart + st.cRows - r0N) : 256U;
        uint32_t nrN = (mrN > st.myOff) ? ((mrN - st.myOff < 128U) ? (mrN - st.myOff) : 128U) : 0U;
        if (nrN > 0U) {
            uint32_t rowGN = r0N + st.myOff;
            LoadBytesB32(UbAt<float>((ns == 0U) ? UB_AIN0 : UB_AIN1), st.aGm + static_cast<uint64_t>(rowGN) * p.ca, nrN * p.ca * 4U);
            LoadBytesB32(UbAt<float>((ns == 0U) ? UB_BIN0 : UB_BIN1), st.bGm + static_cast<uint64_t>(rowGN) * p.cb, nrN * p.cb * 4U);
            if (ns == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            else          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
    }
    if (mode == 0U && doCheck && chkNr > 0U) {
        LoadBytesB32(UbAt<float>(UB_OUT_T), st.outGm + static_cast<uint64_t>(chkRowG) * p.width, chkNr * p.width * 4U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

static __attribute__((noinline)) __aicore__ void Phase1OverflowFlush(
    const Params& p, Phase1State& st, uint32_t& qCnt,
    uint32_t mode, uint32_t step, bool doProd, bool doCheck,
    uint32_t chkRowG, uint32_t chkNr,
    uint32_t sRowG, uint32_t h, uint32_t nHalves, __ubuf__ float* y2Buf) {
    Phase1OverflowDrainPending(st, mode, step, doProd, doCheck, chkNr);
    FlushLocalPacked(p, st.aGm, st.bGm, st.wGm, st.outGm, st.needFma, UbAt<uint32_t>(UB_Q_PK), qCnt);
    qCnt = 0U;
    Phase1OverflowRestoreState(p, st, mode, step, doProd, doCheck, chkRowG, chkNr);
    if (h + 1U < nHalves) {
        uint32_t reloadNr = (mode == 1U) ? (chkNr - 64U) : 64U;
        LoadBytesB32(y2Buf + st.halfTotal128, st.outGm + static_cast<uint64_t>(sRowG + 64U) * p.width,
                     reloadNr * p.width * 4U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        VecMask64();
        vmul(y2Buf + st.halfTotal128, y2Buf + st.halfTotal128, y2Buf + st.halfTotal128,
             static_cast<uint8_t>((reloadNr * p.width + 63U) >> 6), 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7); wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Phase1SlowBuildTv1(
    const Params& p, const Phase1State& st, __ubuf__ float* rn2_s, uint32_t hr, uint32_t nW) {
    if (p.width == 1U) {
        VecMask64();
        vmuls(UbAt<float>(UB_TV1), rn2_s, static_cast<float>(UbAt<float>(UB_TH1)[0]), 1, 1, 1, 8, 8);
        return;
    }
    __ubuf__ float* rn2_op = UbAt<float>(UB_RN2_OP), *rn2_aos = UbAt<float>(UB_RN2_AOS);
    VecMask64();
    uint8_t brcbReps = static_cast<uint8_t>((hr + 7U) >> 3), op8 = static_cast<uint8_t>(st.op);
    for (uint8_t bIdx = 0U; bIdx < st.B; ++bIdx) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rn2_op + (static_cast<uint32_t>(bIdx) << 3)),
              reinterpret_cast<__ubuf__ uint32_t*>(rn2_s), st.B, op8, brcbReps);
    }
    pipe_barrier(PIPE_V);
    __ubuf__ float* rn2Src = rn2_op;
    if (p.width < st.op) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(hr * st.op));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rn2_aos), reinterpret_cast<__ubuf__ uint32_t*>(rn2_op),
                  UbAt<uint32_t>(UB_COMP_MSK), 1, 1, 0, 8, 0);
        rn2Src = rn2_aos;
        VecMask64();
        pipe_barrier(PIPE_V);
    }
    vmul(UbAt<float>(UB_TV1), rn2Src, UbAt<float>(UB_TH1_AOS), static_cast<uint8_t>(nW), 1, 1, 1, 8, 8, 8);
}

static __attribute__((noinline)) __aicore__ void Phase1SlowCheck(
    const Params& p, Phase1State& st, uint32_t& qCnt,
    uint32_t step, bool doProd, uint32_t cRowG, uint32_t cnr, uint32_t chkIdx,
    __ubuf__ float* y2Cur, __ubuf__ uint8_t* mskCur) {
    __ubuf__ float* rn2_c = UbAt<float>(UB_RN2_RING) + chkIdx * 128U;
    __ubuf__ float* th1Ub = UbAt<float>(UB_TH1);
    __ubuf__ uint32_t* qPk = UbAt<uint32_t>(UB_Q_PK);
    uint32_t nHalves = (cnr > 64U) ? 2U : 1U;
    for (uint32_t h = 0U; h < nHalves; ++h) {
        uint32_t hr = (h == 0U) ? ((cnr > 64U) ? 64U : cnr) : (cnr - 64U);
        uint32_t total = hr * p.width, nW = (total + 63U) >> 6, remB = total & 63U;
        uint64_t tailM = (remB == 0U) ? ~0ULL : ((1ULL << remB) - 1ULL);
        __ubuf__ float* rn2_s = rn2_c + (h << 6), *y2_p = y2Cur + h * st.halfTotal128;
        if (st.hasPendingStore0) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); st.hasPendingStore0 = false; }
        Phase1SlowBuildTv1(p, st, rn2_s, hr, nW);
        pipe_barrier(PIPE_V);
        vcmpv_ge(mskCur, y2_p, UbAt<float>(UB_TV1), static_cast<uint8_t>(nW), 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

        __ubuf__ uint64_t* m1 = reinterpret_cast<__ubuf__ uint64_t*>(mskCur);
        uint32_t rowBase = cRowG + (h << 6);
        for (uint32_t w = 0U; w < nW; ++w) {
            uint64_t failBits = (~m1[w]) & ((w + 1U < nW) ? ~0ULL : tailM);
            if (failBits) qCnt = PushCandidatesSingleV4(failBits, w, p.width, st.invWidth, rowBase, false, y2_p, rn2_s, th1Ub, qPk, qCnt);
        }
        if (qCnt >= Q_PK_CAP - 1600U) {
            Phase1OverflowFlush(p, st, qCnt, 1U, step, doProd, false, cRowG, cnr, cRowG, h, nHalves, y2Cur);
        }
    }
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19

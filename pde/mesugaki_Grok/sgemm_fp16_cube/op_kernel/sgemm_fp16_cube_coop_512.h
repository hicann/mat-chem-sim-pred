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

#include "sgemm_fp16_cube_l0_ops.h"
#include "sgemm_fp16_cube_reduce_ops.h"
#include "sgemm_fp16_cube_split_ops.h"

namespace sgemm_v10 {

struct Coop512Geom {
    uint32_t bi;
    uint32_t loc;
    uint32_t mi;
    uint32_t ni;
    uint32_t bPerC;
    uint32_t nS;
    uint32_t nNTAll;
    uint32_t nNT;
    uint32_t sPre;
    uint32_t kPre;
    uint32_t m0;
    uint32_t mr;
    uint64_t aP;
    uint64_t bP;
    uint64_t bStr;
    bool needSA;
    bool needSB;
    bool needSC;
};

static __aicore__ __attribute__((always_inline)) inline Coop512Geom InitCoop512Geom(const CoopCubeArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    Coop512Geom g{};
    g.bPerC = t.mStrips * t.nStrips;
    g.bi = cid / g.bPerC;
    g.loc = cid - g.bi * g.bPerC;
    g.mi = g.loc / t.nStrips;
    g.ni = g.loc - g.mi * t.nStrips;
    g.nS = t.K >> 7;
    g.nNTAll = t.N >> 8;
    g.nNT = g.nNTAll / t.nStrips;
    g.sPre = (t.tkL1 >= 2u && g.nNT == 2u && g.nS >= 4u) ? 2u : 1u;
    g.kPre = g.sPre << 7;
    CalcStrip16(t.M, t.mStrips, g.mi, g.m0, g.mr);
    g.aP = Align512(static_cast<uint64_t>(t.M) * 128ULL * 2ULL);
    g.bP = Align512(static_cast<uint64_t>(t.K) * 256ULL * 2ULL);
    g.bStr = static_cast<uint64_t>(g.nS) * 2ULL * g.aP + static_cast<uint64_t>(g.nNTAll) * 2ULL * g.bP;
    g.needSA = (t.flags & 4u) != 0u;
    g.needSB = (t.flags & 8u) != 0u;
    g.needSC = (t.flags & 16u) != 0u;
    return g;
}

static __aicore__ __attribute__((always_inline)) inline void Coop512SplitBPanelChunk(
    const __gm__ float* bB, __gm__ uint8_t* wBBase, uint64_t bP,
    uint32_t pan, uint32_t kr0, uint32_t krc, uint32_t N, float sb, bool needSB, bool hasMore)
{
    __gm__ uint8_t* pb = wBBase + static_cast<uint64_t>(pan) * 2ULL * bP;
    Split2DDBFast(
        bB + static_cast<uint64_t>(kr0) * N + pan * 256u,
        reinterpret_cast<__gm__ half*>(pb) + static_cast<uint64_t>(kr0) * 256u,
        reinterpret_cast<__gm__ half*>(pb + bP) + static_cast<uint64_t>(kr0) * 256u,
        krc, 256u, N, sb, needSB);
    if (hasMore) { SyncMte3ToMte2AndV(EVENT_ID6); }
}

static __aicore__ __attribute__((always_inline)) inline void Coop512AivStage0(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ uint8_t* wB, __gm__ uint8_t* wBBase,
    const CoopCubeArgs& t, const Coop512Geom& g)
{
    uint32_t aW0 = g.sPre * t.M, bW0 = t.nStrips * g.kPre * 2u;
    uint32_t nA0 = (g.bPerC * aW0 + (aW0 + bW0) / 2u) / (aW0 + bW0);
    if (nA0 < 1u) { nA0 = 1u; }
    if (nA0 >= g.bPerC) { nA0 = g.bPerC - 1u; }
    if (g.loc < nA0) {
        uint32_t gA = t.M >> 2;
        uint32_t r0 = ((gA * g.loc) / nA0) << 2, rc = (((gA * (g.loc + 1u)) / nA0) << 2) - r0;
        SplitASlicesContigDB(aB, wB, r0, rc, t.K, g.aP, 0u, g.sPre, t.sa, g.needSA);
        return;
    }
    uint32_t bw0 = g.loc - nA0, nB0 = g.bPerC - nA0, totG = (t.nStrips * g.kPre) >> 2;
    uint32_t cur = ((totG * bw0) / nB0) << 2, endR = ((totG * (bw0 + 1u)) / nB0) << 2;
    while (cur < endR) {
        uint32_t gIdx = cur / g.kPre, kr0 = cur - gIdx * g.kPre;
        uint32_t krc = (g.kPre - kr0 < endR - cur) ? (g.kPre - kr0) : (endR - cur);
        cur += krc;
        Coop512SplitBPanelChunk(bB, wBBase, g.bP, gIdx * g.nNT, kr0, krc, t.N, t.sb, g.needSB, cur < endR);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Coop512AivStage1(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ uint8_t* wB, __gm__ uint8_t* wBBase,
    const CoopCubeArgs& t, const Coop512Geom& g)
{
    uint32_t aW1 = (g.nS - g.sPre) * t.M;
    uint32_t bRemRows = t.nStrips * (t.K - g.kPre) + (g.nNTAll - t.nStrips) * t.K;
    uint32_t bW1 = bRemRows * 2u;
    uint32_t nA1 = (aW1 == 0u) ? 0u : ((g.bPerC * aW1 + (aW1 + bW1) / 2u) / (aW1 + bW1));
    if (aW1 > 0u && nA1 < 1u) { nA1 = 1u; }
    if (nA1 >= g.bPerC) { nA1 = g.bPerC - 1u; }
    if (g.loc < nA1) {
        uint32_t gA = t.M >> 2;
        uint32_t r0 = ((gA * g.loc) / nA1) << 2, rc = (((gA * (g.loc + 1u)) / nA1) << 2) - r0;
        SplitASlicesContigDB(aB, wB, r0, rc, t.K, g.aP, g.sPre, g.nS, t.sa, g.needSA);
        return;
    }
    uint32_t bw1 = g.loc - nA1, nB1 = g.bPerC - nA1, totG = bRemRows >> 2;
    uint32_t cur = ((totG * bw1) / nB1) << 2, endR = ((totG * (bw1 + 1u)) / nB1) << 2;
    uint32_t tailK = t.K - g.kPre, tailSpan = t.nStrips * tailK;
    while (cur < endR) {
        uint32_t pan = 1u, kr0 = cur - tailSpan, krc = t.K - kr0;
        if (cur < tailSpan) {
            uint32_t gIdx = cur / tailK, off = cur - gIdx * tailK;
            pan = gIdx * g.nNT; kr0 = g.kPre + off; krc = tailK - off;
        }
        if (krc > endR - cur) { krc = endR - cur; }
        cur += krc;
        Coop512SplitBPanelChunk(bB, wBBase, g.bP, pan, kr0, krc, t.N, t.sb, g.needSB, cur < endR);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunCoop512Mix11Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const CoopCubeArgs& t)
{
    Coop512Geom g = InitCoop512Geom(t);
    const __gm__ float* aB = aGm + static_cast<uint64_t>(g.bi) * t.M * t.K;
    const __gm__ float* bB = bGm + static_cast<uint64_t>(g.bi) * t.K * t.N;
    __gm__ uint8_t* wB = wsBase + static_cast<uint64_t>(g.bi) * g.bStr;
    __gm__ uint8_t* wBBase = wB + static_cast<uint64_t>(g.nS) * 2ULL * g.aP;
    PreloadIcache(8);
    ResetMaskNormFull();
    Coop512AivStage0(aB, bB, wB, wBBase, t, g);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
    SyncMte3ToMte2AndV(EVENT_ID6);
    Coop512AivStage1(aB, bB, wB, wBBase, t, g);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1u);
    if (!g.needSC) { return; }
    SyncMte3ToMte2AndV(EVENT_ID6);
    uint64_t cMatS = static_cast<uint64_t>(t.M) * t.N;
    __ubuf__ float* ubE[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x10000u)};
    for (uint32_t nt = 0u; nt < g.nNT; ++nt) {
        uint32_t pan = g.ni * g.nNT + nt;
        for (uint32_t nH = 0u; nH < 2u; ++nH) {
            uint32_t idx = (nt << 1) | nH, es = idx & 1u;
            AscendC::CrossCoreWaitFlag<2>(6u + idx);
            if (idx >= 2u) { SyncMte3ToMte2AndV(es ? EVENT_ID3 : EVENT_ID2); }
            RescaleTileMix11(ubE[es], cGm + static_cast<uint64_t>(g.bi) * cMatS + static_cast<uint64_t>(g.m0) * t.N + pan * 256u + nH * 128u, g.mr, 128u, t.N, t.sc, es ? EVENT_ID1 : EVENT_ID0);
        }
    }
}

struct Coop512AicState {
    bool bL1B[2] = {false, false};
    bool aB[2] = {false, false};
    bool bB[2] = {false, false};
    bool fB[2] = {false, false};
    uint32_t gSl = 0u;
    uint32_t gK = 0u;
};

static __aicore__ __attribute__((always_inline)) inline void Coop512LoadL1SliceAic(
    __cbuf__ half* l1AH, __cbuf__ half* l1AL, __cbuf__ half* l1BH, __cbuf__ half* l1BL,
    __gm__ uint8_t* wB, __gm__ uint8_t* wBBase, const Coop512Geom& g,
    uint32_t nSl, uint32_t nPan, bool loadA, event_t ev)
{
    if (loadA) {
        __gm__ uint8_t* pa = wB + static_cast<uint64_t>(nSl) * 2ULL * g.aP;
        LoadGmPairToL1Nd2Nz(l1AH, l1AL, reinterpret_cast<__gm__ half*>(pa) + static_cast<uint64_t>(g.m0) * 128u, reinterpret_cast<__gm__ half*>(pa + g.aP) + static_cast<uint64_t>(g.m0) * 128u, static_cast<uint16_t>(g.mr), 128u, 128u, static_cast<uint16_t>(g.mr));
    }
    __gm__ uint8_t* pb = wBBase + static_cast<uint64_t>(nPan) * 2ULL * g.bP;
    LoadGmPairToL1Nd2Nz(l1BH, l1BL, reinterpret_cast<__gm__ half*>(pb) + static_cast<uint64_t>(nSl << 7) * 256u, reinterpret_cast<__gm__ half*>(pb + g.bP) + static_cast<uint64_t>(nSl << 7) * 256u, 128u, 256u, 256u, 128u);
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void Coop512FlushHalfAic(
    __gm__ float* cDst, __cc__ float* l0cHalf, const Coop512Geom& g, uint32_t N,
    uint32_t nt, uint32_t flagId, event_t evFix, bool& fBusy)
{
    CubeFlushL0cToGm(cDst, l0cHalf, g.mr, 128u, N, g.mr, evFix);
    if (g.needSC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(flagId); }
    if (nt + 1u < g.nNT) { set_flag(PIPE_FIX, PIPE_M, evFix); fBusy = true; }
}

static __aicore__ __attribute__((always_inline)) inline void Coop512SubStepAic(
    __cbuf__ half* l1AHS, __cbuf__ half* l1ALS, __cbuf__ half* l1BHS, __cbuf__ half* l1BLS,
    __gm__ float* cTile, const Coop512Geom& g, Coop512AicState& st, uint32_t N,
    uint32_t nt, uint32_t sl, uint32_t kSub, uint32_t ls, uint32_t totSl, event_t evL)
{
    uint32_t as = st.gK & 1u;
    event_t evA = as ? EVENT_ID1 : EVENT_ID0;
    bool initC = (sl == 0u && kSub == 0u), flushC = (sl + 1u == g.nS && kSub == 1u);
    __ca__ half* l0aH = reinterpret_cast<__ca__ half*>(as ? 0x8000u : 0x0000u);
    __ca__ half* l0aL = reinterpret_cast<__ca__ half*>(as ? 0xC000u : 0x4000u);
    __cb__ half* l0bH0 = reinterpret_cast<__cb__ half*>(0x0000u), *l0bL0 = reinterpret_cast<__cb__ half*>(0x4000u);
    __cb__ half* l0bH1 = reinterpret_cast<__cb__ half*>(0x8000u), *l0bL1 = reinterpret_cast<__cb__ half*>(0xC000u);
    __cc__ float* l0c0 = reinterpret_cast<__cc__ float*>(0x00000u), *l0c1 = reinterpret_cast<__cc__ float*>(0x0E000u);
    if (st.aB[as]) { wait_flag(PIPE_M, PIPE_MTE1, evA); st.aB[as] = false; }
    LoadL0AFast(l0aH, l1AHS, g.mr, 4u, kSub << 2);
    LoadL0AFast(l0aL, l1ALS, g.mr, 4u, kSub << 2);
    if (st.bB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); st.bB[0] = false; }
    LoadL0BFast(l0bH0, l1BHS, 4u, 8u, 8u, kSub << 2, 0u);
    LoadL0BFast(l0bL0, l1BLS, 4u, 8u, 8u, kSub << 2, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    if (initC && st.fB[0]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fB[0] = false; }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    CubeDekker3Mad(l0c0, l0aH, l0aL, l0bH0, l0bL0, static_cast<uint16_t>(g.mr), 64u, 128u, initC, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); st.bB[0] = true;
    if (st.bB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); st.bB[1] = false; }
    LoadL0BFast(l0bH1, l1BHS, 4u, 8u, 8u, kSub << 2, 8u);
    LoadL0BFast(l0bL1, l1BLS, 4u, 8u, 8u, kSub << 2, 8u);
    if (kSub == 1u && st.gSl + 2u < totSl) { set_flag(PIPE_MTE1, PIPE_MTE2, evL); st.bL1B[ls] = true; }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    if (flushC) { Coop512FlushHalfAic(cTile, l0c0, g, N, nt, 6u + (nt << 1), EVENT_ID6, st.fB[0]); }
    if (initC && st.fB[1]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); st.fB[1] = false; }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    CubeDekker3Mad(l0c1, l0aH, l0aL, l0bH1, l0bL1, static_cast<uint16_t>(g.mr), 64u, 128u, initC, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); st.bB[1] = true;
    set_flag(PIPE_M, PIPE_MTE1, evA); st.aB[as] = true;
    if (flushC) { Coop512FlushHalfAic(cTile + 128u, l0c1, g, N, nt, 7u + (nt << 1), EVENT_ID7, st.fB[1]); }
}

static __aicore__ __attribute__((always_inline)) inline void Coop512DrainAicFlags(const Coop512AicState& st)
{
    if (st.bL1B[0]) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); }
    if (st.bL1B[1]) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); }
    if (st.aB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    if (st.aB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
    if (st.bB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if (st.bB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
    if (st.fB[0]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); }
    if (st.fB[1]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); }
}

static __aicore__ __attribute__((always_inline)) inline void Coop512RunOneSliceAic(
    __gm__ uint8_t* wB, __gm__ uint8_t* wBBase, __gm__ float* cTile,
    const Coop512Geom& g, Coop512AicState& st, uint32_t N,
    uint32_t nt, uint32_t pan, uint32_t sl, uint32_t totSl)
{
    __cbuf__ half* l1AH[4] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x07000u), reinterpret_cast<__cbuf__ half*>(0x0E000u), reinterpret_cast<__cbuf__ half*>(0x15000u)};
    __cbuf__ half* l1AL[4] = {reinterpret_cast<__cbuf__ half*>(0x1C000u), reinterpret_cast<__cbuf__ half*>(0x23000u), reinterpret_cast<__cbuf__ half*>(0x2A000u), reinterpret_cast<__cbuf__ half*>(0x31000u)};
    __cbuf__ half* l1BH[2] = {reinterpret_cast<__cbuf__ half*>(0x38000u), reinterpret_cast<__cbuf__ half*>(0x58000u)};
    __cbuf__ half* l1BL[2] = {reinterpret_cast<__cbuf__ half*>(0x48000u), reinterpret_cast<__cbuf__ half*>(0x68000u)};
    uint32_t ls = st.gSl & 1u, lns = ls ^ 1u;
    event_t evL = ls ? EVENT_ID5 : EVENT_ID4, evLN = lns ? EVENT_ID5 : EVENT_ID4;
    bool deferBar = (nt == 0u && sl + 1u == g.sPre);
    if (st.gSl + 1u < totSl && !deferBar) {
        if (st.bL1B[lns]) { wait_flag(PIPE_MTE1, PIPE_MTE2, evLN); st.bL1B[lns] = false; }
        uint32_t nG = st.gSl + 1u, nNt = nG / g.nS, nSl = nG - nNt * g.nS;
        Coop512LoadL1SliceAic(l1AH[nSl], l1AL[nSl], l1BH[lns], l1BL[lns], wB, wBBase, g, nSl, g.ni * g.nNT + nNt, nNt == 0u, evLN);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, evL);
    for (uint32_t kSub = 0u; kSub < 2u; ++kSub, ++st.gK) {
        Coop512SubStepAic(l1AH[sl], l1AL[sl], l1BH[ls], l1BL[ls], cTile, g, st, N, nt, sl, kSub, ls, totSl, evL);
        if (kSub == 0u && deferBar) {
            AscendC::CrossCoreWaitFlag<2>(1u);
            AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(4u); AscendC::CrossCoreWaitFlag<0>(4u);
            if (st.bL1B[lns]) { wait_flag(PIPE_MTE1, PIPE_MTE2, evLN); st.bL1B[lns] = false; }
            Coop512LoadL1SliceAic(l1AH[g.sPre], l1AL[g.sPre], l1BH[lns], l1BL[lns], wB, wBBase, g, g.sPre, pan, true, evLN);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void RunCoop512W256B2Aic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const CoopCubeArgs& t)
{
    Coop512Geom g = InitCoop512Geom(t);
    __gm__ uint8_t* wB = wsBase + static_cast<uint64_t>(g.bi) * g.bStr;
    __gm__ uint8_t* wBBase = wB + static_cast<uint64_t>(g.nS) * 2ULL * g.aP;
    __gm__ float* cBatch = cGm + static_cast<uint64_t>(g.bi) * t.M * t.N + static_cast<uint64_t>(g.m0) * t.N;
    PreloadIcache(8); set_nd_para(1ULL); set_atomic_none(); pipe_barrier(PIPE_FIX);
    AscendC::CrossCoreWaitFlag<2>(0u);
    AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(3u); AscendC::CrossCoreWaitFlag<0>(3u);
    Coop512LoadL1SliceAic(reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x1C000u), reinterpret_cast<__cbuf__ half*>(0x38000u), reinterpret_cast<__cbuf__ half*>(0x48000u), wB, wBBase, g, 0u, g.ni * g.nNT, true, EVENT_ID4);
    Coop512AicState st;
    uint32_t totSl = g.nNT * g.nS;
    for (uint32_t nt = 0u; nt < g.nNT; ++nt) {
        uint32_t pan = g.ni * g.nNT + nt;
        __gm__ float* cTile = cBatch + pan * 256u;
        for (uint32_t sl = 0u; sl < g.nS; ++sl, ++st.gSl) {
            Coop512RunOneSliceAic(wB, wBBase, cTile, g, st, t.N, nt, pan, sl, totSl);
        }
    }
    Coop512DrainAicFlags(st);
}

}  // namespace sgemm_v10

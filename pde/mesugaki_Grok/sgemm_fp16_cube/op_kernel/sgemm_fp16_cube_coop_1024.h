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

static __aicore__ __attribute__((always_inline)) inline void Coop1024SplitBPanelSlice(
    const __gm__ float* bGm, __gm__ uint8_t* wBBase, uint64_t bP,
    uint32_t panIdx, uint32_t colOff, uint32_t kBase, uint32_t kLen,
    uint32_t nr, uint32_t N, uint32_t wid, uint32_t nWorkers, float sb, bool needSB)
{
    uint32_t g = kLen >> 2;
    uint32_t r0 = ((g * wid) / nWorkers) << 2;
    uint32_t rc = (((g * (wid + 1u)) / nWorkers) << 2) - r0;
    __gm__ uint8_t* pb = wBBase + static_cast<uint64_t>(panIdx) * 2ULL * bP;
    uint64_t dstOff = static_cast<uint64_t>(kBase + r0) * nr;
    Split2DDBFast(
        bGm + static_cast<uint64_t>(kBase + r0) * N + colOff,
        reinterpret_cast<__gm__ half*>(pb) + dstOff,
        reinterpret_cast<__gm__ half*>(pb + bP) + dstOff,
        rc, nr, N, sb, needSB);
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024EpilogueAiv(
    __gm__ float* cGm, const CoopCubeArgs& t, uint32_t cid, uint32_t nw, uint32_t nr)
{
    SyncMte3ToMte2AndV(EVENT_ID6);
    uint32_t mi = cid >> 2, ni = cid & 3u, mi1 = (t.mStrips - 1u) - mi;
    uint32_t m0W0 = 0u, mrW0 = 0u, m0W1 = 0u, mrW1 = 0u;
    CalcStrip16(t.M, t.mStrips, mi, m0W0, mrW0);
    CalcStrip16(t.M, t.mStrips, mi1, m0W1, mrW1);
    uint32_t mr0W0 = (((mrW0 >> 4) + 1u) >> 1) << 4, mr1W0 = mrW0 - mr0W0;
    uint32_t mr0W1 = (((mrW1 >> 4) + 1u) >> 1) << 4, mr1W1 = mrW1 - mr0W1;
    uint32_t n0 = ni * nr;
    __ubuf__ float* ubE0 = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ float* ubE1 = reinterpret_cast<__ubuf__ float*>(0x10000u);
    __gm__ float* cW0 = cGm + static_cast<uint64_t>(m0W0) * t.N + n0;
    __gm__ float* cW1 = cGm + static_cast<uint64_t>(m0W1) * t.N + nw + n0;
    AscendC::CrossCoreWaitFlag<2>(8u);
    RescaleTileMix11(ubE0, cW0, mr0W0, nr, t.N, t.sc, EVENT_ID0);
    RescaleTileMix11(ubE1, cW0 + static_cast<uint64_t>(mr0W0) * t.N, mr1W0, nr, t.N, t.sc, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    AscendC::CrossCoreWaitFlag<2>(9u);
    RescaleTileMix11(ubE0, cW1, mr0W1, nr, t.N, t.sc, EVENT_ID0);
    AscendC::CrossCoreWaitFlag<2>(10u);
    RescaleTileMix11(ubE1, cW1 + static_cast<uint64_t>(mr0W1) * t.N, mr1W1, nr, t.N, t.sc, EVENT_ID1);
}

__aicore__ __attribute__((always_inline)) inline void RunCoop1024S3Mix11Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const CoopCubeArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), totAivs = static_cast<uint32_t>(get_block_num());
    uint32_t nw = t.N >> 1, nr = t.N >> 3, nS = t.K >> 7;
    uint32_t sPre = (nS >= 4u) ? 2u : 1u, kS0 = sPre << 7, kS1 = t.K - kS0;
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u, needSC = (t.flags & 16u) != 0u;
    uint64_t aP = Align512(static_cast<uint64_t>(t.M) * 128ULL * 2ULL);
    uint64_t bP = Align512(static_cast<uint64_t>(t.K) * nr * 2ULL);
    __gm__ uint8_t* wBBase = wsBase + static_cast<uint64_t>(nS) * 2ULL * aP;
    PreloadIcache(8);
    ResetMaskNormFull();
    uint32_t nBPerPan = (totAivs >= 20u) ? 2u : 1u, nB = 4u * nBPerPan, nA = totAivs - nB;
    bool isA = (cid < nA);
    uint32_t wid = isA ? cid : (cid - nA), pan = wid / nBPerPan, bWid = wid - pan * nBPerPan;
    uint32_t gA = t.M >> 2, r0A = ((gA * wid) / nA) << 2, rcA = (((gA * (wid + 1u)) / nA) << 2) - r0A;
    if (isA) { SplitASlicesContigDB(aGm, wsBase, r0A, rcA, t.K, aP, 0u, sPre, t.sa, needSA); }
    else { Coop1024SplitBPanelSlice(bGm, wBBase, bP, pan, pan * nr, 0u, kS0, nr, t.N, bWid, nBPerPan, t.sb, needSB); }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
    SyncMte3ToMte2AndV(EVENT_ID6);
    if (isA) { SplitASlicesContigDB(aGm, wsBase, r0A, rcA, t.K, aP, sPre, nS, t.sa, needSA); }
    else { Coop1024SplitBPanelSlice(bGm, wBBase, bP, pan, pan * nr, kS0, kS1, nr, t.N, bWid, nBPerPan, t.sb, needSB); }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1u);
    SyncMte3ToMte2AndV(EVENT_ID6);
    uint32_t aivPerP = totAivs >> 2, p1 = cid / aivPerP, w1 = cid - p1 * aivPerP;
    Coop1024SplitBPanelSlice(bGm, wBBase, bP, 4u + p1, nw + p1 * nr, 0u, t.K, nr, t.N, w1, aivPerP, t.sb, needSB);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(2u);
    if (needSC) { Coop1024EpilogueAiv(cGm, t, cid, nw, nr); }
}

struct Coop1024AicGeom {
    uint32_t N;
    uint32_t nw;
    uint32_t nr;
    uint32_t nb;
    uint32_t nS;
    uint32_t sPre;
    uint32_t totSl;
    uint32_t m0W[2];
    uint32_t mrW[2];
    uint32_t mr0W[2];
    uint32_t mr1W[2];
    uint32_t n0;
    uint64_t aP;
    uint64_t bP;
    bool needSC;
};

struct Coop1024AicPipe {
    bool l1B[2] = {false, false};
    bool aB[2] = {false, false};
    bool bB[2] = {false, false};
    bool fB[2] = {false, false};
    uint32_t gK = 0u;
};

static __aicore__ __attribute__((always_inline)) inline Coop1024AicGeom InitCoop1024AicGeom(const CoopCubeArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    Coop1024AicGeom g{};
    g.N = t.N; g.nw = t.N >> 1; g.nr = t.N >> 3; g.nb = g.nr >> 4;
    g.nS = t.K >> 7; g.sPre = (g.nS >= 4u) ? 2u : 1u; g.totSl = g.nS << 1;
    uint32_t mi = cid >> 2, ni = cid & 3u, mi1 = (t.mStrips - 1u) - mi;
    CalcStrip16(t.M, t.mStrips, mi, g.m0W[0], g.mrW[0]);
    CalcStrip16(t.M, t.mStrips, mi1, g.m0W[1], g.mrW[1]);
    g.mr0W[0] = (((g.mrW[0] >> 4) + 1u) >> 1) << 4; g.mr1W[0] = g.mrW[0] - g.mr0W[0];
    g.mr0W[1] = (((g.mrW[1] >> 4) + 1u) >> 1) << 4; g.mr1W[1] = g.mrW[1] - g.mr0W[1];
    g.n0 = ni * g.nr;
    g.aP = Align512(static_cast<uint64_t>(t.M) * 128ULL * 2ULL);
    g.bP = Align512(static_cast<uint64_t>(t.K) * g.nr * 2ULL);
    g.needSC = (t.flags & 16u) != 0u;
    return g;
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024LoadL1SliceAic(
    __cbuf__ half* l1AH, __cbuf__ half* l1AL, __cbuf__ half* l1BH, __cbuf__ half* l1BL,
    __gm__ uint8_t* wABase, __gm__ half* bH, __gm__ half* bL,
    const Coop1024AicGeom& g, uint32_t nW, uint32_t sK, event_t ev)
{
    __gm__ uint8_t* pa = wABase + static_cast<uint64_t>(sK) * 2ULL * g.aP;
    LoadGmPairToL1Nd2Nz(l1AH, l1AL, reinterpret_cast<__gm__ half*>(pa) + static_cast<uint64_t>(g.m0W[nW]) * 128u, reinterpret_cast<__gm__ half*>(pa + g.aP) + static_cast<uint64_t>(g.m0W[nW]) * 128u, static_cast<uint16_t>(g.mrW[nW]), 128u, 128u, static_cast<uint16_t>(g.mrW[nW]));
    LoadGmPairToL1Nd2Nz(l1BH, l1BL, bH + static_cast<uint64_t>(sK << 7) * g.nr, bL + static_cast<uint64_t>(sK << 7) * g.nr, 128u, static_cast<uint16_t>(g.nr), static_cast<uint16_t>(g.nr), 128u);
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024LoadL0AHalf(
    __ca__ half* l0aH, __ca__ half* l0aL, __cbuf__ half* l1AH, __cbuf__ half* l1AL,
    uint32_t kSub, uint32_t mb, uint32_t mBase, uint32_t mbCnt)
{
    for (uint32_t m = 0u; m < mbCnt; ++m) {
        uint32_t srcOff = (kSub * 4u * mb + mBase + m) * 256u;
        load_cbuf_to_ca(l0aH + m * 1024u, l1AH + srcOff, 0, 4, static_cast<uint16_t>(mb), 0, false);
        load_cbuf_to_ca(l0aL + m * 1024u, l1AL + srcOff, 0, 4, static_cast<uint16_t>(mb), 0, false);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024SubHalf0Aic(
    __cbuf__ half* l1AHS, __cbuf__ half* l1ALS, __cbuf__ half* l1BHS, __cbuf__ half* l1BLS,
    __cb__ half* l0bH, __cb__ half* l0bL, const Coop1024AicGeom& g, Coop1024AicPipe& st,
    uint32_t bs, event_t evB, uint32_t mr0, uint32_t mb, uint32_t mb0, uint32_t kSub, bool initC)
{
    __ca__ half* l0aH0 = reinterpret_cast<__ca__ half*>(0x0000u), *l0aL0 = reinterpret_cast<__ca__ half*>(0x4000u);
    __cc__ float* l0c0 = reinterpret_cast<__cc__ float*>(0x00000u);
    if (st.bB[bs]) { wait_flag(PIPE_M, PIPE_MTE1, evB); st.bB[bs] = false; }
    LoadL0BFast(l0bH, l1BHS, 4u, g.nb, 8u, kSub << 2, 0u);
    LoadL0BFast(l0bL, l1BLS, 4u, g.nb, 8u, kSub << 2, 0u);
    if (st.aB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); st.aB[0] = false; }
    Coop1024LoadL0AHalf(l0aH0, l0aL0, l1AHS, l1ALS, kSub, mb, 0u, mb0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    if (initC && st.fB[0]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fB[0] = false; }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    CubeDekker3Mad(l0c0, l0aH0, l0aL0, l0bH, l0bL, static_cast<uint16_t>(mr0), 64u, static_cast<uint16_t>(g.nr), initC, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    st.aB[0] = true;
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024SubHalf1Aic(
    __cbuf__ half* l1AHS, __cbuf__ half* l1ALS, __cb__ half* l0bH, __cb__ half* l0bL,
    __gm__ float* cDst, const Coop1024AicGeom& g, Coop1024AicPipe& st,
    uint32_t bs, event_t evB, uint32_t sl, uint32_t wv, uint32_t mr0, uint32_t mr1,
    uint32_t mb, uint32_t mb0, uint32_t mb1, uint32_t kSub, uint32_t ls, event_t evL, bool initC, bool flushC)
{
    __ca__ half* l0aH1 = reinterpret_cast<__ca__ half*>(0x8000u), *l0aL1 = reinterpret_cast<__ca__ half*>(0xC000u);
    __cc__ float* l0c0 = reinterpret_cast<__cc__ float*>(0x00000u), *l0c1 = reinterpret_cast<__cc__ float*>(0x0E000u);
    if (st.aB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); st.aB[1] = false; }
    Coop1024LoadL0AHalf(l0aH1, l0aL1, l1AHS, l1ALS, kSub, mb, mb0, mb1);
    if (kSub == 1u && sl + 2u < g.totSl) { set_flag(PIPE_MTE1, PIPE_MTE2, evL); st.l1B[ls] = true; }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    if (flushC) {
        CubeFlushL0cToGm(cDst, l0c0, mr0, g.nr, g.N, mr0, EVENT_ID6);
        if (g.needSC && wv == 1u) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(9u); }
        if (wv == 0u) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fB[0] = true; }
    }
    if (initC && st.fB[1]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); st.fB[1] = false; }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    CubeDekker3Mad(l0c1, l0aH1, l0aL1, l0bH, l0bL, static_cast<uint16_t>(mr1), 64u, static_cast<uint16_t>(g.nr), initC, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); st.aB[1] = true;
    set_flag(PIPE_M, PIPE_MTE1, evB); st.bB[bs] = true;
    if (flushC) {
        CubeFlushL0cToGm(cDst + static_cast<uint64_t>(mr0) * g.N, l0c1, mr1, g.nr, g.N, mr1, EVENT_ID7);
        if (g.needSC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>((wv == 0u) ? 8u : 10u); }
        if (wv == 0u) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID7); st.fB[1] = true; }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024DeferBarLoadAic(
    __cbuf__ half* l1AHN, __cbuf__ half* l1ALN, __cbuf__ half* l1BHN, __cbuf__ half* l1BLN,
    __gm__ uint8_t* wsBase, __gm__ half* bw0H, __gm__ half* bw0L, __gm__ half* bw1H, __gm__ half* bw1L,
    const Coop1024AicGeom& g, Coop1024AicPipe& st, uint32_t sl, uint32_t lns, event_t evLN)
{
    bool isW1 = (sl + 1u == g.nS);
    AscendC::CrossCoreWaitFlag<2>(isW1 ? 2u : 1u);
    AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(isW1 ? 6u : 5u);
    AscendC::CrossCoreWaitFlag<0>(isW1 ? 6u : 5u);
    if (st.l1B[lns]) { wait_flag(PIPE_MTE1, PIPE_MTE2, evLN); st.l1B[lns] = false; }
    Coop1024LoadL1SliceAic(l1AHN, l1ALN, l1BHN, l1BLN, wsBase, isW1 ? bw1H : bw0H, isW1 ? bw1L : bw0L, g, isW1 ? 1u : 0u, isW1 ? 0u : g.sPre, evLN);
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024PrefetchNextSliceAic(
    __cbuf__ half* l1AHN, __cbuf__ half* l1ALN, __cbuf__ half* l1BHN, __cbuf__ half* l1BLN,
    __gm__ uint8_t* wsBase, __gm__ half* bw0H, __gm__ half* bw0L, __gm__ half* bw1H, __gm__ half* bw1L,
    const Coop1024AicGeom& g, Coop1024AicPipe& st, uint32_t nsl, uint32_t lns, event_t evLN)
{
    if (st.l1B[lns]) { wait_flag(PIPE_MTE1, PIPE_MTE2, evLN); st.l1B[lns] = false; }
    uint32_t nW = (nsl < g.nS) ? 0u : 1u, sK = (nW == 0u) ? nsl : (nsl - g.nS);
    Coop1024LoadL1SliceAic(l1AHN, l1ALN, l1BHN, l1BLN, wsBase, (nW == 0u) ? bw0H : bw1H, (nW == 0u) ? bw0L : bw1L, g, nW, sK, evLN);
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024RunOneSliceAic(
    __gm__ uint8_t* wsBase, __gm__ half* bw0H, __gm__ half* bw0L, __gm__ half* bw1H, __gm__ half* bw1L,
    __gm__ float* cW0, __gm__ float* cW1, const Coop1024AicGeom& g, Coop1024AicPipe& st, uint32_t sl)
{
    __cbuf__ half* l1AH[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x2C000u)};
    __cbuf__ half* l1AL[2] = {reinterpret_cast<__cbuf__ half*>(0x0E000u), reinterpret_cast<__cbuf__ half*>(0x3A000u)};
    __cbuf__ half* l1BH[2] = {reinterpret_cast<__cbuf__ half*>(0x1C000u), reinterpret_cast<__cbuf__ half*>(0x48000u)};
    __cbuf__ half* l1BL[2] = {reinterpret_cast<__cbuf__ half*>(0x24000u), reinterpret_cast<__cbuf__ half*>(0x50000u)};
    uint32_t ls = sl & 1u, lns = ls ^ 1u;
    event_t evL = ls ? EVENT_ID5 : EVENT_ID4, evLN = lns ? EVENT_ID5 : EVENT_ID4;
    uint32_t wv = (sl < g.nS) ? 0u : 1u, wSl = sl - wv * g.nS;
    bool deferBar = (sl + 1u == g.sPre) || (sl + 1u == g.nS);
    if (sl + 1u < g.totSl && !deferBar) {
        Coop1024PrefetchNextSliceAic(l1AH[lns], l1AL[lns], l1BH[lns], l1BL[lns], wsBase, bw0H, bw0L, bw1H, bw1L, g, st, sl + 1u, lns, evLN);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, evL);
    uint32_t mr0 = g.mr0W[wv], mr1 = g.mr1W[wv], mb = g.mrW[wv] >> 4;
    __gm__ float* cDst = (wv == 0u) ? cW0 : cW1;
    for (uint32_t kSub = 0u; kSub < 2u; ++kSub, ++st.gK) {
        uint32_t bs = st.gK & 1u;
        event_t evB = bs ? EVENT_ID1 : EVENT_ID0;
        __cb__ half* l0bH = reinterpret_cast<__cb__ half*>(bs * 0x8000u);
        __cb__ half* l0bL = reinterpret_cast<__cb__ half*>(0x4000u + bs * 0x8000u);
        bool initC = (wSl == 0u) && (kSub == 0u), flushC = (wSl + 1u == g.nS) && (kSub == 1u);
        Coop1024SubHalf0Aic(l1AH[ls], l1AL[ls], l1BH[ls], l1BL[ls], l0bH, l0bL, g, st, bs, evB, mr0, mb, mr0 >> 4, kSub, initC);
        Coop1024SubHalf1Aic(l1AH[ls], l1AL[ls], l0bH, l0bL, cDst, g, st, bs, evB, sl, wv, mr0, mr1, mb, mr0 >> 4, mr1 >> 4, kSub, ls, evL, initC, flushC);
        if (kSub == 0u && deferBar) {
            Coop1024DeferBarLoadAic(l1AH[lns], l1AL[lns], l1BH[lns], l1BL[lns], wsBase, bw0H, bw0L, bw1H, bw1L, g, st, sl, lns, evLN);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Coop1024DrainAicFlags(const Coop1024AicPipe& st)
{
    if (st.l1B[0]) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); }
    if (st.l1B[1]) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); }
    if (st.aB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    if (st.aB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
    if (st.bB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if (st.bB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
    if (st.fB[0]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); }
    if (st.fB[1]) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); }
}

__aicore__ __attribute__((always_inline)) inline void RunCoop1024S3Aic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const CoopCubeArgs& t)
{
    uint32_t ni = static_cast<uint32_t>(get_block_idx()) & 3u;
    Coop1024AicGeom g = InitCoop1024AicGeom(t);
    __gm__ uint8_t* wBBase = wsBase + static_cast<uint64_t>(g.nS) * 2ULL * g.aP;
    __gm__ half* bw0H = reinterpret_cast<__gm__ half*>(wBBase + ni * 2ULL * g.bP);
    __gm__ half* bw0L = reinterpret_cast<__gm__ half*>(wBBase + ni * 2ULL * g.bP + g.bP);
    __gm__ half* bw1H = reinterpret_cast<__gm__ half*>(wBBase + (4u + ni) * 2ULL * g.bP);
    __gm__ half* bw1L = reinterpret_cast<__gm__ half*>(wBBase + (4u + ni) * 2ULL * g.bP + g.bP);
    __gm__ float* cW0 = cGm + static_cast<uint64_t>(g.m0W[0]) * g.N + g.n0;
    __gm__ float* cW1 = cGm + static_cast<uint64_t>(g.m0W[1]) * g.N + g.nw + g.n0;
    PreloadIcache(8); set_nd_para(1ULL); set_atomic_none();
    AscendC::CrossCoreWaitFlag<2>(0u);
    AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(4u); AscendC::CrossCoreWaitFlag<0>(4u);
    Coop1024LoadL1SliceAic(reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x0E000u), reinterpret_cast<__cbuf__ half*>(0x1C000u), reinterpret_cast<__cbuf__ half*>(0x24000u), wsBase, bw0H, bw0L, g, 0u, 0u, EVENT_ID4);
    Coop1024AicPipe st;
    for (uint32_t sl = 0u; sl < g.totSl; ++sl) {
        Coop1024RunOneSliceAic(wsBase, bw0H, bw0L, bw1H, bw1L, cW0, cW1, g, st, sl);
    }
    Coop1024DrainAicFlags(st);
}

}  // namespace sgemm_v10

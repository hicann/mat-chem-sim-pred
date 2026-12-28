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

struct SplitK16Layout {
    uint32_t mr;
    uint32_t nr;
    uint32_t nr0;
    uint32_t nb0;
    uint32_t kLen;
    uint32_t nSl;
    uint64_t aP;
    uint64_t bP;
    uint64_t a0Off;
    uint64_t bOff;
    uint64_t a1Off;
    uint64_t clStr;
};

static __aicore__ __attribute__((always_inline)) inline SplitK16Layout MakeSplitK16Layout(const PrivFastArgs& t)
{
    SplitK16Layout l{};
    l.mr = t.M >> 1;
    l.nr = t.N;
    l.nr0 = t.N >> 1;
    l.nb0 = l.nr0 >> 4;
    l.kLen = t.K / t.splitK;
    l.nSl = l.kLen >> 7;
    l.aP = Align512(static_cast<uint64_t>(l.mr) * 128ULL * 2ULL);
    l.bP = Align512(128ULL * static_cast<uint64_t>(l.nr) * 2ULL);
    l.a0Off = 0ULL;
    l.bOff = static_cast<uint64_t>(l.nSl) * 2ULL * l.aP;
    l.a1Off = l.bOff + static_cast<uint64_t>(l.nSl) * 2ULL * l.bP;
    l.clStr = l.a1Off + static_cast<uint64_t>(l.nSl) * 2ULL * l.aP;
    return l;
}

static __aicore__ __attribute__((always_inline)) inline void SplitK16ReducePhaseAiv(
    __gm__ float* cGm, const __gm__ float* partBase, uint64_t eOff, uint64_t partStride,
    uint32_t sk, float scVal, bool needSC, uint32_t v0, uint32_t v1, uint32_t ph)
{
    __ubuf__ float* ubR = reinterpret_cast<__ubuf__ float*>(0x00000u);
    AscendC::CrossCoreWaitFlag<2>((ph == 0u) ? 7u : 4u);
    for (uint32_t vc = v0; vc < v1; vc += 32u) {
        uint32_t vEnd = (vc + 32u < v1) ? (vc + 32u) : v1;
        uint32_t e0 = vc << 6, cnt = (vEnd - vc) << 6;
        copy_gm_to_ubuf(
            ubR, const_cast<__gm__ float*>(partBase + eOff + e0), 0,
            static_cast<uint16_t>(sk), static_cast<uint16_t>(cnt >> 3),
            static_cast<uint16_t>((partStride - cnt) >> 3), 0);
        SyncMte2ToV(EVENT_ID0);
        ReduceTreeInUb(ubR, cnt, sk, scVal, needSC);
        SyncVToMte3(EVENT_ID0);
        copy_ubuf_to_gm(cGm + eOff + e0, ubR, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        if (vEnd < v1 || ph == 0u) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void RunSplitK16Mix11Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), blkNum = static_cast<uint32_t>(get_block_num());
    SplitK16Layout l = MakeSplitK16Layout(t);
    uint32_t k0 = cid * l.kLen;
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u, needSC = (t.flags & 16u) != 0u;
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * l.clStr;
    __gm__ float* partBase = reinterpret_cast<__gm__ float*>(wsBase + static_cast<uint64_t>(blkNum) * l.clStr);
    PreloadIcache(8);
    ResetMaskNormFull();
    for (uint32_t sl = 0u; sl < l.nSl; ++sl) {
        uint32_t kCur = k0 + (sl << 7);
        __gm__ uint8_t* wA0 = myWs + l.a0Off + static_cast<uint64_t>(sl) * 2ULL * l.aP;
        __gm__ uint8_t* wB = myWs + l.bOff + static_cast<uint64_t>(sl) * 2ULL * l.bP;
        Split2DDBFast(aGm + kCur, reinterpret_cast<__gm__ half*>(wA0), reinterpret_cast<__gm__ half*>(wA0 + l.aP), l.mr, 128u, t.K, t.sa, needSA);
        SyncMte3ToMte2AndV(EVENT_ID6);
        Split2DDBFast(bGm + static_cast<uint64_t>(kCur) * t.N, reinterpret_cast<__gm__ half*>(wB), reinterpret_cast<__gm__ half*>(wB + l.bP), 128u, l.nr, t.N, t.sb, needSB);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(sl);
        SyncMte3ToMte2AndV(EVENT_ID6);
    }
    for (uint32_t sl = 0u; sl < l.nSl; ++sl) {
        uint32_t kCur = k0 + (sl << 7);
        __gm__ uint8_t* wA1 = myWs + l.a1Off + static_cast<uint64_t>(sl) * 2ULL * l.aP;
        Split2DDBFast(aGm + static_cast<uint64_t>(l.mr) * t.K + kCur, reinterpret_cast<__gm__ half*>(wA1), reinterpret_cast<__gm__ half*>(wA1 + l.aP), l.mr, 128u, t.K, t.sa, needSA);
        if (sl + 1u < l.nSl) { SyncMte3ToMte2AndV(EVENT_ID6); }
    }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(2u);
    SyncMte3ToMte2AndV(EVENT_ID6);
    uint64_t halfCE = static_cast<uint64_t>(l.mr) * t.N, partStride = Align128(static_cast<uint64_t>(t.M) * t.N);
    uint32_t vecs = static_cast<uint32_t>(halfCE >> 6);
    const uint32_t safeBlkNum = (blkNum > 0u) ? blkNum : 1u;
    uint32_t v0 = (vecs * cid) / safeBlkNum, v1 = (vecs * (cid + 1u)) / safeBlkNum;
    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        SplitK16ReducePhaseAiv(cGm, partBase, (ph == 0u) ? 0ULL : halfCE, partStride, t.splitK, t.sc, needSC, v0, v1, ph);
    }
}

struct SplitK16PipeState {
    bool aL1B[2] = {false, false};
    bool aB[2] = {false, false};
    bool bB[2] = {false, false};
    bool fixB = false;
    uint32_t gK = 0u;
};

static __aicore__ __attribute__((always_inline)) inline void SplitK16LoadL1AAndB(
    __cbuf__ half* l1AH, __cbuf__ half* l1AL, __cbuf__ half* l1BH, __cbuf__ half* l1BL,
    __gm__ uint8_t* wA, __gm__ uint8_t* wB, const SplitK16Layout& l, event_t ev)
{
    LoadGmPairToL1Nd2Nz(l1AH, l1AL, reinterpret_cast<__gm__ half*>(wA), reinterpret_cast<__gm__ half*>(wA + l.aP), static_cast<uint16_t>(l.mr), 128u, 128u, static_cast<uint16_t>(l.mr));
    LoadGmPairToL1Nd2Nz(l1BH, l1BL, reinterpret_cast<__gm__ half*>(wB), reinterpret_cast<__gm__ half*>(wB + l.bP), 128u, static_cast<uint16_t>(l.nr), static_cast<uint16_t>(l.nr), 128u);
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void SplitK16AicSubHalf(
    __cc__ float* l0cDst, __ca__ half* l0aH, __ca__ half* l0aL,
    __cbuf__ half* l1BH, __cbuf__ half* l1BL, __cb__ half* l0bH, __cb__ half* l0bL,
    const SplitK16Layout& l, uint32_t kBlkOff, uint32_t nBlkOff,
    bool initC, bool& bBusy, bool& fixB, event_t evB)
{
    if (bBusy) { wait_flag(PIPE_M, PIPE_MTE1, evB); bBusy = false; }
    LoadL0BFast(l0bH, l1BH, 4u, l.nb0, 8u, kBlkOff, nBlkOff);
    LoadL0BFast(l0bL, l1BL, 4u, l.nb0, 8u, kBlkOff, nBlkOff);
    set_flag(PIPE_MTE1, PIPE_M, evB);
    if (fixB) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); fixB = false; }
    wait_flag(PIPE_MTE1, PIPE_M, evB);
    CubeDekker3Mad(l0cDst, l0aH, l0aL, l0bH, l0bL, static_cast<uint16_t>(l.mr), 64u, static_cast<uint16_t>(l.nr0), initC, false);
    set_flag(PIPE_M, PIPE_MTE1, evB);
    bBusy = true;
}

static __aicore__ __attribute__((always_inline)) inline void SplitK16RunSubLoop(
    __cbuf__ half* l1AHS, __cbuf__ half* l1ALS, __cbuf__ half* l1BHS, __cbuf__ half* l1BLS,
    __gm__ uint8_t* myWs, const SplitK16Layout& l, SplitK16PipeState& st,
    uint32_t sl, event_t evL, bool isPhase0)
{
    __ca__ half* l0aH[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aL[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bH[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bL[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    bool noFix = false;
    for (uint32_t kSub = 0u; kSub < 2u; ++kSub, ++st.gK) {
        uint32_t as = st.gK & 1u;
        event_t evA = as ? EVENT_ID1 : EVENT_ID0;
        if (st.aB[as]) { wait_flag(PIPE_M, PIPE_MTE1, evA); st.aB[as] = false; }
        LoadL0AFast(l0aH[as], l1AHS, l.mr, 4u, kSub << 2);
        LoadL0AFast(l0aL[as], l1ALS, l.mr, 4u, kSub << 2);
        if (isPhase0 && kSub == 1u) { set_flag(PIPE_MTE1, PIPE_MTE2, evL); st.aL1B[sl] = true; }
        bool initC = (sl == 0u && kSub == 0u);
        SplitK16AicSubHalf(l0c, l0aH[as], l0aL[as], l1BHS, l1BLS, l0bH[0], l0bL[0], l, kSub << 2, 0u, initC, st.bB[0], st.fixB, EVENT_ID2);
        SplitK16AicSubHalf(l0c + static_cast<uint64_t>(l.mr) * l.nr0, l0aH[as], l0aL[as], l1BHS, l1BLS, l0bH[1], l0bL[1], l, kSub << 2, l.nb0, initC, st.bB[1], noFix, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, evA);
        st.aB[as] = true;
        if (isPhase0 && sl == 0u && l.nSl == 2u && kSub == 0u) {
            AscendC::CrossCoreWaitFlag<2>(1u);
            SplitK16LoadL1AAndB(reinterpret_cast<__cbuf__ half*>(0x50000u), reinterpret_cast<__cbuf__ half*>(0x58000u), reinterpret_cast<__cbuf__ half*>(0x20000u), reinterpret_cast<__cbuf__ half*>(0x30000u), myWs + l.a0Off + 2ULL * l.aP, myWs + l.bOff + 2ULL * l.bP, l, EVENT_ID5);
        } else if (!isPhase0 && sl == 0u && kSub == 0u) {
            AscendC::CrossCoreWaitFlag<0>(6u);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(7u);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void SplitK16FlushTwoHalves(
    __gm__ float* pDst, const SplitK16Layout& l, uint32_t N)
{
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID6);
    copy_matrix_cc_to_gm(pDst, l0c, 0, static_cast<uint16_t>(l.nr0), static_cast<uint16_t>(l.mr), N, static_cast<uint16_t>(l.mr), 0, QuantMode_t::NoQuant, 0, false, true);
    copy_matrix_cc_to_gm(pDst + l.nr0, l0c + static_cast<uint64_t>(l.mr) * l.nr0, 0, static_cast<uint16_t>(l.nr0), static_cast<uint16_t>(l.mr), N, static_cast<uint16_t>(l.mr), 0, QuantMode_t::NoQuant, 0, false, true);
}

static __aicore__ __attribute__((always_inline)) inline void SplitK16DrainPipeFlags(const SplitK16PipeState& st)
{
    if (st.aB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    if (st.aB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
    if (st.bB[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if (st.bB[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
}

static __aicore__ __attribute__((always_inline)) inline void SplitK16LoadA1ToL1(
    __cbuf__ half* l1AH0, __cbuf__ half* l1AH1, __cbuf__ half* l1AL0, __cbuf__ half* l1AL1,
    __gm__ uint8_t* myWs, const SplitK16Layout& l, SplitK16PipeState& st)
{
    __cbuf__ half* l1AH[2] = {l1AH0, l1AH1};
    __cbuf__ half* l1AL[2] = {l1AL0, l1AL1};
    for (uint32_t sl = 0u; sl < l.nSl; ++sl) {
        event_t evL = (sl == 0u) ? EVENT_ID4 : EVENT_ID5;
        if (st.aL1B[sl]) { wait_flag(PIPE_MTE1, PIPE_MTE2, evL); st.aL1B[sl] = false; }
        __gm__ uint8_t* wA1 = myWs + l.a1Off + static_cast<uint64_t>(sl) * 2ULL * l.aP;
        LoadGmPairToL1Nd2Nz(l1AH[sl], l1AL[sl], reinterpret_cast<__gm__ half*>(wA1), reinterpret_cast<__gm__ half*>(wA1 + l.aP), static_cast<uint16_t>(l.mr), 128u, 128u, static_cast<uint16_t>(l.mr));
        set_flag(PIPE_MTE2, PIPE_MTE1, evL);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunSplitK16L1B128Aic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    (void)cGm;
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), blkNum = static_cast<uint32_t>(get_block_num());
    SplitK16Layout l = MakeSplitK16Layout(t);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * l.clStr;
    __gm__ float* partBase = reinterpret_cast<__gm__ float*>(wsBase + static_cast<uint64_t>(blkNum) * l.clStr);
    __cbuf__ half* l1BH[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x20000u)};
    __cbuf__ half* l1BL[2] = {reinterpret_cast<__cbuf__ half*>(0x10000u), reinterpret_cast<__cbuf__ half*>(0x30000u)};
    __cbuf__ half* l1AH[2] = {reinterpret_cast<__cbuf__ half*>(0x40000u), reinterpret_cast<__cbuf__ half*>(0x50000u)};
    __cbuf__ half* l1AL[2] = {reinterpret_cast<__cbuf__ half*>(0x48000u), reinterpret_cast<__cbuf__ half*>(0x58000u)};
    PreloadIcache(8); set_nd_para(1ULL); set_atomic_none(); pipe_barrier(PIPE_FIX);
    SplitK16PipeState st;
    AscendC::CrossCoreWaitFlag<2>(0u);
    SplitK16LoadL1AAndB(l1AH[0], l1AL[0], l1BH[0], l1BL[0], myWs + l.a0Off, myWs + l.bOff, l, EVENT_ID4);
    for (uint32_t sl = 0u; sl < l.nSl; ++sl) {
        event_t evL = (sl == 0u) ? EVENT_ID4 : EVENT_ID5;
        wait_flag(PIPE_MTE2, PIPE_MTE1, evL);
        SplitK16RunSubLoop(l1AH[sl], l1AL[sl], l1BH[sl], l1BL[sl], myWs, l, st, sl, evL, true);
    }
    uint64_t partStride = Align128(static_cast<uint64_t>(t.M) * t.N);
    __gm__ float* pDst = partBase + static_cast<uint64_t>(cid) * partStride;
    SplitK16FlushTwoHalves(pDst, l, t.N);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    st.fixB = true;
    AscendC::CrossCoreSetFlag<0, PIPE_FIX>(6u);
    AscendC::CrossCoreWaitFlag<2>(2u);
    SplitK16LoadA1ToL1(l1AH[0], l1AH[1], l1AL[0], l1AL[1], myWs, l, st);
    for (uint32_t sl = 0u; sl < l.nSl; ++sl) {
        event_t evL = (sl == 0u) ? EVENT_ID4 : EVENT_ID5;
        wait_flag(PIPE_MTE2, PIPE_MTE1, evL);
        SplitK16RunSubLoop(l1AH[sl], l1AL[sl], l1BH[sl], l1BL[sl], myWs, l, st, sl, evL, false);
    }
    SplitK16DrainPipeFlags(st);
    SplitK16FlushTwoHalves(pDst + static_cast<uint64_t>(l.mr) * t.N, l, t.N);
    AscendC::CrossCoreSetFlag<0, PIPE_FIX>(3u);
    AscendC::CrossCoreWaitFlag<0>(3u);
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u);
}

}  // namespace sgemm_v10

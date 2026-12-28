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

#include "sgemm_fp16_cube_narrow_ehi.h"

namespace sgemm_v10 {

static __aicore__ __attribute__((always_inline)) inline void NarrowCoopSplitBAiv(
    const __gm__ float* bBatch, __gm__ uint8_t* batchBWs, uint64_t bAllPl,
    const PrivFastArgs& t, uint32_t mi, uint32_t kPadAll, bool needSB)
{
    uint32_t bG = kPadAll >> 2;
    uint32_t br0 = ((bG * mi) / t.mStrips) << 2, br1 = ((bG * (mi + 1u)) / t.mStrips) << 2, brc = br1 - br0;
    if (brc == 0u) { return; }
    __ubuf__ float* ubX0 = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ half* ubH0 = reinterpret_cast<__ubuf__ half*>(0x10000u);
    __ubuf__ half* ubL0 = reinterpret_cast<__ubuf__ half*>(0x00000u);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x18000u);
    uint32_t realBR = (br0 < t.K) ? ((t.K - br0 < brc) ? (t.K - br0) : brc) : 0u;
    if (realBR > 0u) {
        Load1DContigToUb(reinterpret_cast<__ubuf__ float*>(0x24100u), bBatch + static_cast<uint64_t>(br0) * t.N, realBR * t.N);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        BuildPad16GatherTable(reinterpret_cast<__ubuf__ float*>(0x24000u), reinterpret_cast<__ubuf__ uint32_t*>(0x20000u), reinterpret_cast<__ubuf__ int32_t*>(0x28200u), t.N, 256u, 256u);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        uint32_t validB = realBR << 4;
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubX0), reinterpret_cast<__ubuf__ uint32_t*>(0x20000u), 0x24000u, 8, static_cast<uint8_t>((validB + 63u) >> 6));
        if (realBR < brc) { VecDupZeroF32(ubX0 + validB, (brc - realBR) << 4); }
        pipe_barrier(PIPE_V);
    } else {
        VecDupZeroF32(ubX0, brc << 4);
        pipe_barrier(PIPE_V);
    }
    uint32_t bElems = brc << 4;
    uint8_t rb = static_cast<uint8_t>(bElems >> 6);
    if (needSB) { float sbVal = t.sb; vmuls(ubX0, ubX0, sbVal, rb, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    vconv_f322f16(ubH0, ubX0, rb, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); pipe_barrier(PIPE_V); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(batchBWs) + static_cast<uint64_t>(br0) * 16u, ubH0, 0, 1, static_cast<uint16_t>(bElems >> 4), 0, 0);
    vconv_f162f32(ubY, ubH0, rb, 1, 1, 8, 4); pipe_barrier(PIPE_V);
    vsub(ubY, ubX0, ubY, rb, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f16(ubL0, ubY, rb, 1, 1, 4, 8);
    SyncVToMte3(EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(batchBWs + bAllPl) + static_cast<uint64_t>(br0) * 16u, ubL0, 0, 1, static_cast<uint16_t>(bElems >> 4), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void NarrowCoopSplitAAiv(
    const __gm__ float* aBatch, __gm__ uint8_t* myAWs, uint64_t aPl,
    const PrivFastArgs& t, uint32_t realM, uint32_t mrPad, uint32_t nSl, bool needSA)
{
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x08000u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x10000u), reinterpret_cast<__ubuf__ half*>(0x14000u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x00000u), reinterpret_cast<__ubuf__ half*>(0x08000u)};
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x18000u);
    uint32_t aElems = mrPad * 256u;
    uint8_t rA = static_cast<uint8_t>(aElems >> 6);
    NarrowLoadAPadded256(ubX[0], aBatch, realM, mrPad, (t.K < 256u) ? t.K : 256u, t.K, true, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t sl = 0u; sl < nSl; ++sl) {
        uint32_t s = sl & 1u, ns = s ^ 1u;
        event_t evC = s ? EVENT_ID1 : EVENT_ID0, evN = ns ? EVENT_ID1 : EVENT_ID0;
        event_t evH = s ? EVENT_ID3 : EVENT_ID2, evL = s ? EVENT_ID5 : EVENT_ID4, evLN = ns ? EVENT_ID5 : EVENT_ID4;
        if (sl + 1u < nSl) {
            if (sl >= 1u) { wait_flag(PIPE_MTE3, PIPE_MTE2, evN); wait_flag(PIPE_MTE3, PIPE_V, evLN); }
            uint32_t kOffN = (sl + 1u) << 8, kLenN = (t.K - kOffN < 256u) ? (t.K - kOffN) : 256u;
            NarrowLoadAPadded256(ubX[ns], aBatch + kOffN, realM, mrPad, kLenN, t.K, false, evN);
            set_flag(PIPE_MTE2, PIPE_V, evN);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evC);
        if (needSA) { float saVal = t.sa; vmuls(ubX[s], ubX[s], saVal, rA, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
        if (sl >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evH); }
        vconv_f322f16(ubH[s], ubX[s], rA, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, evH); pipe_barrier(PIPE_V); wait_flag(PIPE_V, PIPE_MTE3, evH);
        __gm__ uint8_t* sp = myAWs + static_cast<uint64_t>(sl) * 2ULL * aPl;
        copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(sp), ubH[s], 0, 1, static_cast<uint16_t>(aElems >> 4), 0, 0);
        if (sl + 2u < nSl) { set_flag(PIPE_MTE3, PIPE_V, evH); }
        vconv_f162f32(ubY, ubH[s], rA, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vsub(ubY, ubX[s], ubY, rA, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322f16(ubL[s], ubY, rA, 1, 1, 4, 8);
        SyncVToMte3(evL);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(sp + aPl), ubL[s], 0, 1, static_cast<uint16_t>(aElems >> 4), 0, 0);
        if (sl + 2u < nSl) { set_flag(PIPE_MTE3, PIPE_MTE2, evC); set_flag(PIPE_MTE3, PIPE_V, evL); }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(sl);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunNarrowCoopMix11Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    ResetMaskNormFull();
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t bi = cid / t.mStrips, mi = cid - bi * t.mStrips;
    uint32_t nSl = (t.K + 255u) >> 8, kPadAll = nSl << 8;
    uint32_t m0 = 0u, realM = 0u;
    CalcStrip16(t.M, t.mStrips, mi, m0, realM);
    uint32_t mrPad = (realM > 0u) ? Align16(realM) : 0u;
    uint64_t bAllPl = Align512(static_cast<uint64_t>(kPadAll) * 16ULL * 2ULL);
    uint64_t aPl = Align512(32ULL * 256ULL * 2ULL);
    uint64_t bOffAll = static_cast<uint64_t>(get_block_num()) * static_cast<uint64_t>(nSl) * 2ULL * aPl;
    __gm__ uint8_t* myAWs = wsBase + static_cast<uint64_t>(cid) * static_cast<uint64_t>(nSl) * 2ULL * aPl;
    __gm__ uint8_t* batchBWs = wsBase + bOffAll + static_cast<uint64_t>(bi) * 2ULL * bAllPl;
    NarrowCoopSplitBAiv(bGm + static_cast<uint64_t>(bi) * t.K * t.N, batchBWs, bAllPl, t, mi, kPadAll, (t.flags & 8u) != 0u);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(5u);
    SyncMte3ToMte2AndV(EVENT_ID6);
    if (realM == 0u) { return; }
    NarrowCoopSplitAAiv(aGm + (static_cast<uint64_t>(bi) * t.M + m0) * t.K, myAWs, aPl, t, realM, mrPad, nSl, (t.flags & 4u) != 0u);
    if ((t.flags & 16u) != 0u) {
        SyncMte3ToMte2AndV(EVENT_ID6);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        AscendC::CrossCoreWaitFlag<2>(4u);
        NarrowRescale1DEpi(reinterpret_cast<__ubuf__ float*>(0x00000u), cGm + (static_cast<uint64_t>(bi) * t.M + m0) * t.N, realM * t.N, t.sc);
    }
}

static __aicore__ __attribute__((always_inline)) inline void NarrowCoopRunLoopAic(
    __gm__ uint8_t* myAWs, uint64_t aPl, uint32_t mrPad, uint32_t nSl)
{
    __cbuf__ half* l1Bhi = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Blo = reinterpret_cast<__cbuf__ half*>(0x08000u);
    __cbuf__ half* l1Ahi[2] = {reinterpret_cast<__cbuf__ half*>(0x10000u), reinterpret_cast<__cbuf__ half*>(0x20000u)};
    __cbuf__ half* l1Alo[2] = {reinterpret_cast<__cbuf__ half*>(0x18000u), reinterpret_cast<__cbuf__ half*>(0x28000u)};
    __ca__ half* l0aH[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aL[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bH[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bL[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    bool l0Busy[2] = {false, false}, l1Busy[2] = {false, false};
    for (uint32_t sl = 0u; sl < nSl; ++sl) {
        uint32_t s = sl & 1u;
        event_t ev = s ? EVENT_ID1 : EVENT_ID0, evL1 = s ? EVENT_ID3 : EVENT_ID2;
        AscendC::CrossCoreWaitFlag<2>(sl);
        if (l1Busy[s]) { wait_flag(PIPE_MTE1, PIPE_MTE2, evL1); l1Busy[s] = false; }
        __gm__ uint8_t* sp = myAWs + static_cast<uint64_t>(sl) * 2ULL * aPl;
        LoadGmPairToL1Nd2Nz(l1Ahi[s], l1Alo[s], reinterpret_cast<__gm__ half*>(sp), reinterpret_cast<__gm__ half*>(sp + aPl), static_cast<uint16_t>(mrPad), 256u, 256u, static_cast<uint16_t>(mrPad));
        SyncMte2ToMte1(ev);
        if (l0Busy[s]) { wait_flag(PIPE_M, PIPE_MTE1, ev); l0Busy[s] = false; }
        LoadL0AFast(l0aH[s], l1Ahi[s], mrPad, 16u, 0u);
        LoadL0AFast(l0aL[s], l1Alo[s], mrPad, 16u, 0u);
        if (sl + 2u < nSl) { set_flag(PIPE_MTE1, PIPE_MTE2, evL1); l1Busy[s] = true; }
        load_cbuf_to_cb(l0bH[s], l1Bhi + sl * 4096u, 0, 16u, 1, 0, true);
        load_cbuf_to_cb(l0bL[s], l1Blo + sl * 4096u, 0, 16u, 1, 0, true);
        SyncMte1ToM(ev);
        if (sl > 0u) { pipe_barrier(PIPE_M); }
        CubeDekker3MadHiFirst(l0c, l0aH[s], l0aL[s], l0bH[s], l0bL[s], static_cast<uint16_t>(mrPad), 256u, 16u, sl == 0u, true);
        if (sl + 1u < nSl) { set_flag(PIPE_M, PIPE_MTE1, ev); l0Busy[s] = true; }
    }
    if (l0Busy[0]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    if (l0Busy[1]) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
    if (l1Busy[0]) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2); }
    if (l1Busy[1]) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3); }
}

__aicore__ __attribute__((always_inline)) inline void RunNarrowCoopMix11Aic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t bi = cid / t.mStrips, mi = cid - bi * t.mStrips;
    uint32_t nSl = (t.K + 255u) >> 8, kPadAll = nSl << 8;
    uint32_t m0 = 0u, realM = 0u;
    CalcStrip16(t.M, t.mStrips, mi, m0, realM);
    uint32_t mrPad = (realM > 0u) ? Align16(realM) : 0u;
    bool needSC = (t.flags & 16u) != 0u;
    uint64_t bAllPl = Align512(static_cast<uint64_t>(kPadAll) * 16ULL * 2ULL);
    uint64_t aPl = Align512(32ULL * 256ULL * 2ULL);
    uint64_t bOffAll = static_cast<uint64_t>(get_block_num()) * static_cast<uint64_t>(nSl) * 2ULL * aPl;
    __gm__ uint8_t* myAWs = wsBase + static_cast<uint64_t>(cid) * static_cast<uint64_t>(nSl) * 2ULL * aPl;
    __gm__ uint8_t* batchBWs = wsBase + bOffAll + static_cast<uint64_t>(bi) * 2ULL * bAllPl;
    set_nd_para(1ULL);
    set_atomic_none();
    AscendC::CrossCoreWaitFlag<2>(5u);
    AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(6u);
    AscendC::CrossCoreWaitFlag<0>(6u);
    if (realM == 0u) {
        if (needSC) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(7u); AscendC::CrossCoreWaitFlag<0>(7u); }
        return;
    }
    LoadGmPairToL1Direct(reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__gm__ half*>(batchBWs), reinterpret_cast<__gm__ half*>(batchBWs + bAllPl), static_cast<uint16_t>(kPadAll));
    SyncMte2ToMte1(EVENT_ID4);
    NarrowCoopRunLoopAic(myAWs, aPl, mrPad, nSl);
    CubeFlushL0cToGm(cGm + (static_cast<uint64_t>(bi) * t.M + m0) * t.N, reinterpret_cast<__cc__ float*>(0x00000u), realM, t.N, t.N, mrPad, EVENT_ID6);
    if (needSC) {
        AscendC::CrossCoreSetFlag<0, PIPE_FIX>(7u);
        AscendC::CrossCoreWaitFlag<0>(7u);
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u);
    }
}

}  // namespace sgemm_v10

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
#include "sgemm_fp16_cube_ub_ops.h"

namespace sgemm_v10 {

static __aicore__ __attribute__((always_inline)) inline void NarrowLoadAPadded256(
    __ubuf__ float* ubDst, const __gm__ float* aSrc, uint32_t realR, uint32_t padR,
    uint32_t kLen, uint32_t K, bool allowContig, event_t evZero)
{
    if (padR > 0u && (realR < padR || kLen < 256u)) {
        VecDupZeroF32(ubDst, padR * 256u);
        set_flag(PIPE_V, PIPE_MTE2, evZero);
        wait_flag(PIPE_V, PIPE_MTE2, evZero);
    }
    if (realR == 0u) { return; }
    if (allowContig && kLen == K && kLen == 256u) {
        copy_gm_to_ubuf(ubDst, const_cast<__gm__ float*>(aSrc), 0, 1, static_cast<uint16_t>((realR * 256u) >> 3), 0, 0);
        return;
    }
    copy_gm_to_ubuf(
        ubDst, const_cast<__gm__ float*>(aSrc), 0, static_cast<uint16_t>(realR),
        static_cast<uint16_t>(kLen >> 3), static_cast<uint16_t>((K - kLen) >> 3),
        static_cast<uint16_t>((256u - kLen) >> 3));
}

static __aicore__ __attribute__((always_inline)) inline void NarrowRescale1DEpi(
    __ubuf__ float* ubC, __gm__ float* cTile, uint32_t totC, float scVal)
{
    Load1DContigToUb(ubC, cTile, totC);
    SyncMte2ToV(EVENT_ID0);
    vmuls(ubC, ubC, scVal, static_cast<uint8_t>(Align64(totC) >> 6), 1, 1, 8, 8);
    SyncVToMte3(EVENT_ID0);
    Store1DContigFromUb(cTile, ubC, totC);
}

struct NarrowEhi4Geom {
    uint32_t bi;
    uint32_t m0;
    uint32_t realM;
    uint32_t mrPad;
    uint32_t nSl;
    uint32_t rA0;
    uint32_t rA1;
    uint32_t realR0;
    uint32_t realR1;
    uint32_t a0Elems;
    uint32_t a1Elems;
    uint64_t aPl;
    uint64_t bPl;
    uint64_t slStr;
};

static __aicore__ __attribute__((always_inline)) inline NarrowEhi4Geom InitNarrowEhi4Geom(
    const PrivFastArgs& t, uint32_t cid)
{
    NarrowEhi4Geom g{};
    g.bi = cid / t.mStrips;
    uint32_t mi = cid - g.bi * t.mStrips;
    CalcStrip16(t.M, t.mStrips, mi, g.m0, g.realM);
    g.mrPad = Align16(g.realM);
    g.nSl = (t.K + 255u) >> 8;
    g.rA0 = (g.mrPad >= 32u) ? 24u : g.mrPad;
    g.rA1 = g.mrPad - g.rA0;
    g.realR0 = (g.realM < g.rA0) ? g.realM : g.rA0;
    g.realR1 = (g.realM > g.rA0) ? (g.realM - g.rA0) : 0u;
    g.a0Elems = g.rA0 * 256u;
    g.a1Elems = g.rA1 * 256u;
    g.aPl = Align512(static_cast<uint64_t>(g.mrPad) * 256ULL * 2ULL);
    g.bPl = Align512(256ULL * 16ULL * 2ULL);
    g.slStr = 2ULL * (g.aPl + g.bPl);
    return g;
}

static __aicore__ __attribute__((always_inline)) inline void NarrowEhi4LoadSliceAiv(
    __ubuf__ float* ubXS, __ubuf__ float* ubRawBS, const __gm__ float* aBatch, const __gm__ float* bBatch,
    const PrivFastArgs& t, const NarrowEhi4Geom& g, uint32_t kOff, uint32_t kLen,
    uint32_t sub, bool allowContig, event_t ev)
{
    if (sub == 0u) {
        NarrowLoadAPadded256(ubXS, aBatch + kOff, g.realR0, g.rA0, kLen, t.K, allowContig, ev);
    } else {
        NarrowLoadAPadded256(ubXS, aBatch + static_cast<uint64_t>(g.rA0) * t.K + kOff, g.realR1, g.rA1, kLen, t.K, allowContig, ev);
        copy_gm_to_ubuf(ubRawBS, const_cast<__gm__ float*>(bBatch + static_cast<uint64_t>(kOff) * t.N), 0, 1, static_cast<uint16_t>((kLen * t.N + 7u) >> 3), 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

static __aicore__ __attribute__((always_inline)) inline void NarrowEhi4PrepAndScaleAiv(
    __ubuf__ float* ubXS, const PrivFastArgs& t, const NarrowEhi4Geom& g,
    uint32_t sl, uint32_t s, uint32_t sub, uint8_t rTot)
{
    constexpr uint32_t bElems = 256u * 16u;
    if (sub == 1u) {
        uint32_t kOffC = sl << 8, kLenC = (t.K - kOffC < 256u) ? (t.K - kOffC) : 256u;
        uint32_t validB = kLenC << 4;
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubXS + g.a1Elems), reinterpret_cast<__ubuf__ uint32_t*>(0x1C500u), s ? 0x24700u : 0x20600u, 8, static_cast<uint8_t>(validB >> 6));
        if (kLenC < 256u) { VecDupZeroF32(ubXS + g.a1Elems + validB, bElems - validB); }
        pipe_barrier(PIPE_V);
    }
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u, didS = false;
    float saVal = t.sa, sbVal = t.sb;
    if (sub == 0u && needSA) { vmuls(ubXS, ubXS, saVal, rTot, 1, 1, 8, 8); didS = true; }
    if (sub == 1u && g.a1Elems > 0u && needSA) { vmuls(ubXS, ubXS, saVal, static_cast<uint8_t>(g.a1Elems >> 6), 1, 1, 8, 8); didS = true; }
    if (sub == 1u && needSB) { vmuls(ubXS + g.a1Elems, ubXS + g.a1Elems, sbVal, static_cast<uint8_t>(bElems >> 6), 1, 1, 8, 8); didS = true; }
    if (didS) { pipe_barrier(PIPE_V); }
}

static __aicore__ __attribute__((always_inline)) inline void NarrowEhi4StorePlaneAiv(
    __gm__ half* dstA, __gm__ half* dstB, __ubuf__ half* ubSrc, const NarrowEhi4Geom& g, uint32_t sub)
{
    if (sub == 0u) {
        copy_ubuf_to_gm(dstA, ubSrc, 0, 1, static_cast<uint16_t>(g.a0Elems >> 4), 0, 0);
        return;
    }
    if (g.a1Elems > 0u) { copy_ubuf_to_gm(dstA + g.a0Elems, ubSrc, 0, 1, static_cast<uint16_t>(g.a1Elems >> 4), 0, 0); }
    copy_ubuf_to_gm(dstB, ubSrc + g.a1Elems, 0, 1, 256u, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void NarrowEhi4EmitSliceAiv(
    __ubuf__ float* ubXS, __ubuf__ half* ubHS, __ubuf__ half* ubLS, __ubuf__ float* ubY,
    __gm__ uint8_t* sp, const PrivFastArgs& t, const NarrowEhi4Geom& g,
    uint32_t sl, uint32_t s, uint32_t sub, uint8_t rTot,
    event_t evC, event_t evH, event_t evL)
{
    wait_flag(PIPE_MTE2, PIPE_V, evC);
    NarrowEhi4PrepAndScaleAiv(ubXS, t, g, sl, s, sub, rTot);
    if (sl >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evH); }
    vconv_f322f16(ubHS, ubXS, rTot, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, evH); pipe_barrier(PIPE_V); wait_flag(PIPE_V, PIPE_MTE3, evH);
    NarrowEhi4StorePlaneAiv(reinterpret_cast<__gm__ half*>(sp), reinterpret_cast<__gm__ half*>(sp + 2ULL * g.aPl), ubHS, g, sub);
    if (sl + 2u < g.nSl) { set_flag(PIPE_MTE3, PIPE_V, evH); }
    if (sl == 0u) { AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(5u); }
    vconv_f162f32(ubY, ubHS, rTot, 1, 1, 8, 4); pipe_barrier(PIPE_V);
    vsub(ubY, ubXS, ubY, rTot, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f16(ubLS, ubY, rTot, 1, 1, 4, 8);
    SyncVToMte3(evL);
    NarrowEhi4StorePlaneAiv(reinterpret_cast<__gm__ half*>(sp + g.aPl), reinterpret_cast<__gm__ half*>(sp + 2ULL * g.aPl + g.bPl), ubLS, g, sub);
    if (sl + 2u < g.nSl) { set_flag(PIPE_MTE3, PIPE_MTE2, evC); set_flag(PIPE_MTE3, PIPE_V, evL); }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(sl);
}

__aicore__ __attribute__((always_inline)) inline void RunNarrowEhi4SlotAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    ResetMaskNormFull();
    NarrowEhi4Geom g = InitNarrowEhi4Geom(t, cid);
    if (g.realM == 0u) { return; }
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    const __gm__ float* aBatch = aGm + (static_cast<uint64_t>(g.bi) * t.M + g.m0) * t.K;
    const __gm__ float* bBatch = bGm + static_cast<uint64_t>(g.bi) * t.K * t.N;
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x07100u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x0E200u), reinterpret_cast<__ubuf__ half*>(0x11B00u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x00000u), reinterpret_cast<__ubuf__ half*>(0x07100u)};
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x15400u);
    __ubuf__ float* ubRawB[2] = {reinterpret_cast<__ubuf__ float*>(0x20700u), reinterpret_cast<__ubuf__ float*>(0x24800u)};
    uint8_t rTot = static_cast<uint8_t>(((sub == 0u) ? g.a0Elems : (g.a1Elems + 4096u)) >> 6);
    NarrowEhi4LoadSliceAiv(ubX[0], ubRawB[0], aBatch, bBatch, t, g, 0u, (t.K < 256u) ? t.K : 256u, sub, true, EVENT_ID0);
    if (sub == 1u) {
        BuildPad16GatherTable(reinterpret_cast<__ubuf__ float*>(0x20600u), reinterpret_cast<__ubuf__ uint32_t*>(0x1C500u), reinterpret_cast<__ubuf__ int32_t*>(0x28900u), t.N, 256u, 256u);
        vector_dup(reinterpret_cast<__ubuf__ float*>(0x24700u), 0.0f, 1, 1, 1, 8, 0);
    }
    for (uint32_t sl = 0u; sl < g.nSl; ++sl) {
        uint32_t s = sl & 1u, ns = s ^ 1u;
        event_t evC = s ? EVENT_ID1 : EVENT_ID0, evN = ns ? EVENT_ID1 : EVENT_ID0;
        event_t evLN = ns ? EVENT_ID5 : EVENT_ID4;
        if (sl + 1u < g.nSl) {
            if (sl >= 1u) { wait_flag(PIPE_MTE3, PIPE_MTE2, evN); wait_flag(PIPE_MTE3, PIPE_V, evLN); }
            uint32_t kOffN = (sl + 1u) << 8, kLenN = (t.K - kOffN < 256u) ? (t.K - kOffN) : 256u;
            NarrowEhi4LoadSliceAiv(ubX[ns], ubRawB[ns], aBatch, bBatch, t, g, kOffN, kLenN, sub, false, evN);
        }
        NarrowEhi4EmitSliceAiv(ubX[s], ubH[s], ubL[s], ubY, myWs + static_cast<uint64_t>(sl) * g.slStr, t, g, sl, s, sub, rTot, evC, s ? EVENT_ID3 : EVENT_ID2, s ? EVENT_ID5 : EVENT_ID4);
    }
    if ((t.flags & 16u) != 0u) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        AscendC::CrossCoreWaitFlag<2>(4u);
        if (sub == 0u) { NarrowRescale1DEpi(ubX[0], cGm + (static_cast<uint64_t>(g.bi) * t.M + g.m0) * t.N, g.realM * t.N, t.sc); }
    }
}

static __aicore__ __attribute__((always_inline)) inline void NarrowEhi4Slice0Aic(
    __gm__ uint8_t* myWs, const NarrowEhi4Geom& g, uint32_t& busy)
{
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    AscendC::CrossCoreWaitFlag<2>(5u);
    LoadGmToL1Nd2Nz(reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__gm__ half*>(myWs), static_cast<uint16_t>(g.mrPad), 256u, 256u, static_cast<uint16_t>(g.mrPad));
    LoadGmToL1Direct(reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__gm__ half*>(myWs + 2ULL * g.aPl), 256u);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL0AFast(reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__cbuf__ half*>(0x00000u), g.mrPad, 16u, 0u);
    load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cbuf__ half*>(0x08000u), 0, 16u, 1, 0, true);
    SyncMte1ToM(EVENT_ID0);
    mad(l0c, reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x0000u), static_cast<uint16_t>(g.mrPad), 256u, 16u, 0, false, false, true);
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(reinterpret_cast<__cbuf__ half*>(0x04000u), reinterpret_cast<__gm__ half*>(myWs + g.aPl), static_cast<uint16_t>(g.mrPad), 256u, 256u, static_cast<uint16_t>(g.mrPad));
    LoadGmToL1Direct(reinterpret_cast<__cbuf__ half*>(0x0C000u), reinterpret_cast<__gm__ half*>(myWs + 2ULL * g.aPl + g.bPl), 256u);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL0AFast(reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__cbuf__ half*>(0x04000u), g.mrPad, 16u, 0u);
    load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cbuf__ half*>(0x0C000u), 0, 16u, 1, 0, true);
    SyncMte1ToM(EVENT_ID0);
    CubeDekker2CrossMad(l0c, reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x4000u), static_cast<uint16_t>(g.mrPad), 256u, 16u, true, true, false);
    if (g.nSl > 2u) { set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); busy |= 1u; }
}

__aicore__ __attribute__((always_inline)) inline void RunNarrowEhi4SlotAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(6);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    NarrowEhi4Geom g = InitNarrowEhi4Geom(t, cid);
    if (g.realM == 0u) { return; }
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    set_nd_para(1ULL); set_atomic_none(); pipe_barrier(PIPE_FIX);
    uint32_t busy = 0u;
    NarrowEhi4Slice0Aic(myWs, g, busy);
    for (uint32_t sl = 1u; sl < g.nSl; ++sl) {
        uint32_t s = sl & 1u;
        event_t evL = s ? EVENT_ID1 : EVENT_ID0, evM = s ? EVENT_ID3 : EVENT_ID2;
        AscendC::CrossCoreWaitFlag<2>(sl);
        __gm__ uint8_t* sp = myWs + static_cast<uint64_t>(sl) * g.slStr;
        uint32_t l1Base = sl << 16;
        __cbuf__ half* l1AH = reinterpret_cast<__cbuf__ half*>(l1Base + 0x0000u), *l1AL = reinterpret_cast<__cbuf__ half*>(l1Base + 0x4000u);
        __cbuf__ half* l1BH = reinterpret_cast<__cbuf__ half*>(l1Base + 0x8000u), *l1BL = reinterpret_cast<__cbuf__ half*>(l1Base + 0xC000u);
        LoadGmPairToL1Nd2Nz(l1AH, l1AL, reinterpret_cast<__gm__ half*>(sp), reinterpret_cast<__gm__ half*>(sp + g.aPl), static_cast<uint16_t>(g.mrPad), 256u, 256u, static_cast<uint16_t>(g.mrPad));
        LoadGmPairToL1Direct(l1BH, l1BL, reinterpret_cast<__gm__ half*>(sp + 2ULL * g.aPl), reinterpret_cast<__gm__ half*>(sp + 2ULL * g.aPl + g.bPl), 256u);
        set_flag(PIPE_MTE2, PIPE_MTE1, evL);
        if ((busy & (1u << s)) != 0u) { wait_flag(PIPE_M, PIPE_MTE1, evM); busy &= ~(1u << s); }
        wait_flag(PIPE_MTE2, PIPE_MTE1, evL);
        __ca__ half* l0aH = reinterpret_cast<__ca__ half*>(s ? 0x8000u : 0x0000u), *l0aL = reinterpret_cast<__ca__ half*>(s ? 0xC000u : 0x4000u);
        __cb__ half* l0bH = reinterpret_cast<__cb__ half*>(s ? 0x8000u : 0x0000u), *l0bL = reinterpret_cast<__cb__ half*>(s ? 0xC000u : 0x4000u);
        LoadL0AFast(l0aH, l1AH, g.mrPad, 16u, 0u); LoadL0AFast(l0aL, l1AL, g.mrPad, 16u, 0u);
        load_cbuf_to_cb(l0bH, l1BH, 0, 16u, 1, 0, true); load_cbuf_to_cb(l0bL, l1BL, 0, 16u, 1, 0, true);
        SyncMte1ToM(evM);
        pipe_barrier(PIPE_M);
        CubeDekker3Mad(l0c, l0aH, l0aL, l0bH, l0bL, static_cast<uint16_t>(g.mrPad), 256u, 16u, false, true);
        if (sl + 2u < g.nSl) { set_flag(PIPE_M, PIPE_MTE1, evM); busy |= (1u << s); }
    }
    if ((busy & 1u) != 0u) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if ((busy & 2u) != 0u) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
    CubeFlushL0cToGm(cGm + (static_cast<uint64_t>(g.bi) * t.M + g.m0) * t.N, l0c, g.realM, t.N, t.N, g.mrPad, EVENT_ID6);
    if ((t.flags & 16u) != 0u) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

}  // namespace sgemm_v10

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

struct LeanK2StageGeom {
    uint32_t curTk;
    uint32_t aCnt;
    uint32_t bRowStart;
    uint32_t bRows;
    uint32_t bOff;
    uint32_t bCnt;
};

static __aicore__ __attribute__((always_inline)) inline LeanK2StageGeom CalcLeanK2Stage(
    uint32_t mr, uint32_t nr, uint32_t ct, uint32_t sub)
{
    uint32_t br0 = (mr < nr) ? (((ct * (nr - mr)) / (2u * nr)) & ~1u) : 0u;
    LeanK2StageGeom g{};
    g.curTk = ct;
    g.aCnt = (sub == 0u) ? (mr * ct) : 0u;
    g.bRowStart = (sub == 0u) ? 0u : br0;
    g.bRows = (sub == 0u) ? br0 : (ct - br0);
    g.bOff = g.bRowStart * nr;
    g.bCnt = g.bRows * nr;
    return g;
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2LoadStageAiv(
    __ubuf__ float* ubXS, const __gm__ float* aBatch, const __gm__ float* bBatch,
    uint32_t mr, uint32_t nr, uint32_t kOff, const PrivFastArgs& t,
    const LeanK2StageGeom& sg, event_t ev)
{
    if (sg.aCnt > 0u) {
        copy_gm_to_ubuf(
            ubXS, const_cast<__gm__ float*>(aBatch + kOff), 0,
            static_cast<uint16_t>(mr), static_cast<uint16_t>(sg.curTk >> 3),
            static_cast<uint16_t>((t.K - sg.curTk) >> 3), 0);
    }
    if (sg.bCnt > 0u) {
        const __gm__ float* bSrc = bBatch + static_cast<uint64_t>(kOff + sg.bRowStart) * t.N;
        CopyRectGmToUb(ubXS + sg.aCnt, bSrc, sg.bRows, nr, t.N);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2StoreStagePlane(
    __gm__ half* dstA, __gm__ half* dstB, __ubuf__ half* ubSrc, const LeanK2StageGeom& sg)
{
    if (sg.aCnt > 0u) { copy_ubuf_to_gm(dstA, ubSrc, 0, 1, static_cast<uint16_t>(sg.aCnt >> 4), 0, 0); }
    if (sg.bCnt > 0u) { copy_ubuf_to_gm(dstB + sg.bOff, ubSrc + sg.aCnt, 0, 1, static_cast<uint16_t>(sg.bCnt >> 4), 0, 0); }
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2EmitStageAiv(
    __ubuf__ float* ubXS, __ubuf__ half* ubHS, __ubuf__ half* ubLS, __ubuf__ float* ubY,
    __gm__ uint8_t* sPtr, uint64_t aPl, uint64_t bPl, const PrivFastArgs& t,
    const LeanK2StageGeom& sg, uint32_t st, bool bigUb, bool needSA, bool needSB)
{
    event_t evIn = (st == 0u) ? EVENT_ID0 : EVENT_ID1;
    event_t evLo = (st == 0u) ? EVENT_ID2 : EVENT_ID3;
    wait_flag(PIPE_MTE2, PIPE_V, evIn);
    uint32_t myTot = sg.aCnt + sg.bCnt;
    bool didS = false;
    if (sg.aCnt > 0u && needSA) { VecMulsF32Chunked(ubXS, ubXS, t.sa, Align64(sg.aCnt)); didS = true; }
    if (sg.bCnt > 0u && needSB) { VecMulsF32Chunked(ubXS + sg.aCnt, ubXS + sg.aCnt, t.sb, Align64(sg.bCnt)); didS = true; }
    if (didS) { pipe_barrier(PIPE_V); }
    if (bigUb && st == 1u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); }
    VecConvF322F16Chunked(ubHS, ubXS, Align64(myTot));
    set_flag(PIPE_V, PIPE_MTE3, evIn);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, evIn);
    LeanK2StoreStagePlane(reinterpret_cast<__gm__ half*>(sPtr), reinterpret_cast<__gm__ half*>(sPtr + 2ULL * aPl), ubHS, sg);
    if (bigUb && st == 0u) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>((st == 0u) ? 0u : 5u);
    DekkerEmitLoChunkedInUb(ubLS, ubXS, ubHS, ubY, myTot, bigUb ? 8064u : 12288u, false);
    SyncVToMte3(evLo);
    LeanK2StoreStagePlane(reinterpret_cast<__gm__ half*>(sPtr + aPl), reinterpret_cast<__gm__ half*>(sPtr + 2ULL * aPl + bPl), ubLS, sg);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>((st == 0u) ? 1u : 2u);
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2RescaleHalf64(
    __ubuf__ float* ubE, __gm__ float* cPtr, uint32_t hr, uint32_t N, float scVal, uint32_t waitFlag, event_t ev)
{
    AscendC::CrossCoreWaitFlag<2>(waitFlag);
    uint16_t gap = static_cast<uint16_t>((N - 64u) >> 3);
    copy_gm_to_ubuf(ubE, cPtr, 0, static_cast<uint16_t>(hr), 8u, gap, 0);
    SyncMte2ToV(ev);
    vmuls(ubE, ubE, scVal, static_cast<uint8_t>((hr * 64u) >> 6), 1, 1, 8, 8);
    SyncVToMte3(ev);
    copy_ubuf_to_gm(cPtr, ubE, 0, static_cast<uint16_t>(hr), 8u, 0, gap);
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2EpilogueAiv(
    __gm__ float* cGm, const PrivFastArgs& t, const PrivTileCoord& c, uint32_t sub)
{
    uint32_t hr = c.mr >> 1;
    uint32_t r0 = (sub == 0u) ? 0u : hr;
    __gm__ float* cTile = cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0 + r0) * t.N + c.n0;
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    if (c.mr == 64u && c.nr == 128u) {
        LeanK2RescaleHalf64(reinterpret_cast<__ubuf__ float*>(0x00000u), cTile, hr, t.N, t.sc, 3u, EVENT_ID0);
        LeanK2RescaleHalf64(reinterpret_cast<__ubuf__ float*>(0x10000u), cTile + 64u, hr, t.N, t.sc, 4u, EVENT_ID1);
        return;
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    AscendC::CrossCoreWaitFlag<2>(4u);
    __ubuf__ float* ubE = reinterpret_cast<__ubuf__ float*>(0x00000u);
    CopyRectGmToUb(ubE, cTile, hr, c.nr, t.N);
    SyncMte2ToV(EVENT_ID0);
    VecMulsF32Chunked(ubE, ubE, t.sc, Align64(hr * c.nr));
    SyncVToMte3(EVENT_ID0);
    CopyRectUbToGm(cTile, ubE, hr, c.nr, t.N);
}

__aicore__ __attribute__((always_inline)) inline void RunLeanK2DbAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    PreloadIcache(6);
    ResetMaskNormFull();
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * 128ULL * 2ULL);
    uint64_t bPl = Align512(128ULL * static_cast<uint64_t>(c.nr) * 2ULL);
    uint64_t slotBytes = 2ULL * (aPl + bPl);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    uint32_t br0Max = (c.mr < c.nr) ? (((128u * (c.nr - c.mr)) / (2u * c.nr)) & ~1u) : 0u;
    bool bigUb = (c.mr * 128u + br0Max * c.nr > 12288u) || ((128u - br0Max) * c.nr > 12288u);
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(bigUb ? 0x10000u : 0x0C000u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(bigUb ? 0x20100u : 0x18000u), reinterpret_cast<__ubuf__ half*>(bigUb ? 0x20100u : 0x1E000u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x00000u), reinterpret_cast<__ubuf__ half*>(bigUb ? 0x10000u : 0x0C000u)};
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(bigUb ? 0x28200u : 0x24000u);
    const __gm__ float* aBatch = aGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.K;
    const __gm__ float* bBatch = bGm + static_cast<uint64_t>(c.b) * t.K * t.N + c.n0;
    LeanK2StageGeom sg[2] = {CalcLeanK2Stage(c.mr, c.nr, 128u, sub), CalcLeanK2Stage(c.mr, c.nr, t.K - 128u, sub)};
    LeanK2LoadStageAiv(ubX[0], aBatch, bBatch, c.mr, c.nr, 0u, t, sg[0], EVENT_ID0);
    LeanK2LoadStageAiv(ubX[1], aBatch, bBatch, c.mr, c.nr, 128u, t, sg[1], EVENT_ID1);
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u;
    for (uint32_t st = 0u; st < 2u; ++st) {
        LeanK2EmitStageAiv(ubX[st], ubH[st], ubL[st], ubY, myWs + static_cast<uint64_t>(st) * slotBytes, aPl, bPl, t, sg[st], st, bigUb, needSA, needSB);
    }
    if ((t.flags & 16u) != 0u) {
        LeanK2EpilogueAiv(cGm, t, c, sub);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2Fast64Phase0Aic(
    __gm__ half* wsAhi0, __gm__ half* wsAlo0, __gm__ half* wsBhi0, __gm__ half* wsBlo0)
{
    __cbuf__ half* l1Ahi0 = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo0 = reinterpret_cast<__cbuf__ half*>(0x08000u);
    __cbuf__ half* l1Bhi0 = reinterpret_cast<__cbuf__ half*>(0x10000u), *l1Blo0 = reinterpret_cast<__cbuf__ half*>(0x18000u);
    __ca__ half* l0aH0[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x2000u)};
    __ca__ half* l0aL0[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0x6000u)};
    __cb__ half* l0bH0[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x2000u)};
    __cb__ half* l0bH1[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0x6000u)};
    __cb__ half* l0bL0[2] = {reinterpret_cast<__cb__ half*>(0x8000u), reinterpret_cast<__cb__ half*>(0xA000u)};
    __cb__ half* l0bL1[2] = {reinterpret_cast<__cb__ half*>(0xC000u), reinterpret_cast<__cb__ half*>(0xE000u)};
    __cc__ float* l0c[2] = {reinterpret_cast<__cc__ float*>(0x00000u), reinterpret_cast<__cc__ float*>(0x04000u)};
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(l1Ahi0, wsAhi0, 64u, 128u, 128u, 64u);
    LoadGmToL1Nd2Nz(l1Bhi0, wsBhi0, 128u, 128u, 128u, 128u);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL0AFast(l0aH0[0], l1Ahi0, 64u, 4u, 0u); LoadL0AFast(l0aH0[1], l1Ahi0, 64u, 4u, 4u);
    LoadL0BFast(l0bH0[0], l1Bhi0, 4u, 4u, 8u, 0u, 0u); LoadL0BFast(l0bH0[1], l1Bhi0, 4u, 4u, 8u, 4u, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    LoadL0BFast(l0bH1[0], l1Bhi0, 4u, 4u, 8u, 0u, 4u); LoadL0BFast(l0bH1[1], l1Bhi0, 4u, 4u, 8u, 4u, 4u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c[0], l0aH0[0], l0bH0[0], 64u, 64u, 64u, 0, false, false, true);
    mad(l0c[0], l0aH0[1], l0bH0[1], 64u, 64u, 64u, 0, false, false, false);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0c[1], l0aH0[0], l0bH1[0], 64u, 64u, 64u, 0, false, false, true);
    mad(l0c[1], l0aH0[1], l0bH1[1], 64u, 64u, 64u, 0, false, false, false);
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo0, wsAlo0, 64u, 128u, 128u, 64u);
    LoadGmToL1Nd2Nz(l1Blo0, wsBlo0, 128u, 128u, 128u, 128u);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL0AFast(l0aL0[0], l1Alo0, 64u, 4u, 0u); LoadL0AFast(l0aL0[1], l1Alo0, 64u, 4u, 4u);
    LoadL0BFast(l0bL0[0], l1Blo0, 4u, 4u, 8u, 0u, 0u); LoadL0BFast(l0bL0[1], l1Blo0, 4u, 4u, 8u, 4u, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    LoadL0BFast(l0bL1[0], l1Blo0, 4u, 4u, 8u, 0u, 4u); LoadL0BFast(l0bL1[1], l1Blo0, 4u, 4u, 8u, 4u, 4u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    CubeDekker2CrossMad(l0c[0], l0aH0[0], l0aL0[0], l0bH0[0], l0bL0[0], 64u, 64u, 64u, false, false, false);
    CubeDekker2CrossMad(l0c[0], l0aH0[1], l0aL0[1], l0bH0[1], l0bL0[1], 64u, 64u, 64u, false, false, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    CubeDekker2CrossMad(l0c[1], l0aH0[0], l0aL0[0], l0bH1[0], l0bL1[0], 64u, 64u, 64u, false, false, false);
    CubeDekker2CrossMad(l0c[1], l0aH0[1], l0aL0[1], l0bH1[1], l0bL1[1], 64u, 64u, 64u, false, false, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2Fast64Phase1HiAic(
    __gm__ half* wsAhi1, __gm__ half* wsBhi1, uint32_t curTk1, uint32_t numSub1)
{
    __cbuf__ half* l1Ahi1 = reinterpret_cast<__cbuf__ half*>(0x20000u), *l1Bhi1 = reinterpret_cast<__cbuf__ half*>(0x30000u);
    __ca__ half* l0aH1[2] = {reinterpret_cast<__ca__ half*>(0x8000u), reinterpret_cast<__ca__ half*>(0xA000u)};
    __cb__ half* l0bH0[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x2000u)};
    __cb__ half* l0bH1[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0x6000u)};
    __cc__ float* l0c[2] = {reinterpret_cast<__cc__ float*>(0x00000u), reinterpret_cast<__cc__ float*>(0x04000u)};
    AscendC::CrossCoreWaitFlag<2>(5u);
    LoadGmToL1Nd2Nz(l1Ahi1, wsAhi1, 64u, static_cast<uint16_t>(curTk1), static_cast<uint16_t>(curTk1), 64u);
    LoadGmToL1Nd2Nz(l1Bhi1, wsBhi1, static_cast<uint16_t>(curTk1), 128u, 128u, static_cast<uint16_t>(curTk1));
    SyncMte2ToMte1(EVENT_ID4);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL0AFast(l0aH1[ks], l1Ahi1, 64u, cTk >> 4, ks * 4u);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL0BFast(l0bH0[ks], l1Bhi1, cTk >> 4, 4u, curTk1 >> 4, ks * 4u, 0u);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL0BFast(l0bH1[ks], l1Bhi1, cTk >> 4, 4u, curTk1 >> 4, ks * 4u, 4u);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        mad(l0c[0], l0aH1[ks], l0bH0[ks], 64u, static_cast<uint16_t>(cTk), 64u, 0, false, false, false);
        if (cTk < 64u) { pipe_barrier(PIPE_M); }
    }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        mad(l0c[1], l0aH1[ks], l0bH1[ks], 64u, static_cast<uint16_t>(cTk), 64u, 0, false, false, false);
        if (cTk < 64u) { pipe_barrier(PIPE_M); }
    }
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2Fast64Phase1LoAic(
    __gm__ half* wsAlo1, __gm__ half* wsBlo1, __gm__ float* cDst,
    uint32_t N, uint32_t curTk1, uint32_t numSub1, bool needSC)
{
    __cbuf__ half* l1Alo1 = reinterpret_cast<__cbuf__ half*>(0x28000u), *l1Blo1 = reinterpret_cast<__cbuf__ half*>(0x38000u);
    __ca__ half* l0aH1[2] = {reinterpret_cast<__ca__ half*>(0x8000u), reinterpret_cast<__ca__ half*>(0xA000u)};
    __ca__ half* l0aL1[2] = {reinterpret_cast<__ca__ half*>(0xC000u), reinterpret_cast<__ca__ half*>(0xE000u)};
    __cb__ half* l0bH0[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x2000u)};
    __cb__ half* l0bH1[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0x6000u)};
    __cb__ half* l0bL0[2] = {reinterpret_cast<__cb__ half*>(0x8000u), reinterpret_cast<__cb__ half*>(0xA000u)};
    __cb__ half* l0bL1[2] = {reinterpret_cast<__cb__ half*>(0xC000u), reinterpret_cast<__cb__ half*>(0xE000u)};
    __cc__ float* l0c[2] = {reinterpret_cast<__cc__ float*>(0x00000u), reinterpret_cast<__cc__ float*>(0x04000u)};
    AscendC::CrossCoreWaitFlag<2>(2u);
    LoadGmToL1Nd2Nz(l1Alo1, wsAlo1, 64u, static_cast<uint16_t>(curTk1), static_cast<uint16_t>(curTk1), 64u);
    LoadGmToL1Nd2Nz(l1Blo1, wsBlo1, static_cast<uint16_t>(curTk1), 128u, 128u, static_cast<uint16_t>(curTk1));
    SyncMte2ToMte1(EVENT_ID5);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL0AFast(l0aL1[ks], l1Alo1, 64u, cTk >> 4, ks * 4u);
        LoadL0BFast(l0bL0[ks], l1Blo1, cTk >> 4, 4u, curTk1 >> 4, ks * 4u, 0u);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL0BFast(l0bL1[ks], l1Blo1, cTk >> 4, 4u, curTk1 >> 4, ks * 4u, 4u);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        CubeDekker2CrossMad(l0c[0], l0aH1[ks], l0aL1[ks], l0bH0[ks], l0bL0[ks], 64u, static_cast<uint16_t>(cTk), 64u, false, cTk < 64u, cTk < 64u);
    }
    CubeFlushL0cToGm(cDst, l0c[0], 64u, 64u, N, 64u, EVENT_ID6);
    if (needSC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(3u); }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        CubeDekker2CrossMad(l0c[1], l0aH1[ks], l0aL1[ks], l0bH1[ks], l0bL1[ks], 64u, static_cast<uint16_t>(cTk), 64u, false, cTk < 64u, cTk < 64u);
    }
    CubeFlushL0cToGm(cDst + 64u, l0c[1], 64u, 64u, N, 64u, EVENT_ID7);
    if (needSC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2GenPhase0Aic(
    __gm__ half* wsAhi0, __gm__ half* wsAlo0, __gm__ half* wsBhi0, __gm__ half* wsBlo0,
    uint32_t mr, uint32_t nr)
{
    __cbuf__ half* l1Ahi0 = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo0 = reinterpret_cast<__cbuf__ half*>(0x08000u);
    __cbuf__ half* l1Bhi0 = reinterpret_cast<__cbuf__ half*>(0x10000u), *l1Blo0 = reinterpret_cast<__cbuf__ half*>(0x18000u);
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    bool nb64 = (mr * nr < 4096u);
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(l1Ahi0, wsAhi0, static_cast<uint16_t>(mr), 128u, 128u, static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Bhi0, wsBhi0, 128u, static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), 128u);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL1ToL0A(l0aHi[0], l1Ahi0, mr, 64u, 128u, 0u, false); LoadL1ToL0B(l0bHi[0], l1Bhi0, 64u, nr, 128u, nr, 0u, 0u, false);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    LoadL1ToL0A(l0aHi[1], l1Ahi0, mr, 64u, 128u, 4u, false); LoadL1ToL0B(l0bHi[1], l1Bhi0, 64u, nr, 128u, nr, 4u, 0u, false);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, l0aHi[0], l0bHi[0], static_cast<uint16_t>(mr), 64u, static_cast<uint16_t>(nr), 0, false, false, true);
    if (nb64) { pipe_barrier(PIPE_M); }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0c, l0aHi[1], l0bHi[1], static_cast<uint16_t>(mr), 64u, static_cast<uint16_t>(nr), 0, false, false, false);
    if (nb64) { pipe_barrier(PIPE_M); }
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo0, wsAlo0, static_cast<uint16_t>(mr), 128u, 128u, static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Blo0, wsBlo0, 128u, static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), 128u);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL1ToL0A(l0aLo[0], l1Alo0, mr, 64u, 128u, 0u, false); LoadL1ToL0B(l0bLo[0], l1Blo0, 64u, nr, 128u, nr, 0u, 0u, false);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    LoadL1ToL0A(l0aLo[1], l1Alo0, mr, 64u, 128u, 4u, false); LoadL1ToL0B(l0bLo[1], l1Blo0, 64u, nr, 128u, nr, 4u, 0u, false);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    CubeDekker2CrossMad(l0c, l0aHi[0], l0aLo[0], l0bHi[0], l0bLo[0], static_cast<uint16_t>(mr), 64u, static_cast<uint16_t>(nr), false, nb64, nb64);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    CubeDekker2CrossMad(l0c, l0aHi[1], l0aLo[1], l0bHi[1], l0bLo[1], static_cast<uint16_t>(mr), 64u, static_cast<uint16_t>(nr), false, nb64, nb64);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2GenPhase1HiAic(
    __gm__ half* wsAhi1, __gm__ half* wsBhi1, uint32_t mr, uint32_t nr, uint32_t curTk1, uint32_t numSub1)
{
    __cbuf__ half* l1Ahi1 = reinterpret_cast<__cbuf__ half*>(0x20000u), *l1Bhi1 = reinterpret_cast<__cbuf__ half*>(0x30000u);
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    AscendC::CrossCoreWaitFlag<2>(5u);
    LoadGmToL1Nd2Nz(l1Ahi1, wsAhi1, static_cast<uint16_t>(mr), static_cast<uint16_t>(curTk1), static_cast<uint16_t>(curTk1), static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Bhi1, wsBhi1, static_cast<uint16_t>(curTk1), static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), static_cast<uint16_t>(curTk1));
    SyncMte2ToMte1(EVENT_ID4);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        wait_flag(PIPE_M, PIPE_MTE1, (ks == 0u) ? EVENT_ID2 : EVENT_ID3);
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL1ToL0A(l0aHi[ks], l1Ahi1, mr, cTk, curTk1, ks * 4u, false);
        LoadL1ToL0B(l0bHi[ks], l1Bhi1, cTk, nr, curTk1, nr, ks * 4u, 0u, false);
        set_flag(PIPE_MTE1, PIPE_M, (ks == 0u) ? EVENT_ID0 : EVENT_ID1);
    }
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        wait_flag(PIPE_MTE1, PIPE_M, (ks == 0u) ? EVENT_ID0 : EVENT_ID1);
        mad(l0c, l0aHi[ks], l0bHi[ks], static_cast<uint16_t>(mr), static_cast<uint16_t>(cTk), static_cast<uint16_t>(nr), 0, false, false, false);
        if ((mr * nr < 4096u) || (cTk < 64u)) { pipe_barrier(PIPE_M); }
    }
}

static __aicore__ __attribute__((always_inline)) inline void LeanK2GenPhase1LoAic(
    __gm__ half* wsAlo1, __gm__ half* wsBlo1, __gm__ float* cDst,
    uint32_t mr, uint32_t nr, uint32_t N, uint32_t curTk1, uint32_t numSub1, bool needSC)
{
    __cbuf__ half* l1Alo1 = reinterpret_cast<__cbuf__ half*>(0x28000u), *l1Blo1 = reinterpret_cast<__cbuf__ half*>(0x38000u);
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    AscendC::CrossCoreWaitFlag<2>(2u);
    LoadGmToL1Nd2Nz(l1Alo1, wsAlo1, static_cast<uint16_t>(mr), static_cast<uint16_t>(curTk1), static_cast<uint16_t>(curTk1), static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Blo1, wsBlo1, static_cast<uint16_t>(curTk1), static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), static_cast<uint16_t>(curTk1));
    SyncMte2ToMte1(EVENT_ID5);
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        LoadL1ToL0A(l0aLo[ks], l1Alo1, mr, cTk, curTk1, ks * 4u, false);
        LoadL1ToL0B(l0bLo[ks], l1Blo1, cTk, nr, curTk1, nr, ks * 4u, 0u, false);
        set_flag(PIPE_MTE1, PIPE_M, (ks == 0u) ? EVENT_ID2 : EVENT_ID3);
    }
    for (uint32_t ks = 0u; ks < numSub1; ++ks) {
        uint32_t cTk = (curTk1 - ks * 64u < 64u) ? (curTk1 - ks * 64u) : 64u;
        bool nb = (mr * nr < 4096u) || (cTk < 64u);
        wait_flag(PIPE_MTE1, PIPE_M, (ks == 0u) ? EVENT_ID2 : EVENT_ID3);
        CubeDekker2CrossMad(l0c, l0aHi[ks], l0aLo[ks], l0bHi[ks], l0bLo[ks], static_cast<uint16_t>(mr), static_cast<uint16_t>(cTk), static_cast<uint16_t>(nr), false, nb, nb);
    }
    if (numSub1 == 1u) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
    CubeFlushL0cToGm(cDst, l0c, mr, nr, N, mr, EVENT_ID6);
    if (needSC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

__aicore__ __attribute__((always_inline)) inline void RunLeanK2DbAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * 128ULL * 2ULL);
    uint64_t bPl = Align512(128ULL * static_cast<uint64_t>(c.nr) * 2ULL);
    uint64_t slotBytes = 2ULL * (aPl + bPl);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __gm__ float* cDst = cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0;
    PreloadIcache(6);
    set_nd_para(1ULL);
    set_atomic_none();
    pipe_barrier(PIPE_FIX);
    __gm__ half* wsAhi0 = reinterpret_cast<__gm__ half*>(myWs), *wsAlo0 = reinterpret_cast<__gm__ half*>(myWs + aPl);
    __gm__ half* wsBhi0 = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl), *wsBlo0 = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl);
    __gm__ uint8_t* sPtr1 = myWs + slotBytes;
    __gm__ half* wsAhi1 = reinterpret_cast<__gm__ half*>(sPtr1), *wsAlo1 = reinterpret_cast<__gm__ half*>(sPtr1 + aPl);
    __gm__ half* wsBhi1 = reinterpret_cast<__gm__ half*>(sPtr1 + 2ULL * aPl), *wsBlo1 = reinterpret_cast<__gm__ half*>(sPtr1 + 2ULL * aPl + bPl);
    uint32_t curTk1 = t.K - 128u, numSub1 = (curTk1 > 64u) ? 2u : 1u;
    bool needSC = (t.flags & 16u) != 0u;
    if (c.mr == 64u && c.nr == 128u) {
        LeanK2Fast64Phase0Aic(wsAhi0, wsAlo0, wsBhi0, wsBlo0);
        LeanK2Fast64Phase1HiAic(wsAhi1, wsBhi1, curTk1, numSub1);
        LeanK2Fast64Phase1LoAic(wsAlo1, wsBlo1, cDst, t.N, curTk1, numSub1, needSC);
        return;
    }
    LeanK2GenPhase0Aic(wsAhi0, wsAlo0, wsBhi0, wsBlo0, c.mr, c.nr);
    LeanK2GenPhase1HiAic(wsAhi1, wsBhi1, c.mr, c.nr, curTk1, numSub1);
    LeanK2GenPhase1LoAic(wsAlo1, wsBlo1, cDst, c.mr, c.nr, t.N, curTk1, numSub1, needSC);
}

}  // namespace sgemm_v10

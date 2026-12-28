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

namespace sgemm_v10 {

static __aicore__ __attribute__((always_inline)) inline void TinyEhiSplitAndStore2Part(
    __ubuf__ float* ubX, __ubuf__ half* ubH, __ubuf__ half* ubL, __ubuf__ float* ubY,
    __gm__ half* dstAH, __gm__ half* dstAL, __gm__ half* dstBH, __gm__ half* dstBL,
    uint32_t aCnt, uint32_t bCnt, float saVal, float sbVal, bool needSA, bool needSB, bool oneSync)
{
    bool didScale = false;
    if (aCnt > 0u && needSA) { vmuls(ubX, ubX, saVal, static_cast<uint8_t>(aCnt >> 6), 1, 1, 8, 8); didScale = true; }
    if (bCnt > 0u && needSB) { vmuls(ubX + aCnt, ubX + aCnt, sbVal, static_cast<uint8_t>(bCnt >> 6), 1, 1, 8, 8); didScale = true; }
    if (didScale) { pipe_barrier(PIPE_V); }
    uint8_t reps = static_cast<uint8_t>((aCnt + bCnt) >> 6);
    vconv_f322f16(ubH, ubX, reps, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); pipe_barrier(PIPE_V); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (aCnt > 0u) { copy_ubuf_to_gm(dstAH, ubH, 0, 1, static_cast<uint16_t>(aCnt >> 4), 0, 0); }
    if (bCnt > 0u) { copy_ubuf_to_gm(dstBH, ubH + aCnt, 0, 1, static_cast<uint16_t>(bCnt >> 4), 0, 0); }
    if (!oneSync) { AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u); }
    vconv_f162f32(ubY, ubH, reps, 1, 1, 8, 4); pipe_barrier(PIPE_V);
    vsub(ubY, ubX, ubY, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f16(ubL, ubY, reps, 1, 1, 4, 8);
    SyncVToMte3(EVENT_ID1);
    if (aCnt > 0u) { copy_ubuf_to_gm(dstAL, ubL, 0, 1, static_cast<uint16_t>(aCnt >> 4), 0, 0); }
    if (bCnt > 0u) { copy_ubuf_to_gm(dstBL, ubL + aCnt, 0, 1, static_cast<uint16_t>(bCnt >> 4), 0, 0); }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(oneSync ? 0u : 1u);
}

static __aicore__ __attribute__((always_inline)) inline void TinyEhiAicCompute(
    __gm__ float* cDst, __gm__ uint8_t* myWs, uint32_t mr, uint32_t nr, uint32_t K, uint32_t N,
    bool ta, bool tb, bool needScaleC)
{
    uint64_t aPl = Align512(static_cast<uint64_t>(mr) * K * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(K) * nr * 2ULL);
    __gm__ half* wsAhi = reinterpret_cast<__gm__ half*>(myWs), *wsAlo = reinterpret_cast<__gm__ half*>(myWs + aPl);
    __gm__ half* wsBhi = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl), *wsBlo = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl);
    __cbuf__ half* l1Ahi = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo = reinterpret_cast<__cbuf__ half*>(0x08000u);
    __cbuf__ half* l1Bhi = reinterpret_cast<__cbuf__ half*>(0x10000u), *l1Blo = reinterpret_cast<__cbuf__ half*>(0x18000u);
    __ca__ half* l0aHi = reinterpret_cast<__ca__ half*>(0x0000u), *l0aLo = reinterpret_cast<__ca__ half*>(0x8000u);
    __cb__ half* l0bHi = reinterpret_cast<__cb__ half*>(0x0000u), *l0bLo = reinterpret_cast<__cb__ half*>(0x8000u);
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    uint16_t aR = static_cast<uint16_t>(ta ? K : mr), aC = static_cast<uint16_t>(ta ? mr : K);
    uint16_t bR = static_cast<uint16_t>(tb ? nr : K), bC = static_cast<uint16_t>(tb ? K : nr);
    bool nb = (mr * nr < 4096u) || (K < 64u);
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(l1Ahi, wsAhi, aR, aC, aC, aR);
    LoadGmToL1Nd2Nz(l1Bhi, wsBhi, bR, bC, bC, bR);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL1ToL0A(l0aHi, l1Ahi, mr, K, K, 0u, ta);
    LoadL1ToL0B(l0bHi, l1Bhi, K, nr, K, nr, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID0);
    mad(l0c, l0aHi, l0bHi, static_cast<uint16_t>(mr), static_cast<uint16_t>(K), static_cast<uint16_t>(nr), 0, false, false, true);
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo, wsAlo, aR, aC, aC, aR);
    LoadGmToL1Nd2Nz(l1Blo, wsBlo, bR, bC, bC, bR);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL1ToL0A(l0aLo, l1Alo, mr, K, K, 0u, ta);
    LoadL1ToL0B(l0bLo, l1Blo, K, nr, K, nr, 0u, 0u, tb);
    SyncMte1ToM(EVENT_ID1);
    CubeDekker2CrossMad(l0c, l0aHi, l0aLo, l0bHi, l0bLo, static_cast<uint16_t>(mr), static_cast<uint16_t>(K), static_cast<uint16_t>(nr), nb, nb, false);
    CubeFlushL0cToGm(cDst, l0c, mr, nr, N, mr, EVENT_ID6);
    if (needScaleC) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

static __aicore__ __attribute__((always_inline)) inline void TinyCubeV21LoadSingleTile(
    __ubuf__ float* ubX, __gm__ const float* aGm, __gm__ const float* bGm,
    const PrivFastArgs& t, const PrivTileCoord& c, uint32_t sub,
    uint32_t& aOff, uint32_t& aCnt, uint32_t& bOff, uint32_t& bCnt)
{
    uint32_t totA = c.mr * t.K, totB = t.K * c.nr;
    uint32_t halfE = (((totA + totB) >> 1) + 63u) & ~63u;
    if (totA <= halfE) {
        uint32_t bSp = halfE - totA;
        aOff = 0u; aCnt = (sub == 0u) ? totA : 0u;
        bOff = (sub == 0u) ? 0u : bSp; bCnt = (sub == 0u) ? bSp : (totB - bSp);
    } else {
        aOff = (sub == 0u) ? 0u : halfE; aCnt = (sub == 0u) ? halfE : (totA - halfE);
        bOff = 0u; bCnt = (sub == 0u) ? 0u : totB;
    }
    const __gm__ float* aB = aGm + static_cast<uint64_t>(c.b) * totA;
    const __gm__ float* bB = bGm + static_cast<uint64_t>(c.b) * totB;
    if (aCnt > 0u) { copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>(aB + aOff), 0, 1, static_cast<uint16_t>(aCnt >> 3), 0, 0); }
    if (bCnt > 0u) { copy_gm_to_ubuf(ubX + aCnt, const_cast<__gm__ float*>(bB + bOff), 0, 1, static_cast<uint16_t>(bCnt >> 3), 0, 0); }
}

static __aicore__ __attribute__((always_inline)) inline void TinyCubeV21LoadInputs(
    __ubuf__ float* ubX, __gm__ const float* aGm, __gm__ const float* bGm,
    const PrivFastArgs& t, const PrivTileCoord& c, uint32_t sub,
    uint32_t& aOff, uint32_t& aCnt, uint32_t& bOff, uint32_t& bCnt)
{
    if (t.mStrips * t.nStrips == 1u) {
        TinyCubeV21LoadSingleTile(ubX, aGm, bGm, t, c, sub, aOff, aCnt, bOff, bCnt);
        return;
    }
    uint32_t totA = c.mr * t.K, totB = t.K * c.nr;
    uint32_t bSplit = (c.nr > c.mr) ? (((t.K * (c.nr - c.mr)) / (2u * c.nr)) & ~3u) : 0u;
    uint32_t b0Cnt = bSplit * c.nr;
    aOff = 0u; aCnt = (sub == 0u) ? totA : 0u;
    bOff = (sub == 0u) ? 0u : b0Cnt; bCnt = (sub == 0u) ? b0Cnt : (totB - b0Cnt);
    const __gm__ float* aSrc = aGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.K;
    if (aCnt > 0u) { copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>(aSrc), 0, 1, static_cast<uint16_t>(aCnt >> 3), 0, 0); }
    if (bCnt > 0u) {
        uint32_t br0 = (sub == 0u) ? 0u : bSplit, brc = (sub == 0u) ? bSplit : (t.K - bSplit);
        CopyRectGmToUb(ubX + aCnt, bGm + (static_cast<uint64_t>(c.b) * t.K + br0) * t.N + c.n0, brc, c.nr, t.N);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunTinyCubeEhiV21Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    ResetMaskNormFull();
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * t.K * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(t.K) * c.nr * 2ULL);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    uint32_t aOff = 0u, aCnt = 0u, bOff = 0u, bCnt = 0u;
    TinyCubeV21LoadInputs(ubX, aGm, bGm, t, c, sub, aOff, aCnt, bOff, bCnt);
    SyncMte2ToV(EVENT_ID0);
    TinyEhiSplitAndStore2Part(
        ubX, reinterpret_cast<__ubuf__ half*>(0x08100u), reinterpret_cast<__ubuf__ half*>(0x0C200u),
        reinterpret_cast<__ubuf__ float*>(0x10300u),
        reinterpret_cast<__gm__ half*>(myWs) + aOff, reinterpret_cast<__gm__ half*>(myWs + aPl) + aOff,
        reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl) + bOff, reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl) + bOff,
        aCnt, bCnt, t.sa, t.sb, (t.flags & 4u) != 0u, (t.flags & 8u) != 0u, false);
    if ((t.flags & 16u) != 0u) {
        AscendC::CrossCoreWaitFlag<2>(4u);
        RescaleTileFast(
            reinterpret_cast<__ubuf__ float*>(0x18800u),
            cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0, c.mr, c.nr, t.N, t.sc, sub, EVENT_ID2);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunTinyCubeEhiV21Aic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    PrivTileCoord c = DecodePrivTile(cid, t);
    set_nd_para(1ULL); set_atomic_none(); pipe_barrier(PIPE_FIX);
    TinyEhiAicCompute(
        cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0,
        wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes,
        c.mr, c.nr, t.K, t.N, (t.flags & 1u) != 0u, (t.flags & 2u) != 0u, (t.flags & 16u) != 0u);
}

__aicore__ __attribute__((always_inline)) inline void RunLean1ShotAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    PreloadIcache(4); ResetMaskNormFull();
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * t.K * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(t.K) * c.nr * 2ULL);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(0x10100u);
    __ubuf__ half* ubL = reinterpret_cast<__ubuf__ half*>(0x18200u);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x20300u);
    uint32_t elems = (sub == 0u) ? (c.mr * t.K) : (t.K * c.nr);
    if (sub == 0u) {
        copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>(aGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.K), 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        CopyRectGmToUb(ubX, bGm + static_cast<uint64_t>(c.b) * t.K * t.N + c.n0, t.K, c.nr, t.N);
    }
    SyncMte2ToV(EVENT_ID0);
    if ((sub == 0u) ? ((t.flags & 4u) != 0u) : ((t.flags & 8u) != 0u)) {
        VecMulsF32Chunked(ubX, ubX, (sub == 0u) ? t.sa : t.sb, Align64(elems));
        pipe_barrier(PIPE_V);
    }
    VecConvF322F16Chunked(ubH, ubX, Align64(elems));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); pipe_barrier(PIPE_V); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(myWs + ((sub == 0u) ? 0ULL : (2ULL * aPl))), ubH, 0, 1, static_cast<uint16_t>(elems >> 4), 0, 0);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
    DekkerEmitLoChunkedInUb(ubL, ubX, ubH, ubY, elems, 8192u, false);
    SyncVToMte3(EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(myWs + ((sub == 0u) ? aPl : (2ULL * aPl + bPl))), ubL, 0, 1, static_cast<uint16_t>(elems >> 4), 0, 0);
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1u);
    if ((t.flags & 16u) != 0u) {
        AscendC::CrossCoreWaitFlag<2>(4u);
        RescaleTileFast(reinterpret_cast<__ubuf__ float*>(0x28400u), cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0, c.mr, c.nr, t.N, t.sc, sub, EVENT_ID2);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Lean1ShotAicGt128(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    __gm__ half* wsAlo, __gm__ half* wsBlo, uint32_t mr, uint32_t nr, uint32_t K)
{
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    uint32_t nBlks = nr >> 4, totKBlks = K >> 4, cTk1 = K - 128u, kb1 = cTk1 >> 4;
    LoadL0AFast(l0aHi[0], l1Ahi, mr, 8u, 0u); LoadL0BFast(l0bHi[0], l1Bhi, 8u, nBlks, totKBlks, 0u, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    LoadL0AFast(l0aHi[1], l1Ahi, mr, kb1, 8u); LoadL0BFast(l0bHi[1], l1Bhi, kb1, nBlks, totKBlks, 8u, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, l0aHi[0], l0bHi[0], static_cast<uint16_t>(mr), 128u, static_cast<uint16_t>(nr), 0, false, false, true);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0c, l0aHi[1], l0bHi[1], static_cast<uint16_t>(mr), static_cast<uint16_t>(cTk1), static_cast<uint16_t>(nr), 0, false, false, false);
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo, wsAlo, static_cast<uint16_t>(mr), static_cast<uint16_t>(K), static_cast<uint16_t>(K), static_cast<uint16_t>(mr));
    LoadGmToL1Nd2Nz(l1Blo, wsBlo, static_cast<uint16_t>(K), static_cast<uint16_t>(nr), static_cast<uint16_t>(nr), static_cast<uint16_t>(K));
    SyncMte2ToMte1(EVENT_ID1);
    LoadL0AFast(l0aLo[0], l1Alo, mr, 8u, 0u); LoadL0BFast(l0bLo[0], l1Blo, 8u, nBlks, totKBlks, 0u, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    LoadL0AFast(l0aLo[1], l1Alo, mr, kb1, 8u); LoadL0BFast(l0bLo[1], l1Blo, kb1, nBlks, totKBlks, 8u, 0u);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    CubeDekker2CrossMad(l0c, l0aHi[0], l0aLo[0], l0bHi[0], l0bLo[0], static_cast<uint16_t>(mr), 128u, static_cast<uint16_t>(nr), false, false, false);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    bool nb1 = (mr * nr < 4096u) || (cTk1 < 64u);
    CubeDekker2CrossMad(l0c, l0aHi[1], l0aLo[1], l0bHi[1], l0bLo[1], static_cast<uint16_t>(mr), static_cast<uint16_t>(cTk1), static_cast<uint16_t>(nr), nb1, nb1, false);
}

__aicore__ __attribute__((always_inline)) inline void RunLean1ShotAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    PrivTileCoord c = DecodePrivTile(cid, t);
    uint64_t aPl = Align512(static_cast<uint64_t>(c.mr) * t.K * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(t.K) * c.nr * 2ULL);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __gm__ half* wsAhi = reinterpret_cast<__gm__ half*>(myWs), *wsAlo = reinterpret_cast<__gm__ half*>(myWs + aPl);
    __gm__ half* wsBhi = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl), *wsBlo = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl);
    __cbuf__ half* l1Ahi = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo = reinterpret_cast<__cbuf__ half*>(0x10000u);
    __cbuf__ half* l1Bhi = reinterpret_cast<__cbuf__ half*>(0x20000u), *l1Blo = reinterpret_cast<__cbuf__ half*>(0x30000u);
    PreloadIcache(4); set_nd_para(1ULL); set_atomic_none();
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(l1Ahi, wsAhi, static_cast<uint16_t>(c.mr), static_cast<uint16_t>(t.K), static_cast<uint16_t>(t.K), static_cast<uint16_t>(c.mr));
    LoadGmToL1Nd2Nz(l1Bhi, wsBhi, static_cast<uint16_t>(t.K), static_cast<uint16_t>(c.nr), static_cast<uint16_t>(c.nr), static_cast<uint16_t>(t.K));
    SyncMte2ToMte1(EVENT_ID0);
    if (t.K <= 128u) {
        __ca__ half* l0aH = reinterpret_cast<__ca__ half*>(0x0000u), *l0aL = reinterpret_cast<__ca__ half*>(0x4000u);
        __cb__ half* l0bH = reinterpret_cast<__cb__ half*>(0x0000u), *l0bL = reinterpret_cast<__cb__ half*>(0x4000u);
        __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
        uint32_t kBlks = t.K >> 4, nBlks = c.nr >> 4;
        bool nb = (c.mr * c.nr < 4096u) || (t.K < 64u);
        LoadL0AFast(l0aH, l1Ahi, c.mr, kBlks, 0u); LoadL0BFast(l0bH, l1Bhi, kBlks, nBlks, kBlks, 0u, 0u);
        SyncMte1ToM(EVENT_ID0);
        mad(l0c, l0aH, l0bH, static_cast<uint16_t>(c.mr), static_cast<uint16_t>(t.K), static_cast<uint16_t>(c.nr), 0, false, false, true);
        AscendC::CrossCoreWaitFlag<2>(1u);
        LoadGmToL1Nd2Nz(l1Alo, wsAlo, static_cast<uint16_t>(c.mr), static_cast<uint16_t>(t.K), static_cast<uint16_t>(t.K), static_cast<uint16_t>(c.mr));
        LoadGmToL1Nd2Nz(l1Blo, wsBlo, static_cast<uint16_t>(t.K), static_cast<uint16_t>(c.nr), static_cast<uint16_t>(c.nr), static_cast<uint16_t>(t.K));
        SyncMte2ToMte1(EVENT_ID1);
        LoadL0AFast(l0aL, l1Alo, c.mr, kBlks, 0u); LoadL0BFast(l0bL, l1Blo, kBlks, nBlks, kBlks, 0u, 0u);
        SyncMte1ToM(EVENT_ID1);
        CubeDekker2CrossMad(l0c, l0aH, l0aL, l0bH, l0bL, static_cast<uint16_t>(c.mr), static_cast<uint16_t>(t.K), static_cast<uint16_t>(c.nr), nb, nb, false);
    } else {
        Lean1ShotAicGt128(l1Ahi, l1Alo, l1Bhi, l1Blo, wsAlo, wsBlo, c.mr, c.nr, t.K);
    }
    CubeFlushL0cToGm(cGm + (static_cast<uint64_t>(c.b) * t.M + c.m0) * t.N + c.n0, reinterpret_cast<__cc__ float*>(0x00000u), c.mr, c.nr, t.N, c.mr, EVENT_ID6);
    if ((t.flags & 16u) != 0u) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

__aicore__ __attribute__((always_inline)) inline void RunTiny1Blk64Aiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint32_t sub = static_cast<uint32_t>(get_subblockid());
    ResetMaskNormFull();
    uint32_t totA = t.M * t.K, totB = t.K * t.N, totC = t.M * t.N;
    uint64_t aPl = Align512(static_cast<uint64_t>(totA) * 2ULL), bPl = Align512(static_cast<uint64_t>(totB) * 2ULL);
    __gm__ half* dstH = reinterpret_cast<__gm__ half*>(wsBase + ((sub == 0u) ? 0ULL : (2ULL * aPl)));
    __gm__ half* dstL = reinterpret_cast<__gm__ half*>(wsBase + ((sub == 0u) ? aPl : (2ULL * aPl + bPl)));
    uint32_t elems = (sub == 0u) ? totA : totB;
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>((sub == 0u) ? aGm : bGm), 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    SyncMte2ToV(EVENT_ID0);
    TinyEhiSplitAndStore2Part(
        ubX, reinterpret_cast<__ubuf__ half*>(0x08100u), reinterpret_cast<__ubuf__ half*>(0x0C200u),
        reinterpret_cast<__ubuf__ float*>(0x10300u), dstH, dstL, dstH, dstL,
        elems, 0u, (sub == 0u) ? t.sa : t.sb, 1.0f, (sub == 0u) ? ((t.flags & 4u) != 0u) : ((t.flags & 8u) != 0u),
        false, (t.flags & 131072u) != 0u);
    if ((t.flags & 16u) != 0u) {
        AscendC::CrossCoreWaitFlag<2>(4u);
        uint32_t cHalf = totC >> 1;
        __gm__ float* cTile = cGm + ((sub == 0u) ? 0u : cHalf);
        __ubuf__ float* ubC = reinterpret_cast<__ubuf__ float*>(0x18800u);
        copy_gm_to_ubuf(ubC, cTile, 0, 1, static_cast<uint16_t>(cHalf >> 3), 0, 0);
        SyncMte2ToV(EVENT_ID2);
        float scVal = t.sc;
        vmuls(ubC, ubC, scVal, static_cast<uint8_t>(cHalf >> 6), 1, 1, 8, 8);
        SyncVToMte3(EVENT_ID2);
        copy_ubuf_to_gm(cTile, ubC, 0, 1, static_cast<uint16_t>(cHalf >> 3), 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunTiny1Blk64Aic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    uint64_t aPl = Align512(static_cast<uint64_t>(t.M) * t.K * 2ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(t.K) * t.N * 2ULL);
    __cbuf__ half* l1Ahi = reinterpret_cast<__cbuf__ half*>(0x00000u), *l1Alo = reinterpret_cast<__cbuf__ half*>(0x08000u);
    __cbuf__ half* l1Bhi = reinterpret_cast<__cbuf__ half*>(0x10000u), *l1Blo = reinterpret_cast<__cbuf__ half*>(0x18000u);
    __ca__ half* l0aHi = reinterpret_cast<__ca__ half*>(0x0000u), *l0aLo = reinterpret_cast<__ca__ half*>(0x8000u);
    __cb__ half* l0bHi = reinterpret_cast<__cb__ half*>(0x0000u), *l0bLo = reinterpret_cast<__cb__ half*>(0x8000u);
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000u);
    set_nd_para(1ULL); set_atomic_none();
    AscendC::CrossCoreWaitFlag<2>(0u);
    LoadGmToL1Nd2Nz(l1Ahi, reinterpret_cast<const __gm__ half*>(wsBase), 64, 64, 64, 64);
    LoadGmToL1Nd2Nz(l1Bhi, reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * aPl), 64, 64, 64, 64);
    SyncMte2ToMte1(EVENT_ID0);
    LoadL0AFast(l0aHi, l1Ahi, 64u, 4u, 0u); LoadL0BFast(l0bHi, l1Bhi, 4u, 4u, 4u, 0u, 0u);
    SyncMte1ToM(EVENT_ID0);
    mad(l0c, l0aHi, l0bHi, 64, 64, 64, 0, false, false, true);
    AscendC::CrossCoreWaitFlag<2>(1u);
    LoadGmToL1Nd2Nz(l1Alo, reinterpret_cast<const __gm__ half*>(wsBase + aPl), 64, 64, 64, 64);
    LoadGmToL1Nd2Nz(l1Blo, reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * aPl + bPl), 64, 64, 64, 64);
    SyncMte2ToMte1(EVENT_ID1);
    LoadL0AFast(l0aLo, l1Alo, 64u, 4u, 0u); LoadL0BFast(l0bLo, l1Blo, 4u, 4u, 4u, 0u, 0u);
    SyncMte1ToM(EVENT_ID1);
    CubeDekker2CrossMad(l0c, l0aHi, l0aLo, l0bHi, l0bLo, 64, 64, 64, false, false, false);
    CubeFlushL0cToGm(cGm, l0c, t.M, t.N, t.N, t.M, EVENT_ID6);
    if ((t.flags & 16u) != 0u) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(4u); }
}

__aicore__ __attribute__((always_inline)) inline void RunTinyMix11EhiAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(4);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    ResetMaskNormFull();
    uint32_t totA = t.M * t.K, totB = t.K * t.N, totC = t.M * t.N;
    uint64_t aPl = Align512(static_cast<uint64_t>(totA) * 2ULL), bPl = Align512(static_cast<uint64_t>(totB) * 2ULL);
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes;
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    copy_gm_to_ubuf(ubX, const_cast<__gm__ float*>(aGm + static_cast<uint64_t>(cid) * totA), 0, 1, static_cast<uint16_t>(totA >> 3), 0, 0);
    copy_gm_to_ubuf(ubX + totA, const_cast<__gm__ float*>(bGm + static_cast<uint64_t>(cid) * totB), 0, 1, static_cast<uint16_t>(totB >> 3), 0, 0);
    SyncMte2ToV(EVENT_ID0);
    TinyEhiSplitAndStore2Part(
        ubX, reinterpret_cast<__ubuf__ half*>(0x08100u), reinterpret_cast<__ubuf__ half*>(0x0C200u),
        reinterpret_cast<__ubuf__ float*>(0x10300u),
        reinterpret_cast<__gm__ half*>(myWs), reinterpret_cast<__gm__ half*>(myWs + aPl),
        reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl), reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPl + bPl),
        totA, totB, t.sa, t.sb, (t.flags & 4u) != 0u, (t.flags & 8u) != 0u, false);
    if ((t.flags & 16u) != 0u) {
        AscendC::CrossCoreWaitFlag<2>(4u);
        RescaleTileMix11(
            reinterpret_cast<__ubuf__ float*>(0x18800u), cGm + static_cast<uint64_t>(cid) * totC,
            t.M, t.N, t.N, t.sc, EVENT_ID2);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunTinyMix11EhiAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    PreloadIcache(4);
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    set_nd_para(1ULL); set_atomic_none();
    TinyEhiAicCompute(
        cGm + static_cast<uint64_t>(cid) * t.M * t.N,
        wsBase + static_cast<uint64_t>(cid) * t.wsClusterBytes,
        t.M, t.N, t.K, t.N, (t.flags & 1u) != 0u, (t.flags & 2u) != 0u, (t.flags & 16u) != 0u);
}

}  // namespace sgemm_v10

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

#include "sgemm_fp16_cube_reduce_ops.h"

namespace sgemm_v10 {

struct PrivFastAivGeom {
    uint32_t cid;
    uint32_t sub;
    uint32_t blkNum;
    uint32_t aivId;
    uint32_t totalAivs;
    uint32_t splitK;
    uint32_t b;
    uint32_t m0;
    uint32_t mr;
    uint32_t n0;
    uint32_t nr;
    uint32_t kp0;
    uint32_t kpLen;
    uint32_t curTm;
    uint32_t curTn;
    bool ta;
    bool tb;
    bool needScaleA;
    bool needScaleB;
    bool needScaleC;
    bool shareB;
    bool oneShot16;
    bool padB16Fast;
};

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiEmitLo(
    __ubuf__ float* ubX, __ubuf__ half* ubH, __ubuf__ float* ubY, __ubuf__ half* ubL0,
    __gm__ half* dstAlo, __gm__ half* dstBlo, uint32_t firstElems, uint32_t secondElems,
    bool smallUb, bool writeSecond, bool oneShot16)
{
    uint32_t totElems = firstElems + secondElems;
    __ubuf__ half* dstUbL = smallUb ? ubL0 : ubH;
    if (!smallUb) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    DekkerEmitLoChunkedInUb(dstUbL, ubX, ubH, ubY, totElems, 8192u, !smallUb);
    SyncVToMte3(EVENT_ID1);
    copy_ubuf_to_gm(dstAlo, dstUbL, 0, 1, static_cast<uint16_t>(firstElems >> 4), 0, 0);
    if (writeSecond) {
        copy_ubuf_to_gm(dstBlo, dstUbL + firstElems, 0, 1, static_cast<uint16_t>(secondElems >> 4), 0, 0);
    }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(oneShot16 ? 0u : 1u);
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiSub0(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ half* wsAhi, __gm__ half* wsAlo,
    __gm__ half* wsBhi, __gm__ half* wsBlo, const PrivFastArgs& t, const PrivFastAivGeom& g,
    uint32_t curTk, uint32_t bSplit, uint32_t aElems, uint32_t b0Elems)
{
    uint32_t totElems = aElems + b0Elems;
    bool smallUb = (totElems <= 16384u);
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(smallUb ? 0x10100u : 0x18100u);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(smallUb ? 0x18200u : 0x24200u);
    __ubuf__ half* ubL0 = reinterpret_cast<__ubuf__ half*>(0x20300u);
    if (!g.ta) {
        Load2DPaddedToUb(ubX, aB + static_cast<uint64_t>(g.m0) * t.K + g.kp0, g.mr, g.kpLen, t.K, g.curTm, curTk);
    } else {
        Load2DPaddedToUb(ubX, aB + static_cast<uint64_t>(g.kp0) * t.M + g.m0, g.kpLen, g.mr, t.M, curTk, g.curTm);
    }
    if (g.shareB) {
        uint32_t b0Valid = (g.kpLen < bSplit) ? g.kpLen : bSplit;
        Load2DPaddedToUb(ubX + aElems, bB + static_cast<uint64_t>(g.kp0) * t.N + g.n0, b0Valid, g.nr, t.N, bSplit, g.curTn);
    }
    SyncMte2ToV(EVENT_ID0);
    if (g.shareB && (g.needScaleA != g.needScaleB || (g.needScaleA && t.sa != t.sb))) {
        if (g.needScaleA) { VecMulsF32Chunked(ubX, ubX, t.sa, Align64(aElems)); }
        if (g.needScaleB) { VecMulsF32Chunked(ubX + aElems, ubX + aElems, t.sb, Align64(b0Elems)); }
        if (g.needScaleA || g.needScaleB) { pipe_barrier(PIPE_V); }
    } else if (g.needScaleA) {
        VecMulsF32Chunked(ubX, ubX, t.sa, Align64(totElems));
        pipe_barrier(PIPE_V);
    }
    VecConvF322F16Chunked(ubH, ubX, Align64(totElems));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(wsAhi, ubH, 0, 1, static_cast<uint16_t>(aElems >> 4), 0, 0);
    if (g.shareB) {
        copy_ubuf_to_gm(wsBhi, ubH + aElems, 0, 1, static_cast<uint16_t>(b0Elems >> 4), 0, 0);
    }
    if (!g.oneShot16) {
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
    }
    PrivFastEarlyHiEmitLo(ubX, ubH, ubY, ubL0, wsAlo, wsBlo, aElems, b0Elems, smallUb, g.shareB, g.oneShot16);
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiSub1(
    const __gm__ float* bB, __gm__ half* wsBhi, __gm__ half* wsBlo,
    const PrivFastArgs& t, const PrivFastAivGeom& g,
    uint32_t curTk, uint32_t bSplit, uint32_t b0Elems, uint32_t b1Rows, uint32_t b1Elems)
{
    bool smallUb = (b1Elems <= 16384u);
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(smallUb ? 0x10100u : 0x18100u);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(smallUb ? 0x18200u : 0x24200u);
    __ubuf__ half* ubL0 = reinterpret_cast<__ubuf__ half*>(0x20300u);
    if (!g.tb) {
        uint32_t b1Valid = (g.kpLen > bSplit) ? (g.kpLen - bSplit) : 0u;
        Load2DPaddedToUb(ubX, bB + static_cast<uint64_t>(g.kp0 + bSplit) * t.N + g.n0, b1Valid, g.nr, t.N, b1Rows, g.curTn);
    } else {
        Load2DPaddedToUb(ubX, bB + static_cast<uint64_t>(g.n0) * t.K + g.kp0, g.nr, g.kpLen, t.K, g.curTn, curTk);
    }
    SyncMte2ToV(EVENT_ID0);
    if (g.needScaleB) {
        VecMulsF32Chunked(ubX, ubX, t.sb, Align64(b1Elems));
        pipe_barrier(PIPE_V);
    }
    VecConvF322F16Chunked(ubH, ubX, Align64(b1Elems));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(wsBhi + b0Elems, ubH, 0, 1, static_cast<uint16_t>(b1Elems >> 4), 0, 0);
    if (!g.oneShot16) {
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
    }
    PrivFastEarlyHiEmitLo(ubX, ubH, ubY, ubL0, wsBlo + b0Elems, wsBlo, b1Elems, 0u, smallUb, false, g.oneShot16);
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastEarlyHiAiv(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ float* cGm,
    __gm__ uint8_t* myWs, const __gm__ float* partBase, uint64_t partStrideElems,
    uint64_t cBatchElems, uint64_t totalCElems, const PrivFastArgs& t, const PrivFastAivGeom& g)
{
    uint32_t curTk = Align16(g.kpLen);
    uint64_t aPlaneBytes = Align512(static_cast<uint64_t>(g.curTm) * curTk * 2ULL);
    uint64_t bPlaneBytes = Align512(static_cast<uint64_t>(curTk) * g.curTn * 2ULL);
    __gm__ half* wsAhi = reinterpret_cast<__gm__ half*>(myWs);
    __gm__ half* wsAlo = reinterpret_cast<__gm__ half*>(myWs + aPlaneBytes);
    __gm__ half* wsBhi = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPlaneBytes);
    __gm__ half* wsBlo = reinterpret_cast<__gm__ half*>(myWs + 2ULL * aPlaneBytes + bPlaneBytes);
    uint32_t bSplit = g.shareB ? (curTk >> 2) : 0u;
    uint32_t aElems = g.curTm * curTk;
    uint32_t b0Elems = bSplit * g.curTn;
    if (g.sub == 0u) {
        PrivFastEarlyHiSub0(aB, bB, wsAhi, wsAlo, wsBhi, wsBlo, t, g, curTk, bSplit, aElems, b0Elems);
    } else {
        PrivFastEarlyHiSub1(bB, wsBhi, wsBlo, t, g, curTk, bSplit, b0Elems, curTk - bSplit, (curTk - bSplit) * g.curTn);
    }
    if (g.splitK > 1u || g.needScaleC) {
        SyncMte3ToMte2AndV(EVENT_ID4);
        AscendC::CrossCoreWaitFlag<2>(4u);
        if (g.splitK > 1u) {
            ReduceSplitKFlat1D(cGm, partBase, totalCElems, partStrideElems, g.splitK, t.sc, g.needScaleC, g.aivId, g.totalAivs);
        } else {
            RescaleTileInPlace(cGm + g.b * cBatchElems + static_cast<uint64_t>(g.m0) * t.N + g.n0, g.mr, g.nr, t.N, t.sc, g.sub);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamLoadTile(
    __ubuf__ float* ubXDst, __ubuf__ float* ubRawDst, const __gm__ float* aB, const __gm__ float* bB,
    const PrivFastArgs& t, const PrivFastAivGeom& g, uint32_t kk, uint32_t kr, bool fastGatherB, event_t ev)
{
    uint32_t curTk = Align16(kr);
    if (g.sub == 0u) {
        if (!g.ta) {
            Load2DPaddedToUb(ubXDst, aB + static_cast<uint64_t>(g.m0) * t.K + kk, g.mr, kr, t.K, g.curTm, curTk);
        } else {
            Load2DPaddedToUb(ubXDst, aB + static_cast<uint64_t>(kk) * t.M + g.m0, kr, g.mr, t.M, curTk, g.curTm);
        }
    } else if (fastGatherB) {
        copy_gm_to_ubuf_align_b32(
            ubRawDst, const_cast<__gm__ float*>(bB + static_cast<uint64_t>(kk) * g.nr), 0, 1, kr * g.nr * 4u, 0, 0, 0, 0);
    } else if (!g.tb) {
        Load2DPaddedToUb(ubXDst, bB + static_cast<uint64_t>(kk) * t.N + g.n0, kr, g.nr, t.N, curTk, g.curTn);
    } else {
        Load2DPaddedToUb(ubXDst, bB + static_cast<uint64_t>(g.n0) * t.K + kk, g.nr, kr, t.K, g.curTn, curTk);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <bool STREAM>
static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamStoreLo(
    __ubuf__ half* ubH, __ubuf__ half* ubL, __gm__ half* dstHi, __gm__ half* dstLo,
    uint64_t dstDelta, uint32_t elems, bool fastGatherB, uint32_t kIdx, uint32_t numK, uint32_t s, event_t evCur)
{
    SyncVToMte3(evCur);
    if constexpr (STREAM) {
        if (kIdx >= 2u) {
            AscendC::CrossCoreWaitFlag<2>(2u + s);
        }
        uint32_t srcDelta = fastGatherB ? 0x4200u : 0x8200u;
        copy_ubuf_to_gm(
            dstHi, ubH, 0, 2, static_cast<uint16_t>(elems >> 4),
            static_cast<uint16_t>((srcDelta - elems * 2u) >> 5),
            static_cast<uint16_t>((dstDelta - elems * 2u) >> 5));
    } else {
        copy_ubuf_to_gm(dstLo, ubL, 0, 1, static_cast<uint16_t>(elems >> 4), 0, 0);
    }
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(s);
    if (kIdx + 2u < numK) {
        set_flag(PIPE_MTE3, PIPE_V, evCur);
    }
}

template <bool STREAM>
static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamEmitSlot(
    __ubuf__ float* ubX, __ubuf__ float* ubY, __ubuf__ half* ubH, __ubuf__ half* ubL,
    __gm__ half* dstHi, __gm__ half* dstLo, uint64_t dstDelta, uint32_t elems,
    float sVal, bool needS, bool fastGatherB, uint32_t kIdx, uint32_t numK, uint32_t s)
{
    event_t evCur = s ? EVENT_ID1 : EVENT_ID0;
    event_t evH = s ? EVENT_ID3 : EVENT_ID2;
    uint8_t reps = static_cast<uint8_t>(Align64(elems) >> 6);
    if (needS) {
        vmuls(ubX, ubX, sVal, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322f16(ubH, ubX, reps, 1, 1, 4, 8);
    if constexpr (!STREAM) {
        set_flag(PIPE_V, PIPE_MTE3, evH);
    }
    pipe_barrier(PIPE_V);
    if constexpr (!STREAM) {
        if (kIdx >= 2u) {
            AscendC::CrossCoreWaitFlag<2>(2u + s);
        }
        wait_flag(PIPE_V, PIPE_MTE3, evH);
        copy_ubuf_to_gm(dstHi, ubH, 0, 1, static_cast<uint16_t>(elems >> 4), 0, 0);
    }
    vconv_f162f32(ubY, ubH, reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vsub(ubY, ubX, ubY, reps, 1, 1, 1, 8, 8, 8);
    if (!fastGatherB && kIdx + 2u < numK) {
        set_flag(PIPE_V, PIPE_MTE2, evCur);
    }
    pipe_barrier(PIPE_V);
    vconv_f322f16(ubL, ubY, reps, 1, 1, 4, 8);
    PrivFastStreamStoreLo<STREAM>(ubH, ubL, dstHi, dstLo, dstDelta, elems, fastGatherB, kIdx, numK, s, evCur);
}

static __aicore__ __attribute__((always_inline)) inline void PrivFastGatherBSlot(
    __ubuf__ float* ubXS, uint32_t gatherBaseAddr, uint32_t s, uint32_t kr, uint32_t curTk, uint32_t kIdx, uint32_t numK)
{
    __ubuf__ uint32_t* ubOff = reinterpret_cast<__ubuf__ uint32_t*>(0x1CC00u);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubXS), ubOff, gatherBaseAddr + s * 0x4300u, 8, static_cast<uint8_t>(Align64(kr * 16u) >> 6));
    pipe_barrier(PIPE_V);
    if (kIdx + 2u < numK) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    }
    if (kr < curTk) {
        ZeroGatherTailInUb(ubXS, kr * 16u, curTk * 16u);
    }
}

template <bool STREAM>
static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamDispatchSub(
    __ubuf__ float* ubXS, __ubuf__ float* ubY, __ubuf__ half* ubHS, __ubuf__ half* ubLS,
    __gm__ uint8_t* slot, const PrivFastArgs& t, const PrivFastAivGeom& g,
    uint64_t aPl, uint64_t bPl, uint32_t curTk, bool fastGatherB, uint32_t kIdx, uint32_t numK, uint32_t s)
{
    if (g.sub == 0u) {
        PrivFastStreamEmitSlot<STREAM>(
            ubXS, ubY, ubHS, ubLS,
            reinterpret_cast<__gm__ half*>(slot), reinterpret_cast<__gm__ half*>(slot + aPl),
            aPl, g.curTm * curTk, t.sa, g.needScaleA, fastGatherB, kIdx, numK, s);
        return;
    }
    PrivFastStreamEmitSlot<STREAM>(
        ubXS, ubY, ubHS, ubLS,
        reinterpret_cast<__gm__ half*>(slot + 2ULL * aPl), reinterpret_cast<__gm__ half*>(slot + 2ULL * aPl + bPl),
        bPl, curTk * g.curTn, t.sb, g.needScaleB, fastGatherB, kIdx, numK, s);
}

struct PrivFastStreamUbOffs {
    uint32_t x1, y, h0, h1, l0, l1;
};

static __aicore__ __attribute__((always_inline)) inline PrivFastStreamUbOffs CalcPrivFastStreamUbOffs(bool fastGatherB)
{
    if (fastGatherB) {
        return PrivFastStreamUbOffs{0x04100u, 0x08200u, 0x0C300u, 0x0E400u, 0x10500u, 0x12600u};
    }
    return PrivFastStreamUbOffs{0x08100u, 0x10200u, 0x18300u, 0x1C400u, 0x20500u, 0x24600u};
}

template <bool STREAM>
static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamLoopAiv(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ uint8_t* myWs,
    const PrivFastArgs& t, const PrivFastAivGeom& g, uint32_t tk, uint32_t numK,
    uint64_t aPl, uint64_t bPl, bool fastGatherB, uint32_t gatherBaseAddr)
{
    uint64_t slotBytes = 2ULL * (aPl + bPl);
    PrivFastStreamUbOffs o = CalcPrivFastStreamUbOffs(fastGatherB);
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(o.x1)};
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(o.y);
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(o.h0), reinterpret_cast<__ubuf__ half*>(o.h1)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(o.l0), reinterpret_cast<__ubuf__ half*>(o.l1)};
    __ubuf__ float* ubRaw[2] = {reinterpret_cast<__ubuf__ float*>(0x14800u), reinterpret_cast<__ubuf__ float*>(0x18B00u)};
    PrivFastStreamLoadTile(ubX[0], ubRaw[0], aB, bB, t, g, 0u, (t.K < tk) ? t.K : tk, fastGatherB, EVENT_ID0);
    for (uint32_t kIdx = 0u; kIdx < numK; ++kIdx) {
        uint32_t kk = kIdx * tk, kr = (t.K - kk < tk) ? (t.K - kk) : tk, curTk = Align16(kr);
        uint32_t s = kIdx & 1u, ns = s ^ 1u;
        event_t evCur = s ? EVENT_ID1 : EVENT_ID0, evNxt = ns ? EVENT_ID1 : EVENT_ID0;
        if (kIdx + 1u < numK) {
            if (kIdx >= 1u) { wait_flag(PIPE_V, PIPE_MTE2, fastGatherB ? EVENT_ID4 : evNxt); }
            uint32_t kkN = (kIdx + 1u) * tk;
            PrivFastStreamLoadTile(ubX[ns], ubRaw[ns], aB, bB, t, g, kkN, (t.K - kkN < tk) ? (t.K - kkN) : tk, fastGatherB, evNxt);
        }
        if (kIdx >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evCur); }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        if (fastGatherB) { PrivFastGatherBSlot(ubX[s], gatherBaseAddr, s, kr, curTk, kIdx, numK); }
        PrivFastStreamDispatchSub<STREAM>(ubX[s], ubY, ubH[s], ubL[s], myWs + static_cast<uint64_t>(s) * slotBytes, t, g, aPl, bPl, curTk, fastGatherB, kIdx, numK, s);
    }
}

template <bool STREAM, bool TA, bool TB, bool SCALED>
static __aicore__ __attribute__((always_inline)) inline PrivFastAivGeom InitPrivFastAivGeom(const PrivFastArgs& t)
{
    PrivFastAivGeom g{};
    g.splitK = STREAM ? 1u : t.splitK;
    g.cid = static_cast<uint32_t>(get_block_idx());
    g.sub = static_cast<uint32_t>(get_subblockid());
    g.blkNum = static_cast<uint32_t>(get_block_num());
    g.aivId = (g.cid << 1) | g.sub;
    g.totalAivs = g.blkNum << 1;
    g.ta = STREAM ? TA : ((t.flags & 1u) != 0u);
    g.tb = STREAM ? TB : ((t.flags & 2u) != 0u);
    g.needScaleA = SCALED || ((t.flags & 4u) != 0u);
    g.needScaleB = SCALED || ((t.flags & 8u) != 0u);
    g.needScaleC = SCALED || ((t.flags & 16u) != 0u);
    g.shareB = (t.flags & 2048u) != 0u;
    g.oneShot16 = !STREAM && ((t.flags & 131072u) != 0u);
    g.padB16Fast = STREAM || ((t.flags & 16384u) != 0u);
    return g;
}

template <bool STREAM>
static __aicore__ __attribute__((always_inline)) inline void PrivFastStreamRunAiv(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ float* cGm,
    __gm__ uint8_t* myWs, uint64_t cBatchElems, const PrivFastArgs& t, const PrivFastAivGeom& g)
{
    uint32_t tk = STREAM ? 256u : t.tk;
    bool fastGatherB = (g.sub == 1u) && g.padB16Fast;
    uint32_t gatherBaseAddr = 0u;
    if (fastGatherB) {
        __ubuf__ float* ubZero0 = reinterpret_cast<__ubuf__ float*>(0x14700u);
        gatherBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ubZero0));
        VecDupZeroF32(reinterpret_cast<__ubuf__ float*>(0x18A00u), 64u);
        BuildPad16GatherTable(
            ubZero0, reinterpret_cast<__ubuf__ uint32_t*>(0x1CC00u),
            reinterpret_cast<__ubuf__ int32_t*>(0x20D00u), g.nr, 256u, (tk > 128u) ? 256u : 128u);
    }
    PrivFastStreamLoopAiv<STREAM>(
        aB, bB, myWs, t, g, tk, (t.K + tk - 1u) / tk,
        Align512(static_cast<uint64_t>(g.curTm) * tk * 2ULL),
        Align512(static_cast<uint64_t>(tk) * g.curTn * 2ULL), fastGatherB, gatherBaseAddr);
    if (g.needScaleC) {
        SyncMte3ToMte2AndV(EVENT_ID4);
        AscendC::CrossCoreWaitFlag<2>(4u);
        RescaleTileInPlace(cGm + g.b * cBatchElems + static_cast<uint64_t>(g.m0) * t.N + g.n0, g.mr, g.nr, t.N, t.sc, g.sub);
    }
}

template <bool STREAM = false, bool TA = false, bool TB = false, bool SCALED = false>
__aicore__ __attribute__((always_inline)) inline void RunPrivFastAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const PrivFastArgs& t)
{
    ResetMaskNormFull();
    PrivFastAivGeom g = InitPrivFastAivGeom<STREAM, TA, TB, SCALED>(t);
    uint32_t tpb = t.mStrips * t.nStrips;
    uint64_t cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    uint64_t totalCElems = static_cast<uint64_t>(t.batch) * cBatchElems;
    const __gm__ float* partBase = reinterpret_cast<const __gm__ float*>(wsBase + static_cast<uint64_t>(g.blkNum) * t.wsClusterBytes);
    uint64_t partStrideElems = Align128(totalCElems);
    if (g.cid >= t.batch * tpb * g.splitK) {
        if (g.splitK > 1u) {
            AscendC::CrossCoreWaitFlag<2>(4u);
            ReduceSplitKFlat(cGm, partBase, totalCElems, g.splitK, partStrideElems, t.sc, g.needScaleC, g.aivId, g.totalAivs);
        }
        return;
    }
    uint32_t kPart = g.cid % g.splitK, tile = g.cid / g.splitK;
    g.b = tile / tpb;
    uint32_t rem = tile - g.b * tpb;
    CalcStrip16(t.M, t.mStrips, rem / t.nStrips, g.m0, g.mr);
    CalcStrip16(t.N, t.nStrips, rem % t.nStrips, g.n0, g.nr);
    g.kp0 = 0u;
    g.kpLen = t.K;
    if (g.splitK > 1u) {
        CalcStrip128(t.K, g.splitK, kPart, g.kp0, g.kpLen);
    }
    g.curTm = Align16(g.mr);
    g.curTn = Align16(g.nr);
    const __gm__ float* aB = aGm + g.b * static_cast<uint64_t>(t.M) * t.K;
    const __gm__ float* bB = bGm + g.b * static_cast<uint64_t>(t.K) * t.N;
    __gm__ uint8_t* myWs = wsBase + static_cast<uint64_t>(g.cid) * t.wsClusterBytes;
    if (!STREAM && ((t.flags & 8192u) != 0u)) {
        PrivFastEarlyHiAiv(aB, bB, cGm, myWs, partBase, partStrideElems, cBatchElems, totalCElems, t, g);
        return;
    }
    PrivFastStreamRunAiv<STREAM>(aB, bB, cGm, myWs, cBatchElems, t, g);
}

}  // namespace sgemm_v10

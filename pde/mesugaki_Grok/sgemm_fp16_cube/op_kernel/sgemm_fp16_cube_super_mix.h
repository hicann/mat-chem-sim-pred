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
#include "sgemm_fp16_cube_streamk_epilogue.h"

namespace sgemm_v10 {

struct SuperCubeCtx {
    uint32_t M;
    uint32_t N;
    uint32_t Ksub;
    uint32_t aLd;
    uint32_t bLd;
    uint32_t tkL1;
    uint32_t mTiles;
    uint32_t nTiles;
    uint32_t kL1BlocksAll;
    uint32_t uBeg;
    uint32_t totalU;
    uint32_t firstTile;
    uint32_t totalKSubGlobal;
    uint32_t cid;
    uint64_t aBatchElems;
    uint64_t bBatchElems;
    uint64_t cBatchElems;
    bool ta;
    bool tb;
    bool padAK;
    bool padBK;
    bool signalEpi;
    bool useStreamK;
};

struct SuperCubePipe {
    uint32_t kSubGlobal = 0u;
    uint32_t fullTileIdx = 0u;
    bool b0Used = false;
    bool b1Used = false;
    bool fix0Pending = false;
    bool fix1Pending = false;
};

static __aicore__ __attribute__((always_inline)) inline void SuperCubeLoadL1Step(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    __gm__ const half* aHiBase, __gm__ const half* aLoBase,
    __gm__ const half* bHiBase, __gm__ const half* bLoBase,
    const SuperCubeCtx& c, uint32_t u, event_t ev)
{
    uint32_t tile = u / c.kL1BlocksAll;
    uint32_t kL1 = u - tile * c.kL1BlocksAll;
    uint32_t b = 0u, mt = 0u, nt = 0u;
    DecodeTileOrder(tile, c.mTiles, c.nTiles, true, b, mt, nt);
    uint32_t m0 = mt * 128u, n0 = nt * 256u;
    uint32_t mr = (c.M - m0 < 128u) ? (c.M - m0) : 128u;
    uint32_t nr = (c.N - n0 < 256u) ? (c.N - n0) : 256u;
    uint32_t curTm = Align16(mr), curTnTot = Align16(nr);
    uint32_t kk = kL1 * c.tkL1;
    uint32_t kr = (c.Ksub - kk < c.tkL1) ? (c.Ksub - kk) : c.tkL1;
    uint32_t curTk = Align16(kr);
    uint64_t aOff = b * c.aBatchElems + (c.ta ? (static_cast<uint64_t>(kk) * c.aLd + m0) : (static_cast<uint64_t>(m0) * c.aLd + kk));
    uint64_t bOff = b * c.bBatchElems + (c.tb ? (static_cast<uint64_t>(n0) * c.bLd + kk) : (static_cast<uint64_t>(kk) * c.bLd + n0));
    LoadGmPairToL1Nd2Nz(
        l1Ahi, l1Alo, aHiBase + aOff, aLoBase + aOff,
        static_cast<uint16_t>(c.ta ? (c.padAK ? curTk : kr) : mr), static_cast<uint16_t>(c.ta ? mr : kr),
        static_cast<uint16_t>(c.aLd), static_cast<uint16_t>(c.ta ? curTk : curTm));
    LoadGmPairToL1Nd2Nz(
        l1Bhi, l1Blo, bHiBase + bOff, bLoBase + bOff,
        static_cast<uint16_t>(c.tb ? nr : (c.padBK ? curTk : kr)), static_cast<uint16_t>(c.tb ? kr : nr),
        static_cast<uint16_t>(c.bLd), static_cast<uint16_t>(c.tb ? curTnTot : curTk));
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void SuperCubeFlushHalf(
    __gm__ float* outBase, __gm__ float* partialBase, __cc__ float* l0cHalf,
    const SuperCubeCtx& c, uint32_t b, uint32_t m0, uint32_t n0, uint32_t colShift,
    uint32_t mr, uint32_t nrH, uint32_t curTm, uint32_t curTnH,
    uint32_t tile, bool isFullTile, bool hasMoreU, event_t evFix, bool& fixPending)
{
    if (isFullTile) {
        uint64_t cOff = b * c.cBatchElems + static_cast<uint64_t>(m0) * c.N + n0 + colShift;
        CubeFlushL0cToGm(outBase + cOff, l0cHalf, mr, nrH, c.N, curTm, evFix);
    } else {
        uint32_t pSlot = (tile == c.firstTile) ? 0u : 1u;
        __gm__ float* pDst = partialBase + static_cast<uint64_t>(c.cid * 2u + pSlot) * (128ULL * 256ULL) + colShift;
        CubeFlushL0cToGm(pDst, l0cHalf, mr, curTnH, 256u, curTm, evFix);
    }
    if (hasMoreU) {
        set_flag(PIPE_FIX, PIPE_M, evFix);
        fixPending = true;
    }
}

struct SuperCubeUnitGeom {
    uint32_t tile;
    uint32_t b;
    uint32_t m0;
    uint32_t n0;
    uint32_t mr;
    uint32_t nr0;
    uint32_t nr1;
    uint32_t curTm;
    uint32_t curTn0;
    uint32_t curTn1;
    uint32_t curTnTot;
    uint32_t kr;
    uint32_t l1TotalTk;
    uint32_t numSub;
    bool isFirstOfTile;
    bool isLastOfTile;
    bool isFullTile;
};

static __aicore__ __attribute__((always_inline)) inline void SuperCubeSubHalf0(
    __cbuf__ half* l1AhiS, __cbuf__ half* l1AloS, __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS,
    __ca__ half* l0aH, __ca__ half* l0aL, __gm__ float* outBase, __gm__ float* partialBase,
    const SuperCubeCtx& c, const SuperCubeUnitGeom& g, SuperCubePipe& st,
    uint32_t curTkSub, uint32_t kBlockOff, uint32_t rel, event_t evA, bool initC, bool flushC, bool hasMoreSub)
{
    __cb__ half* l0bH0 = reinterpret_cast<__cb__ half*>(0x0000u);
    __cb__ half* l0bL0 = reinterpret_cast<__cb__ half*>(0x4000u);
    if (st.kSubGlobal >= 2u) { wait_flag(PIPE_M, PIPE_MTE1, evA); }
    LoadL1ToL0A(l0aH, l1AhiS, g.curTm, curTkSub, g.l1TotalTk, kBlockOff, c.ta);
    LoadL1ToL0A(l0aL, l1AloS, g.curTm, curTkSub, g.l1TotalTk, kBlockOff, c.ta);
    set_flag(PIPE_MTE1, PIPE_M, evA);
    if (st.b0Used) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    LoadL1ToL0B(l0bH0, l1BhiS, curTkSub, g.curTn0, g.l1TotalTk, g.curTnTot, kBlockOff, 0u, c.tb);
    LoadL1ToL0B(l0bL0, l1BloS, curTkSub, g.curTn0, g.l1TotalTk, g.curTnTot, kBlockOff, 0u, c.tb);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (initC && st.fix0Pending) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fix0Pending = false; }
    wait_flag(PIPE_MTE1, PIPE_M, evA);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    bool nb0 = (g.curTm * g.curTn0 < 4096u) || (curTkSub < 64u);
    CubeDekker3Mad(reinterpret_cast<__cc__ float*>(0x00000u), l0aH, l0aL, l0bH0, l0bL0, static_cast<uint16_t>(g.curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(g.curTn0), initC, nb0);
    if (hasMoreSub) { set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    st.b0Used = hasMoreSub;
    if (flushC) {
        SuperCubeFlushHalf(outBase, partialBase, reinterpret_cast<__cc__ float*>(0x00000u), c, g.b, g.m0, g.n0, 0u, g.mr, g.nr0, g.curTm, g.curTn0, g.tile, g.isFullTile, (rel + 1u < c.totalU), EVENT_ID6, st.fix0Pending);
    }
}

static __aicore__ __attribute__((always_inline)) inline void SuperCubeSubHalf1(
    __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS, __ca__ half* l0aH, __ca__ half* l0aL,
    __gm__ float* outBase, __gm__ float* partialBase,
    const SuperCubeCtx& c, const SuperCubeUnitGeom& g, SuperCubePipe& st,
    uint32_t curTkSub, uint32_t kBlockOff, uint32_t rel, event_t evA, event_t evL1Cur,
    bool isLastSub, bool initC, bool flushC, bool hasMoreSub)
{
    if (g.nr1 > 0u) {
        if (st.b1Used) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
        LoadL1ToL0B(reinterpret_cast<__cb__ half*>(0x8000u), l1BhiS, curTkSub, g.curTn1, g.l1TotalTk, g.curTnTot, kBlockOff, 8u, c.tb);
        LoadL1ToL0B(reinterpret_cast<__cb__ half*>(0xC000u), l1BloS, curTkSub, g.curTn1, g.l1TotalTk, g.curTnTot, kBlockOff, 8u, c.tb);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
    if (isLastSub && rel + 2u < c.totalU) { set_flag(PIPE_MTE1, PIPE_MTE2, evL1Cur); }
    if (g.nr1 > 0u) {
        if (initC && st.fix1Pending) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); st.fix1Pending = false; }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        bool nb1 = (g.curTm * g.curTn1 < 4096u) || (curTkSub < 64u);
        CubeDekker3Mad(reinterpret_cast<__cc__ float*>(0x10000u), l0aH, l0aL, reinterpret_cast<__cb__ half*>(0x8000u), reinterpret_cast<__cb__ half*>(0xC000u), static_cast<uint16_t>(g.curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(g.curTn1), initC, nb1);
        if (hasMoreSub) { set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
        st.b1Used = hasMoreSub;
        if (flushC) {
            SuperCubeFlushHalf(outBase, partialBase, reinterpret_cast<__cc__ float*>(0x10000u), c, g.b, g.m0, g.n0, 128u, g.mr, g.nr1, g.curTm, g.curTn1, g.tile, g.isFullTile, (rel + 1u < c.totalU), EVENT_ID7, st.fix1Pending);
        }
    }
    if (st.kSubGlobal + 2u < c.totalKSubGlobal) { set_flag(PIPE_M, PIPE_MTE1, evA); }
    if (flushC && g.isFullTile && c.signalEpi) {
        if (st.fullTileIdx >= 2u) { AscendC::CrossCoreWaitFlag<2>(4u + (st.fullTileIdx & 1u)); }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(2u + (st.fullTileIdx & 1u));
        ++st.fullTileIdx;
    }
}

static __aicore__ __attribute__((always_inline)) inline SuperCubeUnitGeom CalcSuperCubeUnitGeom(
    const SuperCubeCtx& c, uint32_t rel, uint32_t u)
{
    uint32_t tile = u / c.kL1BlocksAll, kL1 = u - tile * c.kL1BlocksAll;
    uint32_t b = 0u, mt = 0u, nt = 0u;
    DecodeTileOrder(tile, c.mTiles, c.nTiles, true, b, mt, nt);
    uint32_t m0 = mt * 128u, n0 = nt * 256u;
    uint32_t mr = (c.M - m0 < 128u) ? (c.M - m0) : 128u, nr = (c.N - n0 < 256u) ? (c.N - n0) : 256u;
    uint32_t nr0 = (nr > 128u) ? 128u : nr, nr1 = (nr > 128u) ? (nr - 128u) : 0u;
    uint32_t kr = (c.Ksub - kL1 * c.tkL1 < c.tkL1) ? (c.Ksub - kL1 * c.tkL1) : c.tkL1;
    SuperCubeUnitGeom g{};
    g.tile = tile; g.b = b; g.m0 = m0; g.n0 = n0; g.mr = mr; g.nr0 = nr0; g.nr1 = nr1;
    g.curTm = Align16(mr); g.curTn0 = Align16(nr0); g.curTn1 = (nr1 > 0u) ? Align16(nr1) : 0u; g.curTnTot = Align16(nr);
    g.kr = kr; g.l1TotalTk = Align16(kr); g.numSub = (kr > 64u) ? 2u : 1u;
    g.isFirstOfTile = (rel == 0u || kL1 == 0u);
    g.isLastOfTile = (rel + 1u == c.totalU || kL1 + 1u == c.kL1BlocksAll);
    g.isFullTile = (!c.useStreamK) || ((kL1 + 1u == c.kL1BlocksAll) && (u - kL1 >= c.uBeg));
    return g;
}

static __aicore__ __attribute__((always_inline)) inline void SuperCubeRunUnitSubs(
    __cbuf__ half* l1AhiS, __cbuf__ half* l1AloS, __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS,
    __gm__ float* outBase, __gm__ float* partialBase,
    const SuperCubeCtx& c, const SuperCubeUnitGeom& g, SuperCubePipe& st, uint32_t rel, event_t evCur)
{
    for (uint32_t kSub = 0u; kSub < g.numSub; ++kSub, ++st.kSubGlobal) {
        uint32_t kLoc = kSub * 64u, curTkSub = Align16((g.kr - kLoc < 64u) ? (g.kr - kLoc) : 64u);
        uint32_t aSlot = st.kSubGlobal & 1u;
        event_t evA = aSlot ? EVENT_ID3 : EVENT_ID2;
        bool isLastSub = (kSub + 1u == g.numSub);
        bool initC = g.isFirstOfTile && (kSub == 0u), flushC = g.isLastOfTile && isLastSub;
        bool hasMoreSub = (st.kSubGlobal + 1u < c.totalKSubGlobal);
        __ca__ half* l0aH = reinterpret_cast<__ca__ half*>(aSlot ? 0x8000u : 0x0000u);
        __ca__ half* l0aL = reinterpret_cast<__ca__ half*>(aSlot ? 0xC000u : 0x4000u);
        SuperCubeSubHalf0(l1AhiS, l1AloS, l1BhiS, l1BloS, l0aH, l0aL, outBase, partialBase, c, g, st, curTkSub, kLoc >> 4, rel, evA, initC, flushC, hasMoreSub);
        SuperCubeSubHalf1(l1BhiS, l1BloS, l0aH, l0aL, outBase, partialBase, c, g, st, curTkSub, kLoc >> 4, rel, evA, evCur, isLastSub, initC, flushC, hasMoreSub);
    }
}

static __aicore__ __attribute__((always_inline)) inline bool InitSuperCubeCtx(
    uint32_t chunkB, uint32_t M, uint32_t N, uint32_t Ksub, uint32_t aLd, uint32_t bLd,
    uint32_t aBatchRows, uint32_t bBatchRows, uint32_t tkL1, bool ta, bool tb,
    bool padAK, bool padBK, bool signalEpi, bool useStreamK, uint32_t splitK,
    uint32_t cid, uint32_t blkNum, SuperCubeCtx& c, uint32_t& kPartOut)
{
    c.M = M; c.N = N; c.Ksub = Ksub; c.aLd = aLd; c.bLd = bLd; c.tkL1 = tkL1;
    c.mTiles = (M + 127u) / 128u;
    c.nTiles = (N + 255u) / 256u;
    c.kL1BlocksAll = (Ksub + tkL1 - 1u) / tkL1;
    uint32_t T = chunkB * c.mTiles * c.nTiles;
    uint32_t uBeg = 0u, uEnd = 0u;
    kPartOut = 0u;
    if (splitK > 1u) {
        if (cid >= T * splitK) { return false; }
        kPartOut = cid % splitK;
        uint32_t tile = cid / splitK;
        uBeg = tile * c.kL1BlocksAll + (c.kL1BlocksAll * kPartOut) / splitK;
        uEnd = tile * c.kL1BlocksAll + (c.kL1BlocksAll * (kPartOut + 1u)) / splitK;
    } else if (useStreamK) {
        uint32_t W = T * c.kL1BlocksAll;
        uBeg = (W * cid) / blkNum;
        uEnd = (W * (cid + 1u)) / blkNum;
    } else {
        uBeg = ((T * cid) / blkNum) * c.kL1BlocksAll;
        uEnd = ((T * (cid + 1u)) / blkNum) * c.kL1BlocksAll;
    }
    if (uBeg >= uEnd) { return false; }
    c.uBeg = uBeg;
    c.totalU = uEnd - uBeg;
    c.firstTile = uBeg / c.kL1BlocksAll;
    uint32_t lastTile = (uEnd - 1u) / c.kL1BlocksAll;
    uint32_t subFull = (tkL1 > 64u) ? 2u : 1u;
    uint32_t subLast = ((Ksub - (c.kL1BlocksAll - 1u) * tkL1) > 64u) ? 2u : 1u;
    uint32_t numLastK = (lastTile - c.firstTile) + (((uEnd - 1u) - lastTile * c.kL1BlocksAll == c.kL1BlocksAll - 1u) ? 1u : 0u);
    c.totalKSubGlobal = (c.totalU - numLastK) * subFull + numLastK * subLast;
    c.cid = cid;
    c.aBatchElems = static_cast<uint64_t>(aBatchRows) * aLd;
    c.bBatchElems = static_cast<uint64_t>(bBatchRows) * bLd;
    c.cBatchElems = static_cast<uint64_t>(M) * N;
    c.ta = ta; c.tb = tb; c.padAK = padAK; c.padBK = padBK;
    c.signalEpi = signalEpi; c.useStreamK = useStreamK;
    return true;
}

__aicore__ __attribute__((always_inline)) inline void RunSuperCubeChunk(
    __gm__ const half* aHiBase, __gm__ const half* aLoBase,
    __gm__ const half* bHiBase, __gm__ const half* bLoBase,
    __gm__ float* outBase, __gm__ float* partialBase,
    uint32_t chunkB, uint32_t M, uint32_t N, uint32_t Ksub,
    uint32_t aLd, uint32_t bLd, uint32_t aBatchRows, uint32_t bBatchRows,
    uint32_t tkL1, bool ta, bool tb, bool padAK, bool padBK,
    bool atomicAddOut, bool signalEpi, bool useStreamK, uint32_t splitK,
    uint64_t partialStrideElems, uint32_t cid, uint32_t blkNum)
{
    SuperCubeCtx c{};
    uint32_t kPart = 0u;
    if (!InitSuperCubeCtx(chunkB, M, N, Ksub, aLd, bLd, aBatchRows, bBatchRows, tkL1, ta, tb, padAK, padBK, signalEpi, useStreamK, splitK, cid, blkNum, c, kPart)) {
        return;
    }
    if (splitK > 1u) { outBase = partialBase + static_cast<uint64_t>(kPart) * partialStrideElems; }
    __cbuf__ half* l1Ahi[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x30000u)};
    __cbuf__ half* l1Alo[2] = {reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__cbuf__ half*>(0x38000u)};
    __cbuf__ half* l1Bhi[2] = {reinterpret_cast<__cbuf__ half*>(0x10000u), reinterpret_cast<__cbuf__ half*>(0x40000u)};
    __cbuf__ half* l1Blo[2] = {reinterpret_cast<__cbuf__ half*>(0x20000u), reinterpret_cast<__cbuf__ half*>(0x50000u)};
    set_nd_para(1ULL);
    if (atomicAddOut) { set_atomic_f32(); set_atomic_add(); } else { set_atomic_none(); }
    pipe_barrier(PIPE_FIX);
    SuperCubeLoadL1Step(l1Ahi[0], l1Alo[0], l1Bhi[0], l1Blo[0], aHiBase, aLoBase, bHiBase, bLoBase, c, c.uBeg, EVENT_ID4);
    SuperCubePipe st;
    for (uint32_t rel = 0u; rel < c.totalU; ++rel) {
        uint32_t u = c.uBeg + rel, s = rel & 1u, ns = s ^ 1u;
        event_t evCur = s ? EVENT_ID5 : EVENT_ID4, evNxt = ns ? EVENT_ID5 : EVENT_ID4;
        if (rel + 1u < c.totalU) {
            if (rel >= 1u) { wait_flag(PIPE_MTE1, PIPE_MTE2, evNxt); }
            SuperCubeLoadL1Step(l1Ahi[ns], l1Alo[ns], l1Bhi[ns], l1Blo[ns], aHiBase, aLoBase, bHiBase, bLoBase, c, u + 1u, evNxt);
        }
        SuperCubeUnitGeom g = CalcSuperCubeUnitGeom(c, rel, u);
        wait_flag(PIPE_MTE2, PIPE_MTE1, evCur);
        SuperCubeRunUnitSubs(l1Ahi[s], l1Alo[s], l1Bhi[s], l1Blo[s], outBase, partialBase, c, g, st, rel, evCur);
    }
    if (st.b1Used) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
    if (st.fix1Pending) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); }
    if (atomicAddOut) { pipe_barrier(PIPE_FIX); set_atomic_none(); }
}

static __aicore__ __attribute__((always_inline)) inline void RunMixOverlapEpilogue(
    __gm__ float* cChunk, const MixArgs& t, uint32_t cb, uint32_t tm, uint32_t tn,
    bool colMajor, uint32_t cid, uint32_t sub, uint32_t blkNum)
{
    uint32_t mT = (t.M + tm - 1u) / tm, nT = (t.N + tn - 1u) / tn;
    uint32_t totT = cb * mT * nT;
    uint32_t tStart = (totT * cid) / blkNum, tEnd = (totT * (cid + 1u)) / blkNum;
    if (tStart < tEnd) { SyncMte3ToMte2AndV(EVENT_ID0); }
    uint64_t cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t tile = tStart, localIdx = 0u; tile < tEnd; ++tile, ++localIdx) {
        uint32_t b = 0u, mt = 0u, nt = 0u;
        DecodeTileOrder(tile, mT, nT, colMajor, b, mt, nt);
        uint32_t m0 = mt * tm, n0 = nt * tn;
        uint32_t mr = (t.M - m0 < tm) ? (t.M - m0) : tm, nr = (t.N - n0 < tn) ? (t.N - n0) : tn;
        AscendC::CrossCoreWaitFlag<2>(2u + (localIdx & 1u));
        RescaleTileInPlace(cChunk + b * cBatchElems + static_cast<uint64_t>(m0) * t.N + n0, mr, nr, t.N, t.sc, sub);
        if (localIdx + 2u < (tEnd - tStart)) { AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(4u + (localIdx & 1u)); }
        if (tile + 1u < tEnd) { set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunSuperStreamKFullTileEpi(
    __gm__ float* cChunk, const MixArgs& t, uint32_t cb, uint32_t mT, uint32_t nT,
    uint32_t numKL1, uint32_t cid, uint32_t sub, uint32_t blkNum)
{
    uint32_t W = cb * mT * nT * numKL1;
    uint32_t uBeg = (W * cid) / blkNum, uEnd = (W * (cid + 1u)) / blkNum;
    if (uBeg >= uEnd) { return; }
    uint32_t fTile = uBeg / numKL1, lTile = (uEnd - 1u) / numKL1;
    uint32_t numFull = 0u;
    for (uint32_t tile = fTile; tile <= lTile; ++tile) {
        uint32_t klS = (tile == fTile) ? (uBeg - tile * numKL1) : 0u;
        uint32_t klE = (tile == lTile) ? (uEnd - tile * numKL1) : numKL1;
        if (klS == 0u && klE == numKL1) { ++numFull; }
    }
    uint64_t cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    uint32_t fullIdx = 0u;
    for (uint32_t tile = fTile; tile <= lTile; ++tile) {
        uint32_t klS = (tile == fTile) ? (uBeg - tile * numKL1) : 0u;
        uint32_t klE = (tile == lTile) ? (uEnd - tile * numKL1) : numKL1;
        if (klS != 0u || klE != numKL1) { continue; }
        uint32_t b = 0u, mt = 0u, nt = 0u;
        DecodeTileOrder(tile, mT, nT, true, b, mt, nt);
        uint32_t m0 = mt * 128u, n0 = nt * 256u;
        AscendC::CrossCoreWaitFlag<2>(2u + (fullIdx & 1u));
        RescaleTileInPlace(cChunk + b * cBatchElems + static_cast<uint64_t>(m0) * t.N + n0, (t.M - m0 < 128u) ? (t.M - m0) : 128u, (t.N - n0 < 256u) ? (t.N - n0) : 256u, t.N, t.sc, sub);
        if (fullIdx + 2u < numFull) { AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(4u + (fullIdx & 1u)); }
        ++fullIdx;
        SyncMte3ToMte2AndV(EVENT_ID0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void SuperCleanSplitChunkAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ uint8_t* wsBase,
    const MixArgs& t, uint32_t b0, uint32_t cb, uint64_t aPl, uint64_t bPl,
    uint32_t aivId, uint32_t totalAivs)
{
    uint64_t aElems = static_cast<uint64_t>(cb) * t.M * t.K;
    uint64_t bElems = static_cast<uint64_t>(cb) * t.K * t.N;
    __gm__ half* aHi = reinterpret_cast<__gm__ half*>(wsBase);
    __gm__ half* aLo = reinterpret_cast<__gm__ half*>(wsBase + aPl);
    __gm__ half* bHi = reinterpret_cast<__gm__ half*>(wsBase + 2ULL * aPl);
    __gm__ half* bLo = reinterpret_cast<__gm__ half*>(wsBase + 2ULL * aPl + bPl);
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u;
    if (totalAivs >= 2u) {
        uint32_t aW = static_cast<uint32_t>((static_cast<uint64_t>(totalAivs) * aElems + (aElems + bElems) / 2ULL) / (aElems + bElems));
        if (aW < 1u) { aW = 1u; }
        if (aW >= totalAivs) { aW = totalAivs - 1u; }
        if (aivId < aW) { SplitFlat1D(aGm + b0 * static_cast<uint64_t>(t.M) * t.K, aHi, aLo, aElems, t.sa, needSA, aivId, aW); }
        else { SplitFlat1D(bGm + b0 * static_cast<uint64_t>(t.K) * t.N, bHi, bLo, bElems, t.sb, needSB, aivId - aW, totalAivs - aW); }
        return;
    }
    SplitFlat1D(aGm + b0 * static_cast<uint64_t>(t.M) * t.K, aHi, aLo, aElems, t.sa, needSA, 0u, 1u);
    SyncMte3ToMte2AndV(EVENT_ID0);
    SplitFlat1D(bGm + b0 * static_cast<uint64_t>(t.K) * t.N, bHi, bLo, bElems, t.sb, needSB, 0u, 1u);
}

__aicore__ __attribute__((always_inline)) inline void RunSuperCleanAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const MixArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num()), aivId = (cid << 1) | sub, totalAivs = blkNum << 1;
    ResetMaskNormFull();
    bool needSC = (t.flags & 16u) != 0u, overlapEpi = (t.flags & 512u) != 0u, useStreamK = (t.flags & 1024u) != 0u;
    uint64_t cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t b0 = 0u; b0 < t.batch; b0 += t.batchChunk) {
        uint32_t cb = (t.batch - b0 < t.batchChunk) ? (t.batch - b0) : t.batchChunk;
        uint64_t aPl = Align512(static_cast<uint64_t>(cb) * t.M * t.K * 2ULL + 512ULL);
        uint64_t bPl = Align512(static_cast<uint64_t>(cb) * t.K * t.N * 2ULL + 512ULL);
        SuperCleanSplitChunkAiv(aGm, bGm, wsBase, t, b0, cb, aPl, bPl, aivId, totalAivs);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
        bool hasMore = (b0 + cb < t.batch);
        __gm__ float* cChunk = cGm + b0 * cBatchElems;
        if (overlapEpi) {
            RunMixOverlapEpilogue(cChunk, t, cb, 128u, 256u, true, cid, sub, blkNum);
        } else if (useStreamK) {
            uint32_t mT = (t.M + 127u) / 128u, nT = (t.N + 255u) / 256u, numKL1 = (t.K + t.tk - 1u) / t.tk;
            SyncMte3ToMte2AndV(EVENT_ID0);
            if (needSC) { RunSuperStreamKFullTileEpi(cChunk, t, cb, mT, nT, numKL1, cid, sub, blkNum); }
            AscendC::CrossCoreWaitFlag<2>(7u);
            ReduceStreamKSplitOnly(cChunk, reinterpret_cast<const __gm__ float*>(wsBase + 2ULL * (aPl + bPl)), cb, t.M, t.N, 128u, 256u, mT, nT, numKL1, blkNum, true, t.sc, needSC, aivId, totalAivs);
        } else if (t.splitK > 1u || needSC || hasMore) {
            SyncMte3ToMte2AndV(EVENT_ID0);
            AscendC::CrossCoreWaitFlag<2>(7u);
            if (t.splitK > 1u) { ReduceSplitKFlat1D(cChunk, reinterpret_cast<const __gm__ float*>(wsBase + 2ULL * (aPl + bPl)), cb * cBatchElems, Align512(cb * cBatchElems * 4ULL) >> 2, t.splitK, t.sc, needSC, aivId, totalAivs); }
            else if (needSC) { RescaleFlat1D(cChunk, cb * cBatchElems, t.sc, aivId, totalAivs); }
        }
        if (hasMore) { AscendC::SyncAll<false>(); }
    }
}

__aicore__ __attribute__((always_inline)) inline void RunSuperCleanAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const MixArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), blkNum = static_cast<uint32_t>(get_block_num());
    bool ta = (t.flags & 1u) != 0u, tb = (t.flags & 2u) != 0u, needSC = (t.flags & 16u) != 0u;
    bool overlapEpi = (t.flags & 512u) != 0u, useStreamK = (t.flags & 1024u) != 0u;
    uint64_t aBE = static_cast<uint64_t>(t.M) * t.K, bBE = static_cast<uint64_t>(t.K) * t.N, cBE = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t b0 = 0u; b0 < t.batch; b0 += t.batchChunk) {
        uint32_t cb = (t.batch - b0 < t.batchChunk) ? (t.batch - b0) : t.batchChunk;
        uint64_t aPl = Align512(cb * aBE * 2ULL + 512ULL), bPl = Align512(cb * bBE * 2ULL + 512ULL);
        AscendC::CrossCoreWaitFlag<2>(0u);
        if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(1u); AscendC::CrossCoreWaitFlag<0>(1u); }
        RunSuperCubeChunk(
            reinterpret_cast<const __gm__ half*>(wsBase), reinterpret_cast<const __gm__ half*>(wsBase + aPl),
            reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * aPl), reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * aPl + bPl),
            cGm + b0 * cBE, reinterpret_cast<__gm__ float*>(wsBase + 2ULL * (aPl + bPl)),
            cb, t.M, t.N, t.K, ta ? t.M : t.K, tb ? t.K : t.N, ta ? t.K : t.M, tb ? t.N : t.K,
            t.tk, ta, tb, false, false, false, overlapEpi || (useStreamK && needSC), useStreamK, t.splitK,
            Align512(cb * cBE * 4ULL) >> 2, cid, blkNum);
        bool hasMore = (b0 + cb < t.batch);
        if (!overlapEpi && (useStreamK || t.splitK > 1u || needSC || hasMore)) {
            if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(6u); AscendC::CrossCoreWaitFlag<0>(6u); }
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(7u);
        }
        if (hasMore) { AscendC::SyncAll<false>(); }
    }
}

}  // namespace sgemm_v10

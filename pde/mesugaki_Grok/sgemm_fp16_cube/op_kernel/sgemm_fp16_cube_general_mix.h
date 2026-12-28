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

#include "sgemm_fp16_cube_super_mix.h"

namespace sgemm_v10 {

struct GeneralCubeCtx {
    uint32_t M;
    uint32_t N;
    uint32_t Ksub;
    uint32_t aLd;
    uint32_t bLd;
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t mTiles;
    uint32_t nTiles;
    uint32_t cid;
    uint64_t aBatchElems;
    uint64_t bBatchElems;
    uint64_t cBatchElems;
    uint64_t slotStride;
    bool ta;
    bool tb;
    bool padB16;
    bool padAK;
    bool padBK;
    bool signalEpi;
};

static __aicore__ __attribute__((always_inline)) inline void GeneralCubeLoadL1Step(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    const __gm__ half* aHiB, const __gm__ half* aLoB, const __gm__ half* bHiB, const __gm__ half* bLoB,
    const GeneralCubeCtx& c, uint32_t m0, uint32_t n0, uint32_t mr, uint32_t nr,
    uint32_t curTm, uint32_t curTn, uint32_t kk, event_t ev)
{
    uint32_t kr = (c.Ksub - kk < c.tk) ? (c.Ksub - kk) : c.tk;
    uint32_t curTk = Align16(kr);
    uint64_t aOff = c.ta ? (static_cast<uint64_t>(kk) * c.aLd + m0) : (static_cast<uint64_t>(m0) * c.aLd + kk);
    LoadGmPairToL1Nd2Nz(
        l1Ahi, l1Alo, aHiB + aOff, aLoB + aOff,
        static_cast<uint16_t>(c.ta ? (c.padAK ? curTk : kr) : mr), static_cast<uint16_t>(c.ta ? mr : kr),
        static_cast<uint16_t>(c.aLd), static_cast<uint16_t>(c.ta ? curTk : curTm));
    if (c.padB16) {
        uint64_t bOff = static_cast<uint64_t>(kk) * 16ULL;
        LoadGmPairToL1Direct(l1Bhi, l1Blo, bHiB + bOff, bLoB + bOff, static_cast<uint16_t>(curTk));
    } else {
        uint64_t bOff = c.tb ? (static_cast<uint64_t>(n0) * c.bLd + kk) : (static_cast<uint64_t>(kk) * c.bLd + n0);
        LoadGmPairToL1Nd2Nz(
            l1Bhi, l1Blo, bHiB + bOff, bLoB + bOff,
            static_cast<uint16_t>(c.tb ? nr : (c.padBK ? curTk : kr)), static_cast<uint16_t>(c.tb ? kr : nr),
            static_cast<uint16_t>(c.bLd), static_cast<uint16_t>(c.tb ? curTn : curTk));
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void GeneralCubeRunKLoop(
    const __gm__ half* aHiB, const __gm__ half* aLoB, const __gm__ half* bHiB, const __gm__ half* bLoB,
    __cc__ float* l0cO, const GeneralCubeCtx& c, uint32_t m0, uint32_t n0, uint32_t mr, uint32_t nr,
    uint32_t curTm, uint32_t curTn, uint32_t kbStart, uint32_t numK, uint32_t localWork, event_t evO)
{
    __cbuf__ half* l1Ahi[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x10000u)};
    __cbuf__ half* l1Alo[2] = {reinterpret_cast<__cbuf__ half*>(0x04000u), reinterpret_cast<__cbuf__ half*>(0x14000u)};
    __cbuf__ half* l1Bhi[2] = {reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__cbuf__ half*>(0x18000u)};
    __cbuf__ half* l1Blo[2] = {reinterpret_cast<__cbuf__ half*>(0x0C000u), reinterpret_cast<__cbuf__ half*>(0x1C000u)};
    __ca__ half* l0aHi[2] = {reinterpret_cast<__ca__ half*>(0x0000u), reinterpret_cast<__ca__ half*>(0x8000u)};
    __ca__ half* l0aLo[2] = {reinterpret_cast<__ca__ half*>(0x4000u), reinterpret_cast<__ca__ half*>(0xC000u)};
    __cb__ half* l0bHi[2] = {reinterpret_cast<__cb__ half*>(0x0000u), reinterpret_cast<__cb__ half*>(0x8000u)};
    __cb__ half* l0bLo[2] = {reinterpret_cast<__cb__ half*>(0x4000u), reinterpret_cast<__cb__ half*>(0xC000u)};
    GeneralCubeLoadL1Step(l1Ahi[0], l1Alo[0], l1Bhi[0], l1Blo[0], aHiB, aLoB, bHiB, bLoB, c, m0, n0, mr, nr, curTm, curTn, kbStart * c.tk, EVENT_ID2);
    for (uint32_t kIdx = 0u; kIdx < numK; ++kIdx) {
        uint32_t s = kIdx & 1u, ns = s ^ 1u;
        event_t evS = s ? EVENT_ID3 : EVENT_ID2, evNS = ns ? EVENT_ID3 : EVENT_ID2;
        if (kIdx + 1u < numK) {
            if (kIdx >= 1u) { wait_flag(PIPE_MTE1, PIPE_MTE2, evNS); }
            GeneralCubeLoadL1Step(l1Ahi[ns], l1Alo[ns], l1Bhi[ns], l1Blo[ns], aHiB, aLoB, bHiB, bLoB, c, m0, n0, mr, nr, curTm, curTn, (kbStart + kIdx + 1u) * c.tk, evNS);
        }
        uint32_t kk = (kbStart + kIdx) * c.tk, curTk = Align16((c.Ksub - kk < c.tk) ? (c.Ksub - kk) : c.tk);
        if (kIdx >= 2u) { wait_flag(PIPE_M, PIPE_MTE1, evS); }
        wait_flag(PIPE_MTE2, PIPE_MTE1, evS);
        LoadL1ToL0A(l0aHi[s], l1Ahi[s], curTm, curTk, curTk, 0u, c.ta);
        LoadL1ToL0A(l0aLo[s], l1Alo[s], curTm, curTk, curTk, 0u, c.ta);
        LoadL1ToL0B(l0bHi[s], l1Bhi[s], curTk, curTn, curTk, curTn, 0u, 0u, c.tb);
        LoadL1ToL0B(l0bLo[s], l1Blo[s], curTk, curTn, curTk, curTn, 0u, 0u, c.tb);
        if (kIdx + 2u < numK) { set_flag(PIPE_MTE1, PIPE_MTE2, evS); }
        set_flag(PIPE_MTE1, PIPE_M, evS);
        if (kIdx == 0u && localWork >= 2u) { wait_flag(PIPE_FIX, PIPE_M, evO); }
        wait_flag(PIPE_MTE1, PIPE_M, evS);
        CubeDekker3Mad(l0cO, l0aHi[s], l0aLo[s], l0bHi[s], l0bLo[s], static_cast<uint16_t>(curTm), static_cast<uint16_t>(curTk), static_cast<uint16_t>(curTn), (kIdx == 0u), (curTm * curTn < 4096u) || (curTk < 64u));
        if (kIdx + 2u < numK) { set_flag(PIPE_M, PIPE_MTE1, evS); }
    }
}

static __aicore__ __attribute__((always_inline)) inline void GeneralCubeRunOneTile(
    __gm__ const half* aHiBase, __gm__ const half* aLoBase,
    __gm__ const half* bHiBase, __gm__ const half* bLoBase,
    __gm__ float* outBase, __gm__ float* partialBase, const GeneralCubeCtx& c,
    uint32_t tile, uint32_t firstTile, uint32_t lastTile, uint32_t kbStart, uint32_t numK,
    bool isFullTile, uint32_t localWork)
{
    uint32_t b = 0u, mt = 0u, nt = 0u;
    DecodeTileOrder(tile, c.mTiles, c.nTiles, false, b, mt, nt);
    uint32_t m0 = mt * c.tm, n0 = nt * c.tn;
    uint32_t mr = (c.M - m0 < c.tm) ? (c.M - m0) : c.tm, nr = (c.N - n0 < c.tn) ? (c.N - n0) : c.tn;
    uint32_t curTm = Align16(mr), curTn = Align16(nr), o = localWork & 1u;
    event_t evO = o ? EVENT_ID1 : EVENT_ID0;
    __cc__ float* l0cO = reinterpret_cast<__cc__ float*>(o ? 0x10000u : 0x00000u);
    GeneralCubeRunKLoop(
        aHiBase + b * c.aBatchElems, aLoBase + b * c.aBatchElems,
        bHiBase + b * c.bBatchElems, bLoBase + b * c.bBatchElems,
        l0cO, c, m0, n0, mr, nr, curTm, curTn, kbStart, numK, localWork, evO);
    if (isFullTile) {
        CubeFlushL0cToGm(outBase + b * c.cBatchElems + static_cast<uint64_t>(m0) * c.N + n0, l0cO, mr, nr, c.N, curTm, evO);
        if (c.signalEpi) {
            if (localWork >= 2u) { AscendC::CrossCoreWaitFlag<2>(4u + o); }
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(2u + o);
        }
    } else {
        uint32_t pSlot = (tile == firstTile) ? 0u : 1u;
        CubeFlushL0cToGm(partialBase + static_cast<uint64_t>(c.cid * 2u + pSlot) * c.slotStride, l0cO, mr, curTn, c.tn, curTm, evO);
    }
    if (localWork + 2u <= (lastTile - firstTile)) { set_flag(PIPE_FIX, PIPE_M, evO); }
    if (tile < lastTile) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6); wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6); wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunGeneralCubeChunk(
    __gm__ const half* aHiBase, __gm__ const half* aLoBase,
    __gm__ const half* bHiBase, __gm__ const half* bLoBase,
    __gm__ float* outBase, __gm__ float* partialBase,
    uint32_t chunkB, uint32_t M, uint32_t N, uint32_t Ksub,
    uint32_t aLd, uint32_t bLd, uint32_t aBatchRows, uint32_t bBatchRows,
    uint32_t tm, uint32_t tn, uint32_t tk, uint32_t mTiles, uint32_t nTiles,
    bool ta, bool tb, bool padB16, bool padAK, bool padBK,
    bool atomicAddOut, bool signalEpi, bool useStreamK, uint32_t cid, uint32_t blkNum)
{
    uint32_t T = chunkB * mTiles * nTiles, kBlocksAll = (Ksub + tk - 1u) / tk;
    uint32_t totalUnits = useStreamK ? (T * kBlocksAll) : T;
    uint32_t uStart = (totalUnits * cid) / blkNum, uEnd = (totalUnits * (cid + 1u)) / blkNum;
    if (uStart >= uEnd) { return; }
    GeneralCubeCtx c{
        M, N, Ksub, aLd, bLd, tm, tn, tk, mTiles, nTiles, cid,
        static_cast<uint64_t>(aBatchRows) * aLd, static_cast<uint64_t>(bBatchRows) * bLd,
        static_cast<uint64_t>(M) * N, static_cast<uint64_t>(tm) * tn,
        ta, tb, padB16, padAK, padBK, signalEpi};
    set_nd_para(1ULL);
    if (atomicAddOut) { set_atomic_f32(); set_atomic_add(); } else { set_atomic_none(); }
    pipe_barrier(PIPE_FIX);
    uint32_t firstTile = useStreamK ? (uStart / kBlocksAll) : uStart;
    uint32_t lastTile = useStreamK ? ((uEnd - 1u) / kBlocksAll) : (uEnd - 1u);
    for (uint32_t tile = firstTile, localWork = 0u; tile <= lastTile; ++tile, ++localWork) {
        uint32_t kbStart = (useStreamK && tile == firstTile) ? (uStart - tile * kBlocksAll) : 0u;
        uint32_t kbEnd = (useStreamK && tile == lastTile) ? (uEnd - tile * kBlocksAll) : kBlocksAll;
        bool isFullTile = (!useStreamK) || (kbStart == 0u && kbEnd == kBlocksAll);
        GeneralCubeRunOneTile(aHiBase, aLoBase, bHiBase, bLoBase, outBase, partialBase, c, tile, firstTile, lastTile, kbStart, kbEnd - kbStart, isFullTile, localWork);
    }
    if (atomicAddOut) { pipe_barrier(PIPE_FIX); set_atomic_none(); }
}

static __aicore__ __attribute__((always_inline)) inline void GeneralMixSplitBatchAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ uint8_t* wsBase,
    const MixArgs& t, uint32_t b0, uint32_t cb, uint32_t kPad, uint32_t mPad, uint32_t nPad,
    bool padB16, bool padAK, bool padBK, uint64_t aDstE, uint64_t bDstE,
    uint64_t aPl, uint64_t bPl, uint32_t aivId, uint32_t totalAivs)
{
    __gm__ half* aHi = reinterpret_cast<__gm__ half*>(wsBase), *aLo = reinterpret_cast<__gm__ half*>(wsBase + aPl);
    __gm__ half* bHi = reinterpret_cast<__gm__ half*>(wsBase + 2ULL * aPl), *bLo = reinterpret_cast<__gm__ half*>(wsBase + 2ULL * aPl + bPl);
    const __gm__ float* aSrc = aGm + b0 * static_cast<uint64_t>(t.M) * t.K;
    const __gm__ float* bSrc = bGm + b0 * static_cast<uint64_t>(t.K) * t.N;
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u;
    uint32_t aW = 1u;
    if (totalAivs >= 2u) {
        uint64_t bCost = padB16 ? (bDstE * 4ULL) : bDstE;
        aW = static_cast<uint32_t>((static_cast<uint64_t>(totalAivs) * aDstE + (aDstE + bCost) / 2ULL) / (aDstE + bCost));
        if (aW < 1u) { aW = 1u; }
        if (aW >= totalAivs) { aW = totalAivs - 1u; }
    }
    if (totalAivs == 1u || aivId < aW) {
        if (padAK) { SplitPadBatch2D(aSrc, aHi, aLo, cb, t.K, t.M, kPad, mPad, t.sa, needSA, aivId, aW); }
        else { SplitFlat1D(aSrc, aHi, aLo, static_cast<uint64_t>(cb) * t.M * t.K, t.sa, needSA, aivId, aW); }
        if (totalAivs >= 2u) { return; }
        SyncMte3ToMte2AndV(EVENT_ID0);
    }
    uint32_t bwId = (totalAivs >= 2u) ? (aivId - aW) : 0u;
    uint32_t bWorkers = (totalAivs >= 2u) ? (totalAivs - aW) : 1u;
    if (padB16) { SplitPadBatch2D(bSrc, bHi, bLo, cb, t.K, t.N, kPad, 16u, t.sb, needSB, bwId, bWorkers); }
    else if (padBK) { SplitPadBatch2D(bSrc, bHi, bLo, cb, t.K, t.N, kPad, nPad, t.sb, needSB, bwId, bWorkers); }
    else { SplitFlat1D(bSrc, bHi, bLo, static_cast<uint64_t>(cb) * t.K * t.N, t.sb, needSB, bwId, bWorkers); }
}

static __aicore__ __attribute__((always_inline)) inline void GeneralMixSplitOneKStripeAiv(
    const __gm__ float* aB, const __gm__ float* bB, __gm__ uint8_t* wsBase,
    const MixArgs& t, uint32_t k0, uint32_t ks, bool ta, bool tb, bool needSA, bool needSB,
    uint32_t aivId, uint32_t totalAivs)
{
    uint32_t aRows = ta ? ks : t.M, aCols = ta ? t.M : ks, aRP = ta ? Align16(aRows) : aRows, aCP = Align16(aCols);
    uint32_t bRows = tb ? t.N : ks, bCols = tb ? ks : t.N, bRP = (!tb) ? Align16(bRows) : bRows, bCP = Align16(bCols);
    uint64_t aPl = Align512(static_cast<uint64_t>(aRP) * aCP * 2ULL + 512ULL);
    uint64_t bPl = Align512(static_cast<uint64_t>(bRP) * bCP * 2ULL + 512ULL);
    __gm__ half* aHi = reinterpret_cast<__gm__ half*>(wsBase), *aLo = reinterpret_cast<__gm__ half*>(wsBase + aPl);
    __gm__ half* bHi = reinterpret_cast<__gm__ half*>(wsBase + 2ULL * aPl), *bLo = reinterpret_cast<__gm__ half*>(wsBase + 2ULL * aPl + bPl);
    const __gm__ float* aSrc = ta ? (aB + static_cast<uint64_t>(k0) * t.M) : (aB + k0);
    const __gm__ float* bSrc = tb ? (bB + k0) : (bB + static_cast<uint64_t>(k0) * t.N);
    uint32_t aLd = ta ? t.M : t.K, bLd = tb ? t.K : t.N;
    if (totalAivs >= 2u) {
        uint64_t aC = static_cast<uint64_t>(aRP) * aCP, bC = static_cast<uint64_t>(bRP) * bCP;
        uint32_t aW = static_cast<uint32_t>((static_cast<uint64_t>(totalAivs) * aC + (aC + bC) / 2ULL) / (aC + bC));
        if (aW < 1u) { aW = 1u; }
        if (aW >= totalAivs) { aW = totalAivs - 1u; }
        if (aivId < aW) { SplitStrided2D(aSrc, aHi, aLo, aRows, aCols, aRP, aLd, t.sa, needSA, aivId, aW); }
        else { SplitStrided2D(bSrc, bHi, bLo, bRows, bCols, bRP, bLd, t.sb, needSB, aivId - aW, totalAivs - aW); }
    } else {
        SplitStrided2D(aSrc, aHi, aLo, aRows, aCols, aRP, aLd, t.sa, needSA, 0u, 1u);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        SplitStrided2D(bSrc, bHi, bLo, bRows, bCols, bRP, bLd, t.sb, needSB, 0u, 1u);
    }
}

static __aicore__ __attribute__((always_inline)) inline void GeneralMixRunKStripeAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const MixArgs& t, uint32_t aivId, uint32_t totalAivs)
{
    bool ta = (t.flags & 1u) != 0u, tb = (t.flags & 2u) != 0u;
    bool needSA = (t.flags & 4u) != 0u, needSB = (t.flags & 8u) != 0u, needSC = (t.flags & 16u) != 0u;
    uint64_t aBE = static_cast<uint64_t>(t.M) * t.K, bBE = static_cast<uint64_t>(t.K) * t.N, cBE = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t b = 0u; b < t.batch; ++b) {
        const __gm__ float* aB = aGm + b * aBE, *bB = bGm + b * bBE;
        for (uint32_t k0 = 0u; k0 < t.K; k0 += t.kStripe) {
            uint32_t ks = (t.K - k0 < t.kStripe) ? (t.K - k0) : t.kStripe;
            GeneralMixSplitOneKStripeAiv(aB, bB, wsBase, t, k0, ks, ta, tb, needSA, needSB, aivId, totalAivs);
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
            SyncMte3ToMte2AndV(EVENT_ID0);
            AscendC::CrossCoreWaitFlag<2>(7u);
        }
        if (needSC) {
            RescaleFlat1D(cGm + b * cBE, cBE, t.sc, aivId, totalAivs);
            if (b + 1u < t.batch) { AscendC::SyncAll<false>(); }
        }
    }
}

template <bool IS_SUPER>
__aicore__ __attribute__((always_inline)) inline void RunGeneralMixAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const MixArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), sub = static_cast<uint32_t>(get_subblockid());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num()), aivId = (cid << 1) | sub, totalAivs = blkNum << 1;
    ResetMaskNormFull();
    if ((t.flags & 32u) != 0u) {
        GeneralMixRunKStripeAiv(aGm, bGm, cGm, wsBase, t, aivId, totalAivs);
        return;
    }
    bool needSC = (t.flags & 16u) != 0u, padB16 = (t.flags & 64u) != 0u;
    bool padAK = (t.flags & 128u) != 0u, padBK = (t.flags & 256u) != 0u;
    bool overlapEpi = (t.flags & 512u) != 0u, useStreamK = (t.flags & 1024u) != 0u;
    uint32_t kPad = Align16(t.K), mPad = Align16(t.M), nPad = Align16(t.N);
    uint64_t aBE = static_cast<uint64_t>(t.M) * t.K, bBE = static_cast<uint64_t>(t.K) * t.N, cBE = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t b0 = 0u; b0 < t.batch; b0 += t.batchChunk) {
        uint32_t cb = (t.batch - b0 < t.batchChunk) ? (t.batch - b0) : t.batchChunk;
        uint64_t aDstE = padAK ? (static_cast<uint64_t>(cb) * kPad * mPad) : (cb * aBE);
        uint64_t bDstE = padB16 ? (static_cast<uint64_t>(cb) * kPad * 16ULL) : (padBK ? (static_cast<uint64_t>(cb) * kPad * nPad) : (cb * bBE));
        uint64_t aPl = Align512(aDstE * 2ULL + 512ULL), bPl = Align512(bDstE * 2ULL + 512ULL);
        GeneralMixSplitBatchAiv(aGm, bGm, wsBase, t, b0, cb, kPad, mPad, nPad, padB16, padAK, padBK, aDstE, bDstE, aPl, bPl, aivId, totalAivs);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0u);
        bool hasMore = (b0 + cb < t.batch);
        uint32_t tm = IS_SUPER ? 128u : t.tm, tn = IS_SUPER ? 256u : t.tn;
        if (overlapEpi) {
            RunMixOverlapEpilogue(cGm + b0 * cBE, t, cb, tm, tn, IS_SUPER, cid, sub, blkNum);
        } else if (useStreamK) {
            SyncMte3ToMte2AndV(EVENT_ID0);
            AscendC::CrossCoreWaitFlag<2>(7u);
            ReduceStreamKEpilogue(cGm + b0 * cBE, reinterpret_cast<const __gm__ float*>(wsBase + 2ULL * (aPl + bPl)), cb, t.M, t.N, tm, tn, (t.M + tm - 1u) / tm, (t.N + tn - 1u) / tn, (t.K + t.tk - 1u) / t.tk, blkNum, IS_SUPER, t.sc, needSC, false, aivId, totalAivs);
        } else if (needSC || hasMore) {
            SyncMte3ToMte2AndV(EVENT_ID0);
            AscendC::CrossCoreWaitFlag<2>(7u);
            if (needSC) { RescaleFlat1D(cGm + b0 * cBE, cb * cBE, t.sc, aivId, totalAivs); }
        }
        if (hasMore) { AscendC::SyncAll<false>(); }
    }
}

template <bool IS_SUPER>
static __aicore__ __attribute__((always_inline)) inline void GeneralMixRunKStripeAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const MixArgs& t, uint32_t cid, uint32_t blkNum)
{
    bool ta = (t.flags & 1u) != 0u, tb = (t.flags & 2u) != 0u, needSC = (t.flags & 16u) != 0u;
    uint64_t cBE = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t b = 0u; b < t.batch; ++b) {
        __gm__ float* cB = cGm + b * cBE;
        for (uint32_t k0 = 0u; k0 < t.K; k0 += t.kStripe) {
            uint32_t ks = (t.K - k0 < t.kStripe) ? (t.K - k0) : t.kStripe;
            uint32_t aRP = ta ? Align16(ks) : t.M, aCP = Align16(ta ? t.M : ks);
            uint32_t bRP = (!tb) ? Align16(ks) : t.N, bCP = Align16(tb ? ks : t.N);
            uint64_t aPl = Align512(static_cast<uint64_t>(aRP) * aCP * 2ULL + 512ULL);
            uint64_t bPl = Align512(static_cast<uint64_t>(bRP) * bCP * 2ULL + 512ULL);
            const __gm__ half* aHi = reinterpret_cast<const __gm__ half*>(wsBase), *aLo = reinterpret_cast<const __gm__ half*>(wsBase + aPl);
            const __gm__ half* bHi = reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * aPl), *bLo = reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * aPl + bPl);
            AscendC::CrossCoreWaitFlag<2>(0u);
            if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(1u); AscendC::CrossCoreWaitFlag<0>(1u); }
            if constexpr (IS_SUPER) {
                RunSuperCubeChunk(aHi, aLo, bHi, bLo, cB, nullptr, 1u, t.M, t.N, ks, aCP, bCP, aRP, bRP, 128u, ta, tb, ta, !tb, (k0 > 0u), false, false, 1u, 0ULL, cid, blkNum);
            } else {
                RunGeneralCubeChunk(aHi, aLo, bHi, bLo, cB, nullptr, 1u, t.M, t.N, ks, aCP, bCP, aRP, bRP, t.tm, t.tn, t.tk, t.mTiles, t.nTiles, ta, tb, false, ta, !tb, (k0 > 0u), false, false, cid, blkNum);
            }
            if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(6u); AscendC::CrossCoreWaitFlag<0>(6u); }
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(7u);
        }
        if (needSC && (b + 1u < t.batch)) { AscendC::SyncAll<false>(); }
    }
}

struct GeneralMixBatchLayout {
    uint64_t aPl;
    uint64_t bPl;
    uint32_t aBR;
    uint32_t bBR;
    uint32_t aLd;
    uint32_t bLd;
};

static __aicore__ __attribute__((always_inline)) inline GeneralMixBatchLayout CalcGeneralMixBatchLayout(
    const MixArgs& t, uint32_t cb, bool ta, bool tb, bool padB16, bool padAK, bool padBK)
{
    uint32_t kPad = Align16(t.K), mPad = Align16(t.M), nPad = Align16(t.N);
    GeneralMixBatchLayout lay{};
    lay.aBR = ta ? (padAK ? kPad : t.K) : t.M;
    lay.aLd = ta ? (padAK ? mPad : t.M) : t.K;
    lay.bBR = tb ? t.N : ((padB16 || padBK) ? kPad : t.K);
    lay.bLd = tb ? t.K : (padB16 ? 16u : (padBK ? nPad : t.N));
    lay.aPl = Align512(static_cast<uint64_t>(cb) * lay.aBR * lay.aLd * 2ULL + 512ULL);
    lay.bPl = Align512(static_cast<uint64_t>(cb) * lay.bBR * lay.bLd * 2ULL + 512ULL);
    return lay;
}

template <bool IS_SUPER>
__aicore__ __attribute__((always_inline)) inline void RunGeneralMixAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const MixArgs& t)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx()), blkNum = static_cast<uint32_t>(get_block_num());
    if ((t.flags & 32u) != 0u) {
        GeneralMixRunKStripeAic<IS_SUPER>(cGm, wsBase, t, cid, blkNum);
        return;
    }
    bool ta = (t.flags & 1u) != 0u, tb = (t.flags & 2u) != 0u, needSC = (t.flags & 16u) != 0u;
    bool padB16 = (t.flags & 64u) != 0u, padAK = (t.flags & 128u) != 0u, padBK = (t.flags & 256u) != 0u;
    bool overlapEpi = (t.flags & 512u) != 0u, useStreamK = (t.flags & 1024u) != 0u;
    uint64_t cBE = static_cast<uint64_t>(t.M) * t.N;
    for (uint32_t b0 = 0u; b0 < t.batch; b0 += t.batchChunk) {
        uint32_t cb = (t.batch - b0 < t.batchChunk) ? (t.batch - b0) : t.batchChunk;
        GeneralMixBatchLayout lay = CalcGeneralMixBatchLayout(t, cb, ta, tb, padB16, padAK, padBK);
        const __gm__ half* aHi = reinterpret_cast<const __gm__ half*>(wsBase), *aLo = reinterpret_cast<const __gm__ half*>(wsBase + lay.aPl);
        const __gm__ half* bHi = reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * lay.aPl), *bLo = reinterpret_cast<const __gm__ half*>(wsBase + 2ULL * lay.aPl + lay.bPl);
        __gm__ float* part = reinterpret_cast<__gm__ float*>(wsBase + 2ULL * (lay.aPl + lay.bPl));
        AscendC::CrossCoreWaitFlag<2>(0u);
        if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(1u); AscendC::CrossCoreWaitFlag<0>(1u); }
        if constexpr (IS_SUPER) {
            RunSuperCubeChunk(aHi, aLo, bHi, bLo, cGm + b0 * cBE, part, cb, t.M, t.N, t.K, lay.aLd, lay.bLd, lay.aBR, lay.bBR, t.tk, ta, tb, padAK, padBK, false, overlapEpi, useStreamK, 1u, 0ULL, cid, blkNum);
        } else {
            RunGeneralCubeChunk(aHi, aLo, bHi, bLo, cGm + b0 * cBE, part, cb, t.M, t.N, t.K, lay.aLd, lay.bLd, lay.aBR, lay.bBR, t.tm, t.tn, t.tk, t.mTiles, t.nTiles, ta, tb, padB16, padAK, padBK, false, overlapEpi, useStreamK, cid, blkNum);
        }
        bool hasMore = (b0 + cb < t.batch);
        if (!overlapEpi && (useStreamK || needSC || hasMore)) {
            if (blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_FIX>(6u); AscendC::CrossCoreWaitFlag<0>(6u); }
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(7u);
        }
        if (hasMore) { AscendC::SyncAll<false>(); }
    }
}

}  // namespace sgemm_v10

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
#include "sgemm_fp16_cube_split_ops.h"

namespace sgemm_v10 {

struct CoopAivCtx {
    uint32_t cid;
    uint32_t sub;
    uint32_t blkNum;
    uint32_t aivId;
    uint32_t totalAivs;
    uint32_t numBWaves;
    uint32_t numNWaves;
    uint32_t numWaves;
    uint32_t numSlices;
    uint32_t mPad;
    uint64_t aPlaneBytesMax;
    uint64_t bPlaneBytesMax;
    uint64_t slotBytes;
    uint64_t aBatchElems;
    uint64_t bBatchElems;
    uint64_t cBatchElems;
    uint32_t myBLoc;
    uint32_t myNS;
    uint32_t myM0;
    uint32_t myMR;
    bool myTileValid;
    bool ta;
    bool tb;
    bool needScaleA;
    bool needScaleB;
    bool needScaleC;
    bool sharedFullN;
    bool halfEpi;
};

struct CoopSliceABSpec {
    uint32_t cb;
    uint32_t aRows;
    uint32_t aCols;
    uint32_t aRowsPad;
    uint32_t aColsPad;
    uint32_t aLdGm;
    uint32_t bRows;
    uint32_t bCols;
    uint32_t bRowsPad;
    uint32_t bColsPad;
    uint32_t bLdGm;
    uint64_t aCost;
    uint64_t bCost;
};

static __aicore__ __attribute__((always_inline)) inline void CoopSplitABWorkers(
    const __gm__ float* aSrc, const __gm__ float* bSrc, __gm__ uint8_t* sPtr,
    const CoopCubeArgs& t, const CoopAivCtx& c, const CoopSliceABSpec& sp)
{
    __gm__ half* aHi = reinterpret_cast<__gm__ half*>(sPtr);
    __gm__ half* aLo = reinterpret_cast<__gm__ half*>(sPtr + c.aPlaneBytesMax);
    __gm__ half* bHi = reinterpret_cast<__gm__ half*>(sPtr + 2ULL * c.aPlaneBytesMax);
    __gm__ half* bLo = reinterpret_cast<__gm__ half*>(sPtr + 2ULL * c.aPlaneBytesMax + c.bPlaneBytesMax);
    if (c.totalAivs >= 2u) {
        uint32_t aWorkers = static_cast<uint32_t>(
            (static_cast<uint64_t>(c.totalAivs) * sp.aCost + (sp.aCost + sp.bCost) / 2ULL) / (sp.aCost + sp.bCost));
        if (aWorkers < 1u) { aWorkers = 1u; }
        if (aWorkers >= c.totalAivs) { aWorkers = c.totalAivs - 1u; }
        if (c.aivId < aWorkers) {
            SplitSlice2D(aSrc, aHi, aLo, sp.cb, sp.aRows, sp.aCols, sp.aRowsPad, sp.aColsPad, sp.aLdGm, c.aBatchElems, t.sa, c.needScaleA, c.aivId, aWorkers);
        } else {
            SplitSlice2D(bSrc, bHi, bLo, sp.cb, sp.bRows, sp.bCols, sp.bRowsPad, sp.bColsPad, sp.bLdGm, c.bBatchElems, t.sb, c.needScaleB, c.aivId - aWorkers, c.totalAivs - aWorkers);
        }
        return;
    }
    SplitSlice2D(aSrc, aHi, aLo, sp.cb, sp.aRows, sp.aCols, sp.aRowsPad, sp.aColsPad, sp.aLdGm, c.aBatchElems, t.sa, c.needScaleA, 0u, 1u);
    SyncMte3ToMte2AndV(EVENT_ID7);
    SplitSlice2D(bSrc, bHi, bLo, sp.cb, sp.bRows, sp.bCols, sp.bRowsPad, sp.bColsPad, sp.bLdGm, c.bBatchElems, t.sb, c.needScaleB, 0u, 1u);
}

static __aicore__ __attribute__((always_inline)) inline void CoopRescaleOneWave(
    __gm__ float* cGm, const CoopCubeArgs& t, const CoopAivCtx& c,
    uint32_t pB0, uint32_t pCB, uint32_t nW0, uint32_t nwSize, uint32_t waveIdx, bool useHalfEpi)
{
    uint32_t pN0 = 0u, pNR = 0u;
    if (c.myTileValid && c.myBLoc < pCB) {
        CalcStrip16(nwSize, t.nStrips, c.myNS, pN0, pNR);
    }
    __gm__ float* cTile = cGm + (pB0 + c.myBLoc) * c.cBatchElems + static_cast<uint64_t>(c.myM0) * t.N + nW0 + pN0;
    if (useHalfEpi) {
        AscendC::CrossCoreWaitFlag<2>(10u);
        if (pNR > 0u) {
            RescaleTileInPlace(cTile, c.myMR, (pNR > 128u) ? 128u : pNR, t.N, t.sc, c.sub);
        }
        SyncMte3ToMte2AndV(EVENT_ID7);
        AscendC::CrossCoreWaitFlag<2>(8u + (waveIdx & 1u));
        if (pNR > 128u) {
            RescaleTileInPlace(cTile + 128u, c.myMR, pNR - 128u, t.N, t.sc, c.sub);
        }
        return;
    }
    AscendC::CrossCoreWaitFlag<2>(8u + (waveIdx & 1u));
    if (pNR > 0u) {
        RescaleTileInPlace(cTile, c.myMR, pNR, t.N, t.sc, c.sub);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopRescaleBatchAllNWaves(
    __gm__ float* cGm, const CoopCubeArgs& t, const CoopAivCtx& c, uint32_t wB, bool allowHalfOnLast)
{
    uint32_t pB0 = wB * t.bWave;
    uint32_t pCB = (t.batch - pB0 < t.bWave) ? (t.batch - pB0) : t.bWave;
    for (uint32_t wN = 0u; wN < c.numNWaves; ++wN) {
        SyncMte3ToMte2AndV(EVENT_ID7);
        uint32_t nW0 = wN * t.nWaveSize;
        uint32_t nwSize = (t.N - nW0 < t.nWaveSize) ? (t.N - nW0) : t.nWaveSize;
        bool doHalf = allowHalfOnLast && c.halfEpi && (wN + 1u == c.numNWaves);
        CoopRescaleOneWave(cGm, t, c, pB0, pCB, nW0, nwSize, wB * c.numNWaves + wN, doHalf);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopFillSliceASpec(
    CoopSliceABSpec& sp, const CoopCubeArgs& t, const CoopAivCtx& c, uint32_t ks, uint32_t ksPad, bool weightPad16)
{
    bool padA16 = c.ta && (t.M < 16u);
    bool aFlat = (c.numSlices == 1u) && ((!c.ta) || (!padA16 && ((t.K & 15u) == 0u)));
    if (c.ta) {
        sp.aRows = ks;
        sp.aCols = t.M;
        sp.aRowsPad = ksPad;
        sp.aColsPad = aFlat ? t.M : (padA16 ? 16u : c.mPad);
        sp.aLdGm = t.M;
    } else {
        sp.aRows = t.M;
        sp.aCols = ks;
        sp.aRowsPad = t.M;
        sp.aColsPad = aFlat ? ks : ksPad;
        sp.aLdGm = t.K;
    }
    uint64_t aWork = static_cast<uint64_t>(sp.cb) * sp.aRowsPad * sp.aColsPad;
    sp.aCost = (weightPad16 && padA16) ? (aWork * 2ULL) : aWork;
}

static __aicore__ __attribute__((always_inline)) inline void CoopFillSliceBSpec(
    CoopSliceABSpec& sp, const CoopCubeArgs& t, const CoopAivCtx& c, uint32_t ks, uint32_t ksPad, uint32_t nwSize, bool weightPad16)
{
    uint32_t nwPad = Align16(nwSize);
    bool padB16 = (!c.tb) && (nwSize < 16u);
    bool bFlat = (c.numSlices == 1u) && (nwSize == t.N) && (c.tb || (!padB16 && ((t.K & 15u) == 0u)));
    if (c.tb) {
        sp.bRows = nwSize;
        sp.bCols = ks;
        sp.bRowsPad = nwSize;
        sp.bColsPad = bFlat ? ks : ksPad;
        sp.bLdGm = t.K;
    } else {
        sp.bRows = ks;
        sp.bCols = nwSize;
        sp.bRowsPad = ksPad;
        sp.bColsPad = bFlat ? nwSize : (padB16 ? 16u : nwPad);
        sp.bLdGm = t.N;
    }
    uint64_t bWork = static_cast<uint64_t>(sp.cb) * sp.bRowsPad * sp.bColsPad;
    sp.bCost = (weightPad16 && padB16) ? (bWork * 2ULL) : bWork;
}

static __aicore__ __attribute__((always_inline)) inline CoopSliceABSpec CoopMakeSliceABSpec(
    const CoopCubeArgs& t, const CoopAivCtx& c, uint32_t cb, uint32_t ks, uint32_t nwSize, bool weightPad16)
{
    uint32_t ksPad = Align16(ks);
    CoopSliceABSpec sp{};
    sp.cb = cb;
    CoopFillSliceASpec(sp, t, c, ks, ksPad, weightPad16);
    CoopFillSliceBSpec(sp, t, c, ks, ksPad, nwSize, weightPad16);
    return sp;
}

static __aicore__ __attribute__((always_inline)) inline void CoopRunSharedFullNAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const CoopCubeArgs& t, const CoopAivCtx& c)
{
    for (uint32_t wB = 0u; wB < c.numBWaves; ++wB) {
        uint32_t slot = wB & 1u;
        if (wB >= 2u) { AscendC::CrossCoreWaitFlag<2>(6u + slot); }
        if (wB > 0u) { SyncMte3ToMte2AndV(EVENT_ID7); }
        uint32_t b0 = wB * t.bWave;
        uint32_t cb = (t.batch - b0 < t.bWave) ? (t.batch - b0) : t.bWave;
        CoopSliceABSpec sp = CoopMakeSliceABSpec(t, c, cb, t.K, t.N, false);
        CoopSplitABWorkers(
            aGm + b0 * c.aBatchElems, bGm + b0 * c.bBatchElems,
            wsBase + static_cast<uint64_t>(slot) * c.slotBytes, t, c, sp);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(slot);
        if (c.needScaleC && wB >= 1u) {
            CoopRescaleBatchAllNWaves(cGm, t, c, wB - 1u, false);
        }
    }
    if (c.needScaleC) {
        CoopRescaleBatchAllNWaves(cGm, t, c, c.numBWaves - 1u, true);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopSplitOneSlice(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ uint8_t* wsBase,
    const CoopCubeArgs& t, const CoopAivCtx& c, uint32_t b0, uint32_t cb,
    uint32_t nW0, uint32_t nwSize, uint32_t sl, uint32_t slot)
{
    uint32_t k0 = sl * t.kSlice;
    uint32_t ks = (t.K - k0 < t.kSlice) ? (t.K - k0) : t.kSlice;
    CoopSliceABSpec sp = CoopMakeSliceABSpec(t, c, cb, ks, nwSize, true);
    const __gm__ float* aSrc = aGm + b0 * c.aBatchElems + (c.ta ? (static_cast<uint64_t>(k0) * t.M) : static_cast<uint64_t>(k0));
    const __gm__ float* bSrc = bGm + b0 * c.bBatchElems + (c.tb ? (static_cast<uint64_t>(nW0) * t.K + k0) : (static_cast<uint64_t>(k0) * t.N + nW0));
    CoopSplitABWorkers(aSrc, bSrc, wsBase + static_cast<uint64_t>(slot) * c.slotBytes, t, c, sp);
}

static __aicore__ __attribute__((always_inline)) inline void CoopRunSlicedWavesAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const CoopCubeArgs& t, const CoopAivCtx& c)
{
    uint32_t step = 0u, prevB0 = 0u, prevCB = 0u, prevNW0 = 0u, prevNWSize = 0u;
    for (uint32_t wave = 0u; wave < c.numWaves; ++wave) {
        uint32_t wB = wave / c.numNWaves, wN = wave - wB * c.numNWaves;
        uint32_t b0 = wB * t.bWave;
        uint32_t cb = (t.batch - b0 < t.bWave) ? (t.batch - b0) : t.bWave;
        uint32_t nW0 = wN * t.nWaveSize;
        uint32_t nwSize = (t.N - nW0 < t.nWaveSize) ? (t.N - nW0) : t.nWaveSize;
        for (uint32_t sl = 0u; sl < c.numSlices; ++sl, ++step) {
            uint32_t slot = step & 1u;
            if (step >= 2u) { AscendC::CrossCoreWaitFlag<2>(6u + slot); }
            if (step > 0u) { SyncMte3ToMte2AndV(EVENT_ID7); }
            CoopSplitOneSlice(aGm, bGm, wsBase, t, c, b0, cb, nW0, nwSize, sl, slot);
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(slot);
            if (sl == 0u && wave >= 1u && t.splitK == 1u && c.needScaleC) {
                SyncMte3ToMte2AndV(EVENT_ID7);
                CoopRescaleOneWave(cGm, t, c, prevB0, prevCB, prevNW0, prevNWSize, wave - 1u, false);
            }
        }
        prevB0 = b0;
        prevCB = cb;
        prevNW0 = nW0;
        prevNWSize = nwSize;
    }
    if (t.splitK > 1u || c.needScaleC) {
        SyncMte3ToMte2AndV(EVENT_ID7);
        if (t.splitK > 1u) {
            AscendC::CrossCoreWaitFlag<2>(8u);
            uint64_t abTot = (c.numWaves == 1u && c.numSlices == 1u) ? c.slotBytes : (2ULL * c.slotBytes);
            uint64_t totCE = static_cast<uint64_t>(t.batch) * c.cBatchElems;
            ReduceSplitKFlat1D(cGm, reinterpret_cast<const __gm__ float*>(wsBase + abTot), totCE, Align128(totCE), t.splitK, t.sc, c.needScaleC, c.aivId, c.totalAivs);
        } else {
            CoopRescaleOneWave(cGm, t, c, prevB0, prevCB, prevNW0, prevNWSize, c.numWaves - 1u, c.halfEpi);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline CoopAivCtx InitCoopAivCtx(const CoopCubeArgs& t)
{
    CoopAivCtx c{};
    c.cid = static_cast<uint32_t>(get_block_idx());
    c.sub = static_cast<uint32_t>(get_subblockid());
    c.blkNum = static_cast<uint32_t>(get_block_num());
    c.aivId = (c.cid << 1) | c.sub;
    c.totalAivs = c.blkNum << 1;
    c.ta = (t.flags & 1u) != 0u;
    c.tb = (t.flags & 2u) != 0u;
    c.needScaleA = (t.flags & 4u) != 0u;
    c.needScaleB = (t.flags & 8u) != 0u;
    c.needScaleC = (t.flags & 16u) != 0u;
    c.sharedFullN = (t.flags & 32768u) != 0u;
    c.halfEpi = (t.flags & 65536u) != 0u;
    c.numBWaves = (t.batch + t.bWave - 1u) / t.bWave;
    c.numNWaves = (t.N + t.nWaveSize - 1u) / t.nWaveSize;
    c.numWaves = c.numBWaves * c.numNWaves;
    c.numSlices = (t.K + t.kSlice - 1u) / t.kSlice;
    c.mPad = Align16(t.M);
    uint32_t nwPadMax = Align16(c.sharedFullN ? t.N : t.nWaveSize);
    uint32_t ksPadMax = Align16((t.K < t.kSlice) ? t.K : t.kSlice);
    c.aPlaneBytesMax = Align512(static_cast<uint64_t>(t.bWave) * c.mPad * ksPadMax * 2ULL + 512ULL);
    c.bPlaneBytesMax = Align512(static_cast<uint64_t>(t.bWave) * ksPadMax * nwPadMax * 2ULL + 512ULL);
    c.slotBytes = 2ULL * (c.aPlaneBytesMax + c.bPlaneBytesMax);
    c.aBatchElems = static_cast<uint64_t>(t.M) * t.K;
    c.bBatchElems = static_cast<uint64_t>(t.K) * t.N;
    c.cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    uint32_t tilesPerB = t.mStrips * t.nStrips;
    if (t.splitK == 1u && c.cid < t.bWave * tilesPerB) {
        c.myBLoc = c.cid / tilesPerB;
        uint32_t rem = c.cid - c.myBLoc * tilesPerB;
        c.myNS = rem % t.nStrips;
        CalcStrip16(t.M, t.mStrips, rem / t.nStrips, c.myM0, c.myMR);
        c.myTileValid = (c.myMR > 0u);
    }
    return c;
}

__aicore__ __attribute__((always_inline)) inline void RunCoopKSliceAiv(
    __gm__ const float* aGm, __gm__ const float* bGm, __gm__ float* cGm,
    __gm__ uint8_t* wsBase, const CoopCubeArgs& t)
{
    ResetMaskNormFull();
    CoopAivCtx c = InitCoopAivCtx(t);
    if (c.sharedFullN) {
        CoopRunSharedFullNAiv(aGm, bGm, cGm, wsBase, t, c);
    } else {
        CoopRunSlicedWavesAiv(aGm, bGm, cGm, wsBase, t, c);
    }
}

}  // namespace sgemm_v10

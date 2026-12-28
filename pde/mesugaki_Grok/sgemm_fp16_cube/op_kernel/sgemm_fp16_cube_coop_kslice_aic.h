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

namespace sgemm_v10 {

struct CoopAicPipeState {
    bool l1Busy0 = false, l1Busy1 = false, aBusy0 = false, aBusy1 = false;
    bool b0Busy = false, b1Busy = false, fix0Busy = false, fix1Busy = false;
    uint32_t l1Global = 0u, kSubGlobal = 0u, step = 0u;
};

struct CoopAicCtx {
    uint32_t cid, blkNum, numBWaves, numNWaves, numWaves, numSlices, totalSteps, mPad;
    uint64_t aPlaneBytesMax, bPlaneBytesMax, slotBytes, cBatchElems, partStrideElems;
    uint32_t kPart, bLoc, nsIdx, m0, mr, curTm;
    bool baseActive, ta, tb, needScaleC, sharedFullN, halfEpi;
};

struct CoopAicWaveGeom {
    uint32_t wave, wB, wN, bSpanN, bSpanPad, bNOff, nr, nr0, nr1, curTn0, curTn1, curTnTot;
    bool padA16, padB16, waveActive, l0cInited, flushedWave, flushedHalf0;
};

static __aicore__ __attribute__((always_inline)) inline void CoopAicLoadL1Slot(
    __cbuf__ half* l1Ahi, __cbuf__ half* l1Alo, __cbuf__ half* l1Bhi, __cbuf__ half* l1Blo,
    const __gm__ half* aHiB, const __gm__ half* aLoB, const __gm__ half* bHiB, const __gm__ half* bLoB,
    const CoopAicCtx& c, const CoopAicWaveGeom& g,
    uint32_t aLd, uint32_t bLd, uint32_t kk, uint32_t kr, bool isLastLoad, bool needRelease, uint32_t slot, event_t evL1)
{
    uint32_t curTk = Align16(kr);
    if (g.padA16) {
        uint64_t off = static_cast<uint64_t>(kk) * 16ULL;
        LoadGmPairToL1Direct(l1Ahi, l1Alo, aHiB + off, aLoB + off, static_cast<uint16_t>(curTk));
    } else if (!c.ta) {
        uint64_t off = static_cast<uint64_t>(c.m0) * aLd + kk;
        LoadGmPairToL1Nd2Nz(l1Ahi, l1Alo, aHiB + off, aLoB + off, static_cast<uint16_t>(c.mr), static_cast<uint16_t>(kr), static_cast<uint16_t>(aLd), static_cast<uint16_t>(c.curTm));
    } else {
        uint64_t off = static_cast<uint64_t>(kk) * aLd + c.m0;
        LoadGmPairToL1Nd2Nz(l1Ahi, l1Alo, aHiB + off, aLoB + off, static_cast<uint16_t>(curTk), static_cast<uint16_t>(c.mr), static_cast<uint16_t>(aLd), static_cast<uint16_t>(curTk));
    }
    if (g.padB16) {
        uint64_t off = static_cast<uint64_t>(kk) * 16ULL;
        LoadGmPairToL1Direct(l1Bhi, l1Blo, bHiB + off, bLoB + off, static_cast<uint16_t>(curTk));
    } else if (!c.tb) {
        uint64_t off = static_cast<uint64_t>(kk) * bLd + g.bNOff;
        LoadGmPairToL1Nd2Nz(l1Bhi, l1Blo, bHiB + off, bLoB + off, static_cast<uint16_t>(curTk), static_cast<uint16_t>(g.nr), static_cast<uint16_t>(bLd), static_cast<uint16_t>(curTk));
    } else {
        uint64_t off = static_cast<uint64_t>(g.bNOff) * bLd + kk;
        LoadGmPairToL1Nd2Nz(l1Bhi, l1Blo, bHiB + off, bLoB + off, static_cast<uint16_t>(g.nr), static_cast<uint16_t>(kr), static_cast<uint16_t>(bLd), static_cast<uint16_t>(g.curTnTot));
    }
    if (isLastLoad && needRelease) {
        if (c.blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(4u + slot); }
        else { AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(6u + slot); }
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, evL1);
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicSubSingleHalf(
    __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS, __gm__ float* cDst0,
    const CoopCubeArgs& t, const CoopAicCtx& c, CoopAicWaveGeom& g, CoopAicPipeState& st,
    uint32_t aSlot, event_t evA, uint32_t l1s, event_t evL1Cur,
    uint32_t curTkSub, uint32_t l1TotalTk, uint32_t kOffBlk, bool lastSub, bool initC, bool flushNow)
{
    __ca__ half* l0aHi = reinterpret_cast<__ca__ half*>(aSlot ? 0x8000u : 0x0000u);
    __ca__ half* l0aLo = reinterpret_cast<__ca__ half*>(aSlot ? 0xC000u : 0x4000u);
    __cb__ half* l0bHi = reinterpret_cast<__cb__ half*>(aSlot ? 0x8000u : 0x0000u);
    __cb__ half* l0bLo = reinterpret_cast<__cb__ half*>(aSlot ? 0xC000u : 0x4000u);
    __cc__ float* l0c0 = reinterpret_cast<__cc__ float*>(0x00000u);
    if (aSlot == 0u && st.b0Busy) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); st.b0Busy = false; }
    if (aSlot == 1u && st.b1Busy) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); st.b1Busy = false; }
    LoadL1ToL0B(l0bHi, l1BhiS, curTkSub, g.curTn0, l1TotalTk, g.curTnTot, kOffBlk, 0u, c.tb);
    LoadL1ToL0B(l0bLo, l1BloS, curTkSub, g.curTn0, l1TotalTk, g.curTnTot, kOffBlk, 0u, c.tb);
    if (lastSub) {
        set_flag(PIPE_MTE1, PIPE_MTE2, evL1Cur);
        if (l1s == 0u) { st.l1Busy0 = true; } else { st.l1Busy1 = true; }
    }
    set_flag(PIPE_MTE1, PIPE_M, evA);
    if (initC && st.fix0Busy) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fix0Busy = false; }
    wait_flag(PIPE_MTE1, PIPE_M, evA);
    CubeDekker3Mad(
        l0c0, l0aHi, l0aLo, l0bHi, l0bLo,
        static_cast<uint16_t>(c.curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(g.curTn0),
        initC, (c.curTm * g.curTn0 < 4096u) || (curTkSub < 64u));
    set_flag(PIPE_M, PIPE_MTE1, evA);
    if (aSlot == 0u) { st.aBusy0 = true; } else { st.aBusy1 = true; }
    if (flushNow) {
        CubeFlushL0cToGm(cDst0, l0c0, c.mr, g.nr0, t.N, c.curTm, EVENT_ID6);
        if (g.wave + 1u < c.numWaves) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fix0Busy = true; }
        g.flushedWave = true;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicSubDualHalf0(
    __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS, __gm__ float* cDst0,
    const CoopCubeArgs& t, const CoopAicCtx& c, CoopAicWaveGeom& g, CoopAicPipeState& st,
    uint32_t aSlot, event_t evA, uint32_t l1s, event_t evL1Cur,
    uint32_t curTkSub, uint32_t l1TotalTk, uint32_t kOffBlk, bool lastSub, bool initC, bool flushNow)
{
    __ca__ half* l0aHi = reinterpret_cast<__ca__ half*>(aSlot ? 0x8000u : 0x0000u);
    __ca__ half* l0aLo = reinterpret_cast<__ca__ half*>(aSlot ? 0xC000u : 0x4000u);
    __cb__ half* l0bHi0 = reinterpret_cast<__cb__ half*>(0x0000u);
    __cb__ half* l0bLo0 = reinterpret_cast<__cb__ half*>(0x4000u);
    __cb__ half* l0bHi1 = reinterpret_cast<__cb__ half*>(0x8000u);
    __cb__ half* l0bLo1 = reinterpret_cast<__cb__ half*>(0xC000u);
    __cc__ float* l0c0 = reinterpret_cast<__cc__ float*>(0x00000u);
    set_flag(PIPE_MTE1, PIPE_M, evA);
    if (st.b0Busy) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); st.b0Busy = false; }
    LoadL1ToL0B(l0bHi0, l1BhiS, curTkSub, g.curTn0, l1TotalTk, g.curTnTot, kOffBlk, 0u, c.tb);
    LoadL1ToL0B(l0bLo0, l1BloS, curTkSub, g.curTn0, l1TotalTk, g.curTnTot, kOffBlk, 0u, c.tb);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (st.b1Busy) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); st.b1Busy = false; }
    LoadL1ToL0B(l0bHi1, l1BhiS, curTkSub, g.curTn1, l1TotalTk, g.curTnTot, kOffBlk, 8u, c.tb);
    LoadL1ToL0B(l0bLo1, l1BloS, curTkSub, g.curTn1, l1TotalTk, g.curTnTot, kOffBlk, 8u, c.tb);
    if (lastSub) {
        set_flag(PIPE_MTE1, PIPE_MTE2, evL1Cur);
        if (l1s == 0u) { st.l1Busy0 = true; } else { st.l1Busy1 = true; }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    if (initC && st.fix0Busy) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fix0Busy = false; }
    wait_flag(PIPE_MTE1, PIPE_M, evA);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    CubeDekker3Mad(
        l0c0, l0aHi, l0aLo, l0bHi0, l0bLo0,
        static_cast<uint16_t>(c.curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(g.curTn0),
        initC, (c.curTm * g.curTn0 < 4096u) || (curTkSub < 64u));
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    st.b0Busy = true;
    if (flushNow) {
        CubeFlushL0cToGm(cDst0, l0c0, c.mr, g.nr0, t.N, c.curTm, EVENT_ID6);
        if (c.halfEpi && (g.wave + 1u == c.numWaves)) { AscendC::CrossCoreSetFlag<2, PIPE_FIX>(10u); g.flushedHalf0 = true; }
        if (g.wave + 1u < c.numWaves) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fix0Busy = true; }
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicSubDualHalf1(
    __gm__ float* cDst0, const CoopCubeArgs& t, const CoopAicCtx& c, CoopAicWaveGeom& g, CoopAicPipeState& st,
    uint32_t aSlot, event_t evA, uint32_t curTkSub, bool initC, bool flushNow)
{
    __ca__ half* l0aHi = reinterpret_cast<__ca__ half*>(aSlot ? 0x8000u : 0x0000u);
    __ca__ half* l0aLo = reinterpret_cast<__ca__ half*>(aSlot ? 0xC000u : 0x4000u);
    __cb__ half* l0bHi1 = reinterpret_cast<__cb__ half*>(0x8000u);
    __cb__ half* l0bLo1 = reinterpret_cast<__cb__ half*>(0xC000u);
    __cc__ float* l0c1 = reinterpret_cast<__cc__ float*>(0x10000u);
    if (initC && st.fix1Busy) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        st.fix1Busy = false;
    }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    CubeDekker3Mad(
        l0c1, l0aHi, l0aLo, l0bHi1, l0bLo1,
        static_cast<uint16_t>(c.curTm), static_cast<uint16_t>(curTkSub), static_cast<uint16_t>(g.curTn1),
        initC, (c.curTm * g.curTn1 < 4096u) || (curTkSub < 64u));
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    st.b1Busy = true;
    set_flag(PIPE_M, PIPE_MTE1, evA);
    if (aSlot == 0u) { st.aBusy0 = true; } else { st.aBusy1 = true; }
    if (flushNow) {
        CubeFlushL0cToGm(cDst0 + 128u, l0c1, c.mr, g.nr1, t.N, c.curTm, EVENT_ID7);
        if (g.wave + 1u < c.numWaves) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID7); st.fix1Busy = true; }
        g.flushedWave = true;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicWaitL1Free(
    uint32_t l1s, CoopAicPipeState& st)
{
    if (l1s == 0u && st.l1Busy0) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        st.l1Busy0 = false;
    }
    if (l1s == 1u && st.l1Busy1) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        st.l1Busy1 = false;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicRunKSubLoop(
    __cbuf__ half* l1AhiS, __cbuf__ half* l1AloS, __cbuf__ half* l1BhiS, __cbuf__ half* l1BloS,
    __gm__ float* cDst0, const CoopCubeArgs& t, const CoopAicCtx& c, CoopAicWaveGeom& g,
    CoopAicPipeState& st, uint32_t l1s, event_t evL1Cur, uint32_t kr, bool isLastKL1, bool isLastSlice)
{
    uint32_t l1TotalTk = Align16(kr);
    uint32_t numSub = (kr > 64u) ? 2u : 1u;
    wait_flag(PIPE_MTE2, PIPE_MTE1, evL1Cur);
    for (uint32_t kSub = 0u; kSub < numSub; ++kSub, ++st.kSubGlobal) {
        uint32_t kLoc = kSub * 64u;
        uint32_t curTkSub = Align16((kr - kLoc < 64u) ? (kr - kLoc) : 64u);
        uint32_t aSlot = st.kSubGlobal & 1u;
        event_t evA = aSlot ? EVENT_ID3 : EVENT_ID2;
        bool initC = !g.l0cInited;
        g.l0cInited = true;
        bool lastSub = (kSub + 1u == numSub);
        bool flushNow = isLastSlice && isLastKL1 && lastSub;
        if (aSlot == 0u && st.aBusy0) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); st.aBusy0 = false; }
        if (aSlot == 1u && st.aBusy1) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); st.aBusy1 = false; }
        LoadL1ToL0A(reinterpret_cast<__ca__ half*>(aSlot ? 0x8000u : 0x0000u), l1AhiS, c.curTm, curTkSub, l1TotalTk, kLoc >> 4, c.ta);
        LoadL1ToL0A(reinterpret_cast<__ca__ half*>(aSlot ? 0xC000u : 0x4000u), l1AloS, c.curTm, curTkSub, l1TotalTk, kLoc >> 4, c.ta);
        if (g.nr1 == 0u) {
            CoopAicSubSingleHalf(l1BhiS, l1BloS, cDst0, t, c, g, st, aSlot, evA, l1s, evL1Cur, curTkSub, l1TotalTk, kLoc >> 4, lastSub, initC, flushNow);
        } else {
            CoopAicSubDualHalf0(l1BhiS, l1BloS, cDst0, t, c, g, st, aSlot, evA, l1s, evL1Cur, curTkSub, l1TotalTk, kLoc >> 4, lastSub, initC, flushNow);
            CoopAicSubDualHalf1(cDst0, t, c, g, st, aSlot, evA, curTkSub, initC, flushNow);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicCalcAStride(
    const CoopCubeArgs& t, const CoopAicCtx& c, const CoopAicWaveGeom& g, uint32_t ksPad,
    uint32_t& aLd, uint64_t& aSliceBE)
{
    bool aFlat = (c.numSlices == 1u) && ((!c.ta) || (!g.padA16 && ((t.K & 15u) == 0u)));
    if (c.ta) {
        aLd = aFlat ? t.M : (g.padA16 ? 16u : c.mPad);
        aSliceBE = static_cast<uint64_t>(ksPad) * aLd;
    } else {
        aLd = aFlat ? t.K : ksPad;
        aSliceBE = static_cast<uint64_t>(t.M) * aLd;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicCalcBStride(
    const CoopCubeArgs& t, const CoopAicCtx& c, const CoopAicWaveGeom& g, uint32_t ksPad,
    uint32_t& bLd, uint64_t& bSliceBE)
{
    bool bFlat = (c.numSlices == 1u) && (g.bSpanN == t.N) && (c.tb || (!g.padB16 && ((t.K & 15u) == 0u)));
    if (c.tb) {
        bLd = bFlat ? t.K : ksPad;
        bSliceBE = static_cast<uint64_t>(g.bSpanN) * bLd;
    } else {
        bLd = bFlat ? t.N : (g.padB16 ? 16u : g.bSpanPad);
        bSliceBE = static_cast<uint64_t>(ksPad) * bLd;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicCalcSliceStrides(
    const CoopCubeArgs& t, const CoopAicCtx& c, const CoopAicWaveGeom& g, uint32_t ksPad,
    uint32_t& aLd, uint64_t& aSliceBE, uint32_t& bLd, uint64_t& bSliceBE)
{
    CoopAicCalcAStride(t, c, g, ksPad, aLd, aSliceBE);
    CoopAicCalcBStride(t, c, g, ksPad, bLd, bSliceBE);
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicRunSliceActive(
    __gm__ uint8_t* wsBase, __gm__ float* cDst0, const CoopCubeArgs& t, const CoopAicCtx& c,
    CoopAicWaveGeom& g, CoopAicPipeState& st, uint32_t slot, uint32_t ksPad,
    uint32_t kp0, uint32_t kpLen, bool needRelease, bool isLastSlice)
{
    __cbuf__ half* l1Ahi[2] = {reinterpret_cast<__cbuf__ half*>(0x00000u), reinterpret_cast<__cbuf__ half*>(0x30000u)};
    __cbuf__ half* l1Alo[2] = {reinterpret_cast<__cbuf__ half*>(0x08000u), reinterpret_cast<__cbuf__ half*>(0x38000u)};
    __cbuf__ half* l1Bhi[2] = {reinterpret_cast<__cbuf__ half*>(0x10000u), reinterpret_cast<__cbuf__ half*>(0x40000u)};
    __cbuf__ half* l1Blo[2] = {reinterpret_cast<__cbuf__ half*>(0x20000u), reinterpret_cast<__cbuf__ half*>(0x50000u)};
    __gm__ uint8_t* sPtr = wsBase + static_cast<uint64_t>(slot) * c.slotBytes;
    uint32_t aLd = 0u, bLd = 0u;
    uint64_t aSliceBE = 0ULL, bSliceBE = 0ULL;
    CoopAicCalcSliceStrides(t, c, g, ksPad, aLd, aSliceBE, bLd, bSliceBE);
    const __gm__ half* aHiB = reinterpret_cast<const __gm__ half*>(sPtr) + c.bLoc * aSliceBE;
    const __gm__ half* aLoB = reinterpret_cast<const __gm__ half*>(sPtr + c.aPlaneBytesMax) + c.bLoc * aSliceBE;
    const __gm__ half* bHiB = reinterpret_cast<const __gm__ half*>(sPtr + 2ULL * c.aPlaneBytesMax) + c.bLoc * bSliceBE;
    const __gm__ half* bLoB = reinterpret_cast<const __gm__ half*>(sPtr + 2ULL * c.aPlaneBytesMax + c.bPlaneBytesMax) + c.bLoc * bSliceBE;
    uint32_t numKL1 = (kpLen + t.tkL1 - 1u) / t.tkL1;
    uint32_t l1s0 = st.l1Global & 1u;
    CoopAicWaitL1Free(l1s0, st);
    CoopAicLoadL1Slot(l1Ahi[l1s0], l1Alo[l1s0], l1Bhi[l1s0], l1Blo[l1s0], aHiB, aLoB, bHiB, bLoB, c, g, aLd, bLd, kp0, (kpLen < t.tkL1) ? kpLen : t.tkL1, (numKL1 == 1u), needRelease, slot, l1s0 ? EVENT_ID5 : EVENT_ID4);
    for (uint32_t kIdx = 0u; kIdx < numKL1; ++kIdx, ++st.l1Global) {
        uint32_t l1s = st.l1Global & 1u, l1ns = l1s ^ 1u;
        event_t evL1Cur = l1s ? EVENT_ID5 : EVENT_ID4, evL1Nxt = l1ns ? EVENT_ID5 : EVENT_ID4;
        if (kIdx + 1u < numKL1) {
            CoopAicWaitL1Free(l1ns, st);
            uint32_t kRelN = (kIdx + 1u) * t.tkL1;
            CoopAicLoadL1Slot(l1Ahi[l1ns], l1Alo[l1ns], l1Bhi[l1ns], l1Blo[l1ns], aHiB, aLoB, bHiB, bLoB, c, g, aLd, bLd, kp0 + kRelN, (kpLen - kRelN < t.tkL1) ? (kpLen - kRelN) : t.tkL1, (kIdx + 2u == numKL1), needRelease, slot, evL1Nxt);
        }
        uint32_t kr = (kpLen - kIdx * t.tkL1 < t.tkL1) ? (kpLen - kIdx * t.tkL1) : t.tkL1;
        CoopAicRunKSubLoop(l1Ahi[l1s], l1Alo[l1s], l1Bhi[l1s], l1Blo[l1s], cDst0, t, c, g, st, l1s, evL1Cur, kr, (kIdx + 1u == numKL1), isLastSlice);
    }
    if (needRelease && c.blkNum > 1u) {
        AscendC::CrossCoreWaitFlag<0>(4u + slot);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(6u + slot);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicFlushAndSignalWave(
    __gm__ float* cDst0, const CoopCubeArgs& t, const CoopAicCtx& c, CoopAicWaveGeom& g, CoopAicPipeState& st)
{
    if (g.l0cInited && !g.flushedWave) {
        CubeFlushL0cToGm(cDst0, reinterpret_cast<__cc__ float*>(0x00000u), c.mr, g.nr0, t.N, c.curTm, EVENT_ID6);
        if (g.wave + 1u < c.numWaves) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID6); st.fix0Busy = true; }
        if (g.nr1 > 0u) {
            CubeFlushL0cToGm(cDst0 + 128u, reinterpret_cast<__cc__ float*>(0x10000u), c.mr, g.nr1, t.N, c.curTm, EVENT_ID7);
            if (g.wave + 1u < c.numWaves) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID7); st.fix1Busy = true; }
        }
    }
    if (t.splitK > 1u) {
        if (c.blkNum > 1u) {
            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(10u);
            AscendC::CrossCoreWaitFlag<0>(10u);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(8u);
    } else if (c.needScaleC) {
        if (c.halfEpi && (g.wave + 1u == c.numWaves) && !g.flushedHalf0) {
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(10u);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(8u + (g.wave & 1u));
    }
}

static __aicore__ __attribute__((always_inline)) inline CoopAicWaveGeom CoopAicInitWaveGeom(
    const CoopCubeArgs& t, const CoopAicCtx& c, uint32_t wave, uint32_t& b0Out, uint32_t& nW0Out, uint32_t& n0Out)
{
    CoopAicWaveGeom g{};
    g.wave = wave;
    g.wB = wave / c.numNWaves;
    g.wN = wave - g.wB * c.numNWaves;
    b0Out = g.wB * t.bWave;
    uint32_t cb = (t.batch - b0Out < t.bWave) ? (t.batch - b0Out) : t.bWave;
    nW0Out = g.wN * t.nWaveSize;
    uint32_t nwSize = (t.N - nW0Out < t.nWaveSize) ? (t.N - nW0Out) : t.nWaveSize;
    g.bSpanN = c.sharedFullN ? t.N : nwSize;
    g.bSpanPad = Align16(g.bSpanN);
    g.padA16 = (c.ta && t.M < 16u);
    g.padB16 = (!c.tb && g.bSpanN < 16u);
    n0Out = 0u;
    g.waveActive = c.baseActive && (c.bLoc < cb);
    if (g.waveActive) {
        CalcStrip16(nwSize, t.nStrips, c.nsIdx, n0Out, g.nr);
        g.waveActive = (g.nr > 0u);
    }
    g.bNOff = c.sharedFullN ? (nW0Out + n0Out) : n0Out;
    g.nr0 = (g.nr > 128u) ? 128u : g.nr;
    g.nr1 = (g.nr > 128u) ? (g.nr - 128u) : 0u;
    g.curTn0 = Align16(g.nr0);
    g.curTn1 = (g.nr1 > 0u) ? Align16(g.nr1) : 0u;
    g.curTnTot = Align16(g.nr);
    return g;
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicRunOneWave(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, __gm__ float* partBase,
    const CoopCubeArgs& t, const CoopAicCtx& c, CoopAicPipeState& st, uint32_t wave)
{
    uint32_t b0 = 0u, nW0 = 0u, n0 = 0u;
    CoopAicWaveGeom g = CoopAicInitWaveGeom(t, c, wave, b0, nW0, n0);
    __gm__ float* cOut = (t.splitK > 1u) ? (partBase + static_cast<uint64_t>(c.kPart) * c.partStrideElems) : cGm;
    __gm__ float* cDst0 = cOut + (b0 + c.bLoc) * c.cBatchElems + static_cast<uint64_t>(c.m0) * t.N + nW0 + n0;
    for (uint32_t sl = 0u; sl < c.numSlices; ++sl, ++st.step) {
        uint32_t syncStep = c.sharedFullN ? g.wB : st.step;
        uint32_t slot = syncStep & 1u;
        bool needRelease = ((!c.sharedFullN) || (g.wN + 1u == c.numNWaves)) &&
            (syncStep + 2u < (c.sharedFullN ? c.numBWaves : c.totalSteps));
        if (!c.sharedFullN || g.wN == 0u) {
            AscendC::CrossCoreWaitFlag<2>(slot);
            if (c.blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(2u + slot); AscendC::CrossCoreWaitFlag<0>(2u + slot); }
        }
        uint32_t ks = (t.K - sl * t.kSlice < t.kSlice) ? (t.K - sl * t.kSlice) : t.kSlice;
        uint32_t kp0 = 0u, kpLen = ks;
        if (t.splitK > 1u) { CalcStrip128(ks, t.splitK, c.kPart, kp0, kpLen); }
        if (g.waveActive && kpLen > 0u) {
            CoopAicRunSliceActive(wsBase, cDst0, t, c, g, st, slot, Align16(ks), kp0, kpLen, needRelease, (sl + 1u == c.numSlices));
        } else if (needRelease) {
            if (c.blkNum > 1u) { AscendC::CrossCoreSetFlag<0, PIPE_MTE2>(4u + slot); AscendC::CrossCoreWaitFlag<0>(4u + slot); }
            AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(6u + slot);
        }
        if (sl + 1u == c.numSlices) { CoopAicFlushAndSignalWave(cDst0, t, c, g, st); }
    }
}

static __aicore__ __attribute__((always_inline)) inline void CoopAicDrainPipes(const CoopAicPipeState& st)
{
    if (st.l1Busy0) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); }
    if (st.l1Busy1) { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5); }
    if (st.aBusy0) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
    if (st.aBusy1) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
    if (st.b0Busy) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); }
    if (st.b1Busy) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); }
    if (st.fix0Busy) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6); }
    if (st.fix1Busy) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); }
}

static __aicore__ __attribute__((always_inline)) inline CoopAicCtx InitCoopAicCtx(const CoopCubeArgs& t)
{
    CoopAicCtx c{};
    c.cid = static_cast<uint32_t>(get_block_idx());
    c.blkNum = static_cast<uint32_t>(get_block_num());
    c.ta = (t.flags & 1u) != 0u;
    c.tb = (t.flags & 2u) != 0u;
    c.needScaleC = (t.flags & 16u) != 0u;
    c.sharedFullN = (t.flags & 32768u) != 0u;
    c.halfEpi = (t.flags & 65536u) != 0u;
    c.numBWaves = (t.batch + t.bWave - 1u) / t.bWave;
    c.numNWaves = (t.N + t.nWaveSize - 1u) / t.nWaveSize;
    c.numWaves = c.numBWaves * c.numNWaves;
    c.numSlices = (t.K + t.kSlice - 1u) / t.kSlice;
    c.totalSteps = c.numWaves * c.numSlices;
    c.mPad = Align16(t.M);
    uint32_t nwPadMax = Align16(c.sharedFullN ? t.N : t.nWaveSize);
    uint32_t ksPadMax = Align16((t.K < t.kSlice) ? t.K : t.kSlice);
    c.aPlaneBytesMax = Align512(static_cast<uint64_t>(t.bWave) * c.mPad * ksPadMax * 2ULL + 512ULL);
    c.bPlaneBytesMax = Align512(static_cast<uint64_t>(t.bWave) * ksPadMax * nwPadMax * 2ULL + 512ULL);
    c.slotBytes = 2ULL * (c.aPlaneBytesMax + c.bPlaneBytesMax);
    c.cBatchElems = static_cast<uint64_t>(t.M) * t.N;
    c.partStrideElems = Align128(static_cast<uint64_t>(t.batch) * c.cBatchElems);
    uint32_t tilesPerB = t.mStrips * t.nStrips;
    c.baseActive = (c.cid < t.bWave * tilesPerB * t.splitK);
    if (c.baseActive) {
        c.kPart = c.cid % t.splitK;
        uint32_t tileId = c.cid / t.splitK;
        c.bLoc = tileId / tilesPerB;
        uint32_t rem = tileId - c.bLoc * tilesPerB;
        c.nsIdx = rem % t.nStrips;
        CalcStrip16(t.M, t.mStrips, rem / t.nStrips, c.m0, c.mr);
        c.curTm = Align16(c.mr);
        c.baseActive = (c.mr > 0u);
    }
    return c;
}

__aicore__ __attribute__((always_inline)) inline void RunCoopKSliceAic(
    __gm__ float* cGm, __gm__ uint8_t* wsBase, const CoopCubeArgs& t)
{
    CoopAicCtx c = InitCoopAicCtx(t);
    uint64_t abTotal = (c.numWaves == 1u && c.numSlices == 1u) ? c.slotBytes : (2ULL * c.slotBytes);
    __gm__ float* partBase = reinterpret_cast<__gm__ float*>(wsBase + abTotal);
    set_nd_para(1ULL);
    set_atomic_none();
    pipe_barrier(PIPE_FIX);
    CoopAicPipeState st;
    for (uint32_t wave = 0u; wave < c.numWaves; ++wave) {
        CoopAicRunOneWave(cGm, wsBase, partBase, t, c, st, wave);
    }
    CoopAicDrainPipes(st);
}

}  // namespace sgemm_v10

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

#include "sgemm_fp16_cube_ub_ops.h"

namespace sgemm_v10 {

static __aicore__ __attribute__((always_inline)) inline void RescaleTileMix11(
    __ubuf__ float* ub, __gm__ float* cTile, uint32_t mr, uint32_t nr, uint32_t ld, float sc, event_t ev)
{
    CopyRectGmToUb(ub, cTile, mr, nr, ld);
    SyncMte2ToV(ev);
    VecMulsF32Chunked(ub, ub, sc, Align64(mr * nr));
    SyncVToMte3(ev);
    CopyRectUbToGm(cTile, ub, mr, nr, ld);
}

static __aicore__ __attribute__((always_inline)) inline void RescaleTileFast(
    __ubuf__ float* ub, __gm__ float* cTile, uint32_t mr, uint32_t nr, uint32_t ld,
    float sc, uint32_t sub, event_t ev)
{
    uint32_t hr = mr >> 1;
    uint32_t r0 = (sub == 0u) ? 0u : hr;
    uint32_t rc = (sub == 0u) ? hr : (mr - hr);
    RescaleTileMix11(ub, cTile + static_cast<uint64_t>(r0) * ld, rc, nr, ld, sc, ev);
}

static __aicore__ __attribute__((always_inline)) inline void RescaleTileFlatRange(
    __gm__ float* cTileGm, uint32_t begin, uint32_t end, float sc)
{
    __ubuf__ float* flatUb = reinterpret_cast<__ubuf__ float*>(0);
    for (uint32_t off = begin; off < end; off += 16384u) {
        uint32_t cnt = (end - off < 16384u) ? (end - off) : 16384u;
        Load1DContigToUb(flatUb, cTileGm + off, cnt);
        SyncMte2ToV(EVENT_ID0);
        VecMulsF32Chunked(flatUb, flatUb, sc, Align64(cnt));
        SyncVToMte3(EVENT_ID0);
        Store1DContigFromUb(cTileGm + off, flatUb, cnt);
        if (off + cnt < end) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

static __aicore__ __attribute__((noinline)) void RescaleTileInPlace(
    __gm__ float* cTileGm, uint32_t mr, uint32_t nr, uint32_t N, float sc, uint32_t sub)
{
    if ASCEND_IS_AIV {
        uint32_t halfR = (mr + 1u) >> 1;
        uint32_t rStart = (sub == 0u) ? 0u : halfR;
        uint32_t rEnd = (sub == 0u) ? halfR : mr;
        if (rStart >= rEnd) {
            return;
        }
        if (nr == N && (nr & 7u) != 0u) {
            RescaleTileFlatRange(cTileGm, rStart * nr, rEnd * nr, sc);
            return;
        }
        __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0);
        uint32_t nrA8 = Align8(nr);
        const uint32_t safeNrA8 = (nrA8 > 0u) ? nrA8 : 8u;
        uint32_t maxR = (16384u / safeNrA8) > 0u ? (16384u / safeNrA8) : 1u;
        for (uint32_t r = rStart; r < rEnd; r += maxR) {
            uint32_t rc = (rEnd - r < maxR) ? (rEnd - r) : maxR;
            LoadCRowsForRescale(ubX, cTileGm, r, rc, nr, N);
            SyncMte2ToV(EVENT_ID0);
            VecMulsF32Chunked(ubX, ubX, sc, Align64(rc * nrA8));
            SyncVToMte3(EVENT_ID0);
            Store2DFromUb(cTileGm + static_cast<uint64_t>(r) * N, ubX, rc, nr, N, nrA8);
            if (r + rc < rEnd) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RescaleFlat1DLoop(
    __gm__ float* cGm, uint64_t elemStart, uint64_t elemEnd, float sc)
{
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x08200u)};
    constexpr uint64_t CHUNK = 8192ULL;
    uint64_t rem = elemEnd - elemStart;
    uint32_t numChunks = static_cast<uint32_t>((rem + CHUNK - 1ULL) / CHUNK);
    Load1DContigToUb(ubX[0], cGm + elemStart, static_cast<uint32_t>((rem < CHUNK) ? rem : CHUNK));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t c = 0u; c < numChunks; ++c) {
        uint32_t s = c & 1u, ns = s ^ 1u;
        event_t evCur = (s == 0u) ? EVENT_ID0 : EVENT_ID1;
        event_t evNxt = (ns == 0u) ? EVENT_ID0 : EVENT_ID1;
        if (c + 1u < numChunks) {
            if (c >= 1u) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt);
            }
            uint64_t offN = elemStart + static_cast<uint64_t>(c + 1u) * CHUNK;
            Load1DContigToUb(ubX[ns], cGm + offN, static_cast<uint32_t>((elemEnd - offN < CHUNK) ? (elemEnd - offN) : CHUNK));
            set_flag(PIPE_MTE2, PIPE_V, evNxt);
        }
        if (c >= 2u) {
            wait_flag(PIPE_MTE3, PIPE_V, evCur);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint64_t off = elemStart + static_cast<uint64_t>(c) * CHUNK;
        uint32_t cnt = static_cast<uint32_t>((elemEnd - off < CHUNK) ? (elemEnd - off) : CHUNK);
        vmuls(ubX[s], ubX[s], sc, static_cast<uint8_t>(Align64(cnt) >> 6), 1, 1, 8, 8);
        SyncVToMte3(evCur);
        Store1DContigFromUb(cGm + off, ubX[s], cnt);
        if (c + 2u < numChunks) {
            set_flag(PIPE_MTE3, PIPE_MTE2, evCur);
            set_flag(PIPE_MTE3, PIPE_V, evCur);
        }
    }
}

static __aicore__ __attribute__((noinline)) void RescaleFlat1D(
    __gm__ float* cGm, uint64_t totalElems, float sc, uint32_t aivId, uint32_t totalAivs)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        uint64_t totalLines = (totalElems + 127ULL) >> 7;
        uint64_t lStart = (totalLines * aivId) / totalAivs;
        uint64_t lEnd = (totalLines * (aivId + 1u)) / totalAivs;
        if (lStart >= lEnd) {
            return;
        }
        uint64_t elemStart = lStart << 7;
        uint64_t elemEnd = ((lEnd << 7) > totalElems) ? totalElems : (lEnd << 7);
        RescaleFlat1DLoop(cGm, elemStart, elemEnd, sc);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceTreeInUb(
    __ubuf__ float* ubAll, uint32_t cntPad64, uint32_t splitK, float sc, bool needScaleC)
{
    uint32_t active = splitK;
    while (active > 1u) {
        uint32_t half = active >> 1;
        uint32_t off = 0u;
        uint32_t rem = (half * cntPad64) >> 6;
        while (rem > 0u) {
            uint8_t r = static_cast<uint8_t>((rem > 255u) ? 255u : rem);
            vadd(ubAll + off, ubAll + off, ubAll + half * cntPad64 + off, r, 1, 1, 1, 8, 8, 8);
            off += static_cast<uint32_t>(r) << 6;
            rem -= r;
        }
        pipe_barrier(PIPE_V);
        if ((active & 1u) != 0u) {
            vadd(ubAll, ubAll, ubAll + (active - 1u) * cntPad64, static_cast<uint8_t>(cntPad64 >> 6), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        active = half;
    }
    if (needScaleC) {
        vmuls(ubAll, ubAll, sc, static_cast<uint8_t>(cntPad64 >> 6), 1, 1, 8, 8);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceSplitKTree1D(
    __gm__ float* cGm, __gm__ const float* partialBase, uint64_t elemStart,
    uint32_t cnt, uint32_t cntPad64, uint64_t partialStrideElems, uint32_t splitK,
    float sc, bool needScaleC)
{
    __ubuf__ float* ubAll = reinterpret_cast<__ubuf__ float*>(0x00000u);
    uint16_t blks = static_cast<uint16_t>(cntPad64 >> 3);
    if (cnt == cntPad64) {
        copy_gm_to_ubuf(
            ubAll, const_cast<__gm__ float*>(partialBase + elemStart), 0,
            static_cast<uint16_t>(splitK), blks, static_cast<uint16_t>((partialStrideElems - cntPad64) >> 3), 0);
    } else {
        uint16_t validBlks = static_cast<uint16_t>((cnt + 7u) >> 3);
        copy_gm_to_ubuf(
            ubAll, const_cast<__gm__ float*>(partialBase + elemStart), 0,
            static_cast<uint16_t>(splitK), validBlks,
            static_cast<uint16_t>((partialStrideElems >> 3) - validBlks), static_cast<uint16_t>(blks - validBlks));
    }
    SyncMte2ToV(EVENT_ID0);
    ReduceTreeInUb(ubAll, cntPad64, splitK, sc, needScaleC);
    SyncVToMte3(EVENT_ID0);
    Store1DContigFromUb(cGm + elemStart, ubAll, cnt);
}

static __aicore__ __attribute__((always_inline)) inline void LoadReduceSlice(
    __ubuf__ float* dstUb, __gm__ const float* srcGm, uint32_t cnt, bool contigLoad)
{
    if (contigLoad) {
        Load1DContigToUb(dstUb, srcGm, cnt);
    } else {
        copy_gm_to_ubuf(dstUb, const_cast<__gm__ float*>(srcGm), 0, 1, static_cast<uint16_t>((cnt + 7u) >> 3), 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceSplitKChunkAccum(
    __ubuf__ float* ubAcc, __ubuf__ float* ubTmp0, __ubuf__ float* ubTmp1,
    __gm__ const float* partialBase, uint64_t off, uint64_t partialStrideElems,
    uint32_t splitK, uint32_t cnt, bool contigLoad)
{
    __ubuf__ float* ubTmp[2] = {ubTmp0, ubTmp1};
    uint8_t reps = static_cast<uint8_t>(Align64(cnt) >> 6);
    LoadReduceSlice(ubAcc, partialBase + off, cnt, contigLoad);
    if (splitK > 1u) {
        LoadReduceSlice(ubTmp[0], partialBase + partialStrideElems + off, cnt, contigLoad);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
        SyncMte2ToV(EVENT_ID0);
    }
    for (uint32_t kp = 1u; kp < splitK; ++kp) {
        uint32_t s = (kp - 1u) & 1u, ns = s ^ 1u;
        event_t evS = s ? EVENT_ID1 : EVENT_ID0, evNS = ns ? EVENT_ID1 : EVENT_ID0;
        if (kp + 1u < splitK) {
            if (kp >= 2u) {
                wait_flag(PIPE_V, PIPE_MTE2, evNS);
            }
            LoadReduceSlice(ubTmp[ns], partialBase + static_cast<uint64_t>(kp + 1u) * partialStrideElems + off, cnt, contigLoad);
            set_flag(PIPE_MTE2, PIPE_V, evNS);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evS);
        vadd(ubAcc, ubAcc, ubTmp[s], reps, 1, 1, 1, 8, 8, 8);
        if (kp + 2u < splitK) {
            set_flag(PIPE_V, PIPE_MTE2, evS);
        }
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((noinline)) void ReduceSplitKFlat1D(
    __gm__ float* cGm, __gm__ const float* partialBase, uint64_t totalElems,
    uint64_t partialStrideElems, uint32_t splitK, float sc, bool needScaleC,
    uint32_t aivId, uint32_t totalAivs)
{
    if ASCEND_IS_AIV {
        uint64_t totalLines = (totalElems + 63ULL) >> 6;
        uint64_t lStart = (totalLines * aivId) / totalAivs;
        uint64_t lEnd = (totalLines * (aivId + 1u)) / totalAivs;
        if (lStart >= lEnd) {
            return;
        }
        uint64_t elemStart = lStart << 6;
        uint64_t elemEnd = ((lEnd << 6) > totalElems) ? totalElems : (lEnd << 6);
        uint64_t myElems = elemEnd - elemStart;
        uint32_t cntPad64 = Align64(static_cast<uint32_t>(myElems));
        uint64_t srcGapBlks = (partialStrideElems >= cntPad64) ? ((partialStrideElems - cntPad64) >> 3) : 65536ULL;
        if (myElems <= 8192ULL && partialStrideElems >= cntPad64 &&
            static_cast<uint64_t>(splitK) * cntPad64 <= 32768ULL && srcGapBlks <= 65535ULL) {
            ReduceSplitKTree1D(
                cGm, partialBase, elemStart, static_cast<uint32_t>(myElems),
                cntPad64, partialStrideElems, splitK, sc, needScaleC);
            return;
        }
        __ubuf__ float* ubAcc = reinterpret_cast<__ubuf__ float*>(0x00000u);
        __ubuf__ float* ubTmp0 = reinterpret_cast<__ubuf__ float*>(0x08100u);
        __ubuf__ float* ubTmp1 = reinterpret_cast<__ubuf__ float*>(0x10300u);
        for (uint64_t off = elemStart; off < elemEnd; off += 8192ULL) {
            uint32_t cnt = static_cast<uint32_t>((elemEnd - off < 8192ULL) ? (elemEnd - off) : 8192ULL);
            ReduceSplitKChunkAccum(ubAcc, ubTmp0, ubTmp1, partialBase, off, partialStrideElems, splitK, cnt, false);
            if (needScaleC) {
                vmuls(ubAcc, ubAcc, sc, static_cast<uint8_t>(Align64(cnt) >> 6), 1, 1, 8, 8);
            }
            SyncVToMte3(EVENT_ID0);
            Store1DContigFromUb(cGm + off, ubAcc, cnt);
            if (off + 8192ULL < elemEnd) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceSplitKFlat(
    __gm__ float* cGm, __gm__ const float* partBase, uint64_t totalElems,
    uint32_t splitK, uint64_t partStrideElems, float scVal, bool needScaleC,
    uint32_t aivId, uint32_t totalAivs)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        uint64_t totalLines = (totalElems + 255ULL) >> 8;
        uint64_t lStart = (totalLines * aivId) / totalAivs;
        uint64_t lEnd = (totalLines * (aivId + 1u)) / totalAivs;
        if (lStart >= lEnd) {
            return;
        }
        uint64_t elemStart = lStart << 8;
        uint64_t elemEnd = ((lEnd << 8) > totalElems) ? totalElems : (lEnd << 8);
        __ubuf__ float* ubAcc = reinterpret_cast<__ubuf__ float*>(0x00000u);
        __ubuf__ float* ubTmp0 = reinterpret_cast<__ubuf__ float*>(0x08100u);
        __ubuf__ float* ubTmp1 = reinterpret_cast<__ubuf__ float*>(0x10200u);
        for (uint64_t off = elemStart; off < elemEnd; off += 8192ULL) {
            uint32_t cnt = static_cast<uint32_t>((elemEnd - off < 8192ULL) ? (elemEnd - off) : 8192ULL);
            ReduceSplitKChunkAccum(ubAcc, ubTmp0, ubTmp1, partBase, off, partStrideElems, splitK, cnt, true);
            if (needScaleC) {
                vmuls(ubAcc, ubAcc, scVal, static_cast<uint8_t>(Align64(cnt) >> 6), 1, 1, 8, 8);
            }
            SyncVToMte3(EVENT_ID0);
            Store1DContigFromUb(cGm + off, ubAcc, cnt);
            SyncMte3ToMte2AndV(EVENT_ID7);
        }
    }
}

}  // namespace sgemm_v10

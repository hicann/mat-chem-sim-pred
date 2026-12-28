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

static __aicore__ __attribute__((always_inline)) inline void FindStreamKCoreRange(
    uint32_t tile, uint32_t numKL1, uint32_t W, uint32_t blkNum, uint32_t& c0, uint32_t& c1)
{
    uint32_t tW0 = tile * numKL1;
    uint32_t tW1 = tW0 + numKL1;
    c0 = static_cast<uint32_t>((static_cast<uint64_t>(tW0) * blkNum) / W);
    while (c0 < blkNum && (W * (c0 + 1u)) / blkNum <= tW0) {
        ++c0;
    }
    while (c0 > 0u && (W * c0) / blkNum > tW0) {
        --c0;
    }
    c1 = c0;
    while (c1 + 1u < blkNum && (W * (c1 + 1u)) / blkNum < tW1) {
        ++c1;
    }
}

static __aicore__ __attribute__((always_inline)) inline void StreamKRescaleOnlyStrip(
    __gm__ float* cTileGm, uint32_t rStart, uint32_t rEnd, uint32_t nr, uint32_t N, float sc, bool hasNextStrip)
{
    __ubuf__ float* ubA[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x0C200u)};
    uint32_t nrA8 = Align8(nr);
    const uint32_t safeNrA8 = (nrA8 > 0u) ? nrA8 : 8u;
    uint32_t maxR = (6144u / safeNrA8) > 0u ? (6144u / safeNrA8) : 1u;
    uint32_t rowsTot = rEnd - rStart;
    uint32_t nChunks = (rowsTot + maxR - 1u) / maxR;
    LoadCRowsForRescale(ubA[0], cTileGm, rStart, (rowsTot < maxR) ? rowsTot : maxR, nr, N);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t ch = 0u; ch < nChunks; ++ch) {
        uint32_t s = ch & 1u, ns = s ^ 1u;
        event_t evCur = s ? EVENT_ID1 : EVENT_ID0, evNxt = ns ? EVENT_ID1 : EVENT_ID0;
        if (ch + 1u < nChunks) {
            if (ch >= 1u) { wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt); }
            uint32_t rN = rStart + (ch + 1u) * maxR;
            LoadCRowsForRescale(ubA[ns], cTileGm, rN, (rEnd - rN < maxR) ? (rEnd - rN) : maxR, nr, N);
            set_flag(PIPE_MTE2, PIPE_V, evNxt);
        }
        if (ch >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evCur); }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint32_t r = rStart + ch * maxR, rc = (rEnd - r < maxR) ? (rEnd - r) : maxR;
        vmuls(ubA[s], ubA[s], sc, static_cast<uint8_t>(Align64(rc * nrA8) >> 6), 1, 1, 8, 8);
        SyncVToMte3(evCur);
        Store2DFromUb(cTileGm + static_cast<uint64_t>(r) * N, ubA[s], rc, nr, N, nrA8);
        if (ch + 2u < nChunks) { set_flag(PIPE_MTE3, PIPE_MTE2, evCur); set_flag(PIPE_MTE3, PIPE_V, evCur); }
    }
    if (hasNextStrip) { set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
}

static __aicore__ __attribute__((always_inline)) inline void StreamKReduce2PartialsStrip(
    __gm__ float* cTileGm, __gm__ const float* partialBase, uint64_t slotStrideElems,
    uint32_t tile, uint32_t c0, uint32_t c1, uint32_t W, uint32_t blkNum, uint32_t numKL1,
    uint32_t rStart, uint32_t rEnd, uint32_t nr, uint32_t N, uint32_t tn, uint32_t curTn,
    float sc, bool needScaleC, bool hasNextStrip)
{
    __ubuf__ float* ubA[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x0C200u)};
    __ubuf__ float* ubB[2] = {reinterpret_cast<__ubuf__ float*>(0x06100u), reinterpret_cast<__ubuf__ float*>(0x12300u)};
    uint32_t maxR = (6144u / curTn) > 0u ? (6144u / curTn) : 1u;
    uint32_t rowsTot = rEnd - rStart, nChunks = (rowsTot + maxR - 1u) / maxR;
    uint32_t pSlot0 = (tile == ((W * c0) / blkNum) / numKL1) ? 0u : 1u;
    uint32_t pSlot1 = (tile == ((W * c1) / blkNum) / numKL1) ? 0u : 1u;
    const __gm__ float* base0 = partialBase + static_cast<uint64_t>(c0 * 2u + pSlot0) * slotStrideElems;
    const __gm__ float* base1 = partialBase + static_cast<uint64_t>(c1 * 2u + pSlot1) * slotStrideElems;
    uint32_t rc0 = (rowsTot < maxR) ? rowsTot : maxR;
    LoadPartialRows(ubA[0], base0 + static_cast<uint64_t>(rStart) * tn, rc0, curTn, tn);
    LoadPartialRows(ubB[0], base1 + static_cast<uint64_t>(rStart) * tn, rc0, curTn, tn);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t ch = 0u; ch < nChunks; ++ch) {
        uint32_t s = ch & 1u, ns = s ^ 1u;
        event_t evCur = s ? EVENT_ID1 : EVENT_ID0, evNxt = ns ? EVENT_ID1 : EVENT_ID0;
        if (ch + 1u < nChunks) {
            if (ch >= 1u) { wait_flag(PIPE_MTE3, PIPE_MTE2, evNxt); }
            uint32_t rN = rStart + (ch + 1u) * maxR, rcN = (rEnd - rN < maxR) ? (rEnd - rN) : maxR;
            LoadPartialRows(ubA[ns], base0 + static_cast<uint64_t>(rN) * tn, rcN, curTn, tn);
            LoadPartialRows(ubB[ns], base1 + static_cast<uint64_t>(rN) * tn, rcN, curTn, tn);
            set_flag(PIPE_MTE2, PIPE_V, evNxt);
        }
        if (ch >= 2u) { wait_flag(PIPE_MTE3, PIPE_V, evCur); }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint32_t r = rStart + ch * maxR, rc = (rEnd - r < maxR) ? (rEnd - r) : maxR;
        uint8_t reps = static_cast<uint8_t>(Align64(rc * curTn) >> 6);
        vadd(ubA[s], ubA[s], ubB[s], reps, 1, 1, 1, 8, 8, 8);
        if (needScaleC) { pipe_barrier(PIPE_V); vmuls(ubA[s], ubA[s], sc, reps, 1, 1, 8, 8); }
        SyncVToMte3(evCur);
        Store2DFromUb(cTileGm + static_cast<uint64_t>(r) * N, ubA[s], rc, nr, N, curTn);
        if (ch + 2u < nChunks) { set_flag(PIPE_MTE3, PIPE_MTE2, evCur); set_flag(PIPE_MTE3, PIPE_V, evCur); }
    }
    if (hasNextStrip) { set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
}

static __aicore__ __attribute__((always_inline)) inline const __gm__ float* StreamKPartialPtr(
    __gm__ const float* partialBase, uint64_t slotStrideElems,
    uint32_t coreIdx, uint32_t tile, uint32_t W, uint32_t blkNum, uint32_t numKL1, uint32_t r, uint32_t tn)
{
    uint32_t pSlot = (tile == ((W * coreIdx) / blkNum) / numKL1) ? 0u : 1u;
    return partialBase + static_cast<uint64_t>(coreIdx * 2u + pSlot) * slotStrideElems + static_cast<uint64_t>(r) * tn;
}

static __aicore__ __attribute__((always_inline)) inline void StreamKAccumPartialsRowChunk(
    __ubuf__ float* ubAcc, __ubuf__ float* ubTmp0, __ubuf__ float* ubTmp1,
    __gm__ const float* partialBase, uint64_t slotStrideElems,
    uint32_t tile, uint32_t c0, uint32_t nPartials, uint32_t W, uint32_t blkNum, uint32_t numKL1,
    uint32_t r, uint32_t rc, uint32_t curTn, uint32_t tn, uint8_t reps)
{
    __ubuf__ float* ubTmp[2] = {ubTmp0, ubTmp1};
    LoadPartialRows(ubAcc, StreamKPartialPtr(partialBase, slotStrideElems, c0, tile, W, blkNum, numKL1, r, tn), rc, curTn, tn);
    LoadPartialRows(ubTmp[0], StreamKPartialPtr(partialBase, slotStrideElems, c0 + 1u, tile, W, blkNum, numKL1, r, tn), rc, curTn, tn);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t p = 1u; p < nPartials; ++p) {
        uint32_t s = (p - 1u) & 1u, ns = s ^ 1u;
        event_t evS = s ? EVENT_ID1 : EVENT_ID0, evNS = ns ? EVENT_ID1 : EVENT_ID0;
        if (p + 1u < nPartials) {
            if (p >= 2u) { wait_flag(PIPE_V, PIPE_MTE2, evNS); }
            LoadPartialRows(ubTmp[ns], StreamKPartialPtr(partialBase, slotStrideElems, c0 + p + 1u, tile, W, blkNum, numKL1, r, tn), rc, curTn, tn);
            set_flag(PIPE_MTE2, PIPE_V, evNS);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evS);
        vadd(ubAcc, ubAcc, ubTmp[s], reps, 1, 1, 1, 8, 8, 8);
        if (p + 2u < nPartials) { set_flag(PIPE_V, PIPE_MTE2, evS); }
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void StreamKReduceMultiPartialsStrip(
    __gm__ float* cTileGm, __gm__ const float* partialBase, uint64_t slotStrideElems,
    uint32_t tile, uint32_t c0, uint32_t nPartials, uint32_t W, uint32_t blkNum, uint32_t numKL1,
    uint32_t rStart, uint32_t rEnd, uint32_t nr, uint32_t N, uint32_t tn, uint32_t curTn,
    float sc, bool needScaleC)
{
    __ubuf__ float* ubAcc = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ float* ubTmp0 = reinterpret_cast<__ubuf__ float*>(0x06100u);
    __ubuf__ float* ubTmp1 = reinterpret_cast<__ubuf__ float*>(0x0C200u);
    uint32_t maxR = (6144u / curTn) > 0u ? (6144u / curTn) : 1u;
    for (uint32_t r = rStart; r < rEnd; r += maxR) {
        uint32_t rc = (rEnd - r < maxR) ? (rEnd - r) : maxR;
        uint8_t reps = static_cast<uint8_t>(Align64(rc * curTn) >> 6);
        StreamKAccumPartialsRowChunk(ubAcc, ubTmp0, ubTmp1, partialBase, slotStrideElems, tile, c0, nPartials, W, blkNum, numKL1, r, rc, curTn, tn, reps);
        if (needScaleC) { vmuls(ubAcc, ubAcc, sc, reps, 1, 1, 8, 8); }
        SyncVToMte3(EVENT_ID0);
        Store2DFromUb(cTileGm + static_cast<uint64_t>(r) * N, ubAcc, rc, nr, N, curTn);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void StreamKProcessStrip(
    __gm__ float* cChunkGm, __gm__ const float* partialBase, uint32_t M, uint32_t N,
    uint32_t tm, uint32_t tn, uint32_t mTiles, uint32_t nTiles, uint32_t numKL1,
    uint32_t W, uint32_t blkNum, bool colMajor, float sc, bool needScaleC, bool skipFullTiles,
    uint32_t tile, uint32_t rs, uint32_t subPerTile, bool hasNextStrip)
{
    uint32_t c0 = 0u, c1 = 0u;
    FindStreamKCoreRange(tile, numKL1, W, blkNum, c0, c1);
    uint32_t nPartials = c1 - c0 + 1u;
    if (nPartials <= 1u && (skipFullTiles || !needScaleC)) {
        return;
    }
    uint32_t b = 0u, mt = 0u, nt = 0u;
    DecodeTileOrder(tile, mTiles, nTiles, colMajor, b, mt, nt);
    uint32_t m0 = mt * tm, n0 = nt * tn;
    uint32_t mr = (M - m0 < tm) ? (M - m0) : tm, nr = (N - n0 < tn) ? (N - n0) : tn;
    uint32_t rStart = (mr * rs) / subPerTile, rEnd = (mr * (rs + 1u)) / subPerTile;
    if (rStart >= rEnd) {
        return;
    }
    __gm__ float* cTileGm = cChunkGm + b * static_cast<uint64_t>(M) * N + static_cast<uint64_t>(m0) * N + n0;
    uint64_t slotStrideElems = static_cast<uint64_t>(tm) * tn;
    if (nPartials <= 1u) {
        StreamKRescaleOnlyStrip(cTileGm, rStart, rEnd, nr, N, sc, hasNextStrip);
    } else if (nPartials == 2u) {
        StreamKReduce2PartialsStrip(cTileGm, partialBase, slotStrideElems, tile, c0, c1, W, blkNum, numKL1, rStart, rEnd, nr, N, tn, Align16(nr), sc, needScaleC, hasNextStrip);
    } else {
        StreamKReduceMultiPartialsStrip(cTileGm, partialBase, slotStrideElems, tile, c0, nPartials, W, blkNum, numKL1, rStart, rEnd, nr, N, tn, Align16(nr), sc, needScaleC);
    }
}

static __aicore__ __attribute__((noinline)) void ReduceStreamKEpilogue(
    __gm__ float* cChunkGm, __gm__ const float* partialBase, uint32_t chunkB, uint32_t M, uint32_t N,
    uint32_t tm, uint32_t tn, uint32_t mTiles, uint32_t nTiles, uint32_t numKL1, uint32_t blkNum,
    bool colMajor, float sc, bool needScaleC, bool skipFullTiles, uint32_t aivId, uint32_t totalAivs)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        uint32_t T = chunkB * mTiles * nTiles;
        uint32_t W = T * numKL1;
        uint32_t subPerTile = (totalAivs + T - 1u) / T;
        if (subPerTile < 1u) { subPerTile = 1u; }
        if (subPerTile > tm) { subPerTile = tm; }
        uint32_t totalStrips = T * subPerTile;
        uint32_t sStart = (totalStrips * aivId) / totalAivs;
        uint32_t sEnd = (totalStrips * (aivId + 1u)) / totalAivs;
        for (uint32_t strip = sStart; strip < sEnd; ++strip) {
            uint32_t tile = strip / subPerTile;
            StreamKProcessStrip(
                cChunkGm, partialBase, M, N, tm, tn, mTiles, nTiles, numKL1, W, blkNum,
                colMajor, sc, needScaleC, skipFullTiles, tile, strip - tile * subPerTile, subPerTile, (strip + 1u < sEnd));
        }
    }
}

static __aicore__ __attribute__((noinline)) void ReduceStreamKSplitOnly(
    __gm__ float* cChunkGm, __gm__ const float* partialBase, uint32_t chunkB, uint32_t M, uint32_t N,
    uint32_t tm, uint32_t tn, uint32_t mTiles, uint32_t nTiles, uint32_t numKL1, uint32_t blkNum,
    bool colMajor, float sc, bool needScaleC, uint32_t aivId, uint32_t totalAivs)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        uint32_t W = chunkB * mTiles * nTiles * numKL1;
        uint32_t splitTiles[MAX_CLUSTERS];
        uint32_t nSplit = 0u;
        for (uint32_t c = 1u; c < blkNum; ++c) {
            uint32_t u = (W * c) / blkNum;
            uint32_t tIdx = u / numKL1;
            if ((u % numKL1) != 0u && (nSplit == 0u || splitTiles[nSplit - 1u] != tIdx)) {
                splitTiles[nSplit++] = tIdx;
            }
        }
        if (nSplit == 0u) { return; }
        uint32_t subPerTile = (totalAivs + nSplit - 1u) / nSplit;
        if (subPerTile < 1u) { subPerTile = 1u; }
        if (subPerTile > tm) { subPerTile = tm; }
        uint32_t totalStrips = nSplit * subPerTile;
        uint32_t sStart = (totalStrips * aivId) / totalAivs;
        uint32_t sEnd = (totalStrips * (aivId + 1u)) / totalAivs;
        for (uint32_t strip = sStart; strip < sEnd; ++strip) {
            uint32_t spIdx = strip / subPerTile;
            StreamKProcessStrip(
                cChunkGm, partialBase, M, N, tm, tn, mTiles, nTiles, numKL1, W, blkNum,
                colMajor, sc, needScaleC, true, splitTiles[spIdx], strip - spIdx * subPerTile, subPerTile, (strip + 1u < sEnd));
        }
    }
}

}  // namespace sgemm_v10

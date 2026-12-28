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

static __aicore__ __attribute__((always_inline)) inline void SplitFlat1DLoop(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint64_t elemStart, uint64_t elemEnd, float scale, bool needScale)
{
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x16C00u)};
    __ubuf__ float* ubY[2] = {reinterpret_cast<__ubuf__ float*>(0x07900u), reinterpret_cast<__ubuf__ float*>(0x1E500u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x0F200u), reinterpret_cast<__ubuf__ half*>(0x25E00u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x12F00u), reinterpret_cast<__ubuf__ half*>(0x29B00u)};
    constexpr uint64_t CHUNK = 7680ULL;
    uint64_t rem = elemEnd - elemStart;
    uint32_t numChunks = static_cast<uint32_t>((rem + CHUNK - 1ULL) / CHUNK);
    Load1DContigToUb(ubX[0], srcGm + elemStart, static_cast<uint32_t>((rem < CHUNK) ? rem : CHUNK));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t c = 0u; c < numChunks; ++c) {
        uint32_t s = c & 1u, ns = s ^ 1u;
        event_t evCur = s ? EVENT_ID1 : EVENT_ID0, evNxt = ns ? EVENT_ID1 : EVENT_ID0;
        if (c + 1u < numChunks) {
            if (c >= 1u) {
                wait_flag(PIPE_V, PIPE_MTE2, evNxt);
            }
            uint64_t offN = elemStart + static_cast<uint64_t>(c + 1u) * CHUNK;
            Load1DContigToUb(ubX[ns], srcGm + offN, static_cast<uint32_t>((elemEnd - offN < CHUNK) ? (elemEnd - offN) : CHUNK));
            set_flag(PIPE_MTE2, PIPE_V, evNxt);
        }
        if (c >= 2u) {
            wait_flag(PIPE_MTE3, PIPE_V, evCur);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint64_t off = elemStart + static_cast<uint64_t>(c) * CHUNK;
        uint32_t cnt = static_cast<uint32_t>((elemEnd - off < CHUNK) ? (elemEnd - off) : CHUNK);
        DekkerEmitDbSlotToGm(
            ubX[s], ubY[s], ubH[s], ubL[s], dstHiGm + off, dstLoGm + off,
            static_cast<uint8_t>(Align64(cnt) >> 6), static_cast<uint16_t>((cnt + 15u) >> 4),
            scale, needScale, evCur, s ? EVENT_ID3 : EVENT_ID2, (c + 2u < numChunks));
    }
}

__aicore__ __attribute__((always_inline)) inline void SplitFlat1D(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint64_t totalElems, float scale, bool needScale, uint32_t workerId, uint32_t numWorkers)
{
    uint64_t totalLines = (totalElems + 255ULL) >> 8;
    uint64_t lStart = (totalLines * workerId) / numWorkers;
    uint64_t lEnd = (totalLines * (workerId + 1u)) / numWorkers;
    if (lStart >= lEnd) {
        return;
    }
    uint64_t elemStart = lStart << 8;
    uint64_t elemEnd = ((lEnd << 8) > totalElems) ? totalElems : (lEnd << 8);
    SplitFlat1DLoop(srcGm, dstHiGm, dstLoGm, elemStart, elemEnd, scale, needScale);
}

static __aicore__ __attribute__((always_inline)) inline void SplitPad16Chunk(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    __ubuf__ float* ubRaw, __ubuf__ float* ubX, __ubuf__ float* ubY,
    __ubuf__ half* ubH, __ubuf__ half* ubL, __ubuf__ uint32_t* ubOff,
    uint32_t srcBaseAddr, uint32_t flat, uint32_t b, uint32_t r0, uint32_t rc,
    uint32_t rows, uint32_t cols, uint64_t srcBatchElems, float scale, bool needScale)
{
    uint32_t totElems = rc * 16u;
    uint32_t validR = (r0 < rows) ? ((rows - r0 < rc) ? (rows - r0) : rc) : 0u;
    if (validR > 0u) {
        __gm__ const float* sPtr = srcGm + static_cast<uint64_t>(b) * srcBatchElems + static_cast<uint64_t>(r0) * cols;
        copy_gm_to_ubuf_align_b32(ubRaw, const_cast<__gm__ float*>(sPtr), 0, 1, validR * cols * 4u, 0, 0, 0, 0);
        SyncMte2ToV(EVENT_ID0);
        vgather(
            reinterpret_cast<__ubuf__ uint32_t*>(ubX), ubOff, srcBaseAddr, 8,
            static_cast<uint8_t>(Align64(validR * 16u) >> 6));
        pipe_barrier(PIPE_V);
        if (validR < rc) {
            ZeroGatherTailInUb(ubX, validR * 16u, totElems);
        }
    } else {
        vector_dup(ubX, 0.0f, static_cast<uint8_t>(Align64(totElems) >> 6), 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    DekkerSplitF16InUb(ubH, ubL, ubX, ubY, Align64(totElems), scale, needScale);
    SyncVToMte3(EVENT_ID0);
    uint64_t dOff = static_cast<uint64_t>(flat) * 16ULL;
    uint16_t outBlks = static_cast<uint16_t>(totElems >> 4);
    copy_ubuf_to_gm(dstHiGm + dOff, ubH, 0, 1, outBlks, 0, 0);
    copy_ubuf_to_gm(dstLoGm + dOff, ubL, 0, 1, outBlks, 0, 0);
}

static __aicore__ __attribute__((noinline)) void SplitSlicePad16(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint32_t cb, uint32_t rows, uint32_t cols, uint32_t rowsPad,
    uint64_t srcBatchElems, float scale, bool needScale, uint32_t workerId, uint32_t numWorkers)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        uint32_t totalRows = cb * rowsPad;
        uint32_t rStart = (totalRows * workerId) / numWorkers;
        uint32_t rEnd = (totalRows * (workerId + 1u)) / numWorkers;
        if (rStart >= rEnd) {
            return;
        }
        __ubuf__ float* ubZero = reinterpret_cast<__ubuf__ float*>(0x00000u);
        __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(0x00100u);
        __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x02200u);
        __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x04300u);
        __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(0x06400u);
        __ubuf__ half* ubL = reinterpret_cast<__ubuf__ half*>(0x07500u);
        __ubuf__ uint32_t* ubOff = reinterpret_cast<__ubuf__ uint32_t*>(0x08600u);
        __ubuf__ int32_t* ubStep = reinterpret_cast<__ubuf__ int32_t*>(0x0A700u);
        BuildPad16GatherTable(ubZero, ubOff, ubStep, cols, 256u);
        uint32_t srcBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ubZero));
        for (uint32_t flat = rStart; flat < rEnd;) {
            uint32_t b = 0u;
            uint32_t r0 = 0u;
            uint32_t rc = 0u;
            CalcChunk2D(flat, rEnd, rowsPad, 128u, b, r0, rc);
            SplitPad16Chunk(
                srcGm, dstHiGm, dstLoGm, ubRaw, ubX, ubY, ubH, ubL, ubOff,
                srcBaseAddr, flat, b, r0, rc, rows, cols, srcBatchElems, scale, needScale);
            flat += rc;
            if (flat < rEnd) {
                SyncMte3ToMte2AndV(EVENT_ID0);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void SplitPadBatch2DLoop(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint32_t rStart, uint32_t rEnd, uint32_t rows, uint32_t cols,
    uint32_t rowsPad, uint32_t colsPad, float scale, bool needScale)
{
    __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
    __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x08100u);
    __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(0x10200u);
    __ubuf__ half* ubL = reinterpret_cast<__ubuf__ half*>(0x14300u);
    uint32_t maxR = (8192u / colsPad) > 0u ? (8192u / colsPad) : 1u;
    for (uint32_t flat = rStart; flat < rEnd;) {
        uint32_t b = 0u, r0 = 0u, rc = 0u;
        CalcChunk2D(flat, rEnd, rowsPad, maxR, b, r0, rc);
        uint32_t totElems = rc * colsPad;
        uint32_t validR = (r0 < rows) ? ((rows - r0 < rc) ? (rows - r0) : rc) : 0u;
        Load2DPaddedToUb(ubX, srcGm + (static_cast<uint64_t>(b) * rows + r0) * cols, validR, cols, cols, rc, colsPad);
        SyncMte2ToV(EVENT_ID0);
        DekkerSplitF16InUb(ubH, ubL, ubX, ubY, Align64(totElems), scale, needScale);
        SyncVToMte3(EVENT_ID0);
        uint64_t dOff = static_cast<uint64_t>(flat) * colsPad;
        uint16_t outBlks = static_cast<uint16_t>(totElems >> 4);
        copy_ubuf_to_gm(dstHiGm + dOff, ubH, 0, 1, outBlks, 0, 0);
        copy_ubuf_to_gm(dstLoGm + dOff, ubL, 0, 1, outBlks, 0, 0);
        flat += rc;
        if (flat < rEnd) {
            SyncMte3ToMte2AndV(EVENT_ID0);
        }
    }
}

static __aicore__ __attribute__((noinline)) void SplitPadBatch2D(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint32_t cb, uint32_t rows, uint32_t cols, uint32_t rowsPad, uint32_t colsPad,
    float scale, bool needScale, uint32_t workerId, uint32_t numWorkers)
{
    if ASCEND_IS_AIV {
        if (cols < 16u && colsPad == 16u) {
            SplitSlicePad16(
                srcGm, dstHiGm, dstLoGm, cb, rows, cols, rowsPad,
                static_cast<uint64_t>(rows) * cols, scale, needScale, workerId, numWorkers);
            return;
        }
        ResetMaskNormFull();
        uint32_t totalRows = cb * rowsPad;
        uint32_t rStart = (totalRows * workerId) / numWorkers;
        uint32_t rEnd = (totalRows * (workerId + 1u)) / numWorkers;
        if (rStart < rEnd) {
            SplitPadBatch2DLoop(srcGm, dstHiGm, dstLoGm, rStart, rEnd, rows, cols, rowsPad, colsPad, scale, needScale);
        }
    }
}

static __aicore__ __attribute__((noinline)) void SplitStrided2D(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint32_t rows, uint32_t cols, uint32_t rowsPad, uint32_t ldGm,
    float scale, bool needScale, uint32_t workerId, uint32_t numWorkers)
{
    if ASCEND_IS_AIV {
        const uint32_t safeWorkers = (numWorkers > 0u) ? numWorkers : 1u;
        ResetMaskNormFull();
        uint32_t rStart = (rowsPad * workerId) / safeWorkers;
        uint32_t rEnd = (rowsPad * (workerId + 1u)) / safeWorkers;
        if (rStart >= rEnd) {
            return;
        }
        __ubuf__ float* ubX = reinterpret_cast<__ubuf__ float*>(0x00000u);
        __ubuf__ float* ubY = reinterpret_cast<__ubuf__ float*>(0x08100u);
        __ubuf__ half* ubH = reinterpret_cast<__ubuf__ half*>(0x10200u);
        __ubuf__ half* ubL = reinterpret_cast<__ubuf__ half*>(0x14300u);
        uint32_t colsA16 = Align16(cols);
        const uint32_t safeColsA16 = (colsA16 > 0u) ? colsA16 : 16u;
        uint32_t maxR = (8192u / safeColsA16) > 0u ? (8192u / safeColsA16) : 1u;
        for (uint32_t r = rStart; r < rEnd; r += maxR) {
            uint32_t rc = (rEnd - r < maxR) ? (rEnd - r) : maxR;
            uint32_t totElems = rc * colsA16;
            uint32_t validR = (r < rows) ? ((rows - r < rc) ? (rows - r) : rc) : 0u;
            Load2DPaddedToUb(ubX, srcGm + static_cast<uint64_t>(r) * ldGm, validR, cols, ldGm, rc, colsA16);
            SyncMte2ToV(EVENT_ID0);
            DekkerSplitF16InUb(ubH, ubL, ubX, ubY, Align64(totElems), scale, needScale);
            SyncVToMte3(EVENT_ID0);
            uint64_t dOff = static_cast<uint64_t>(r) * colsA16;
            copy_ubuf_to_gm(dstHiGm + dOff, ubH, 0, 1, static_cast<uint16_t>(totElems >> 4), 0, 0);
            copy_ubuf_to_gm(dstLoGm + dOff, ubL, 0, 1, static_cast<uint16_t>(totElems >> 4), 0, 0);
            if (r + rc < rEnd) {
                SyncMte3ToMte2AndV(EVENT_ID0);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t LoadSlice2DChunkToUb(
    __ubuf__ float* dstUb, __gm__ const float* srcGm, uint32_t flat, uint32_t rEnd,
    uint32_t rows, uint32_t cols, uint32_t rowsPad, uint32_t colsPad,
    uint32_t ldGm, uint64_t srcBatchElems, uint32_t maxR, event_t ev)
{
    uint32_t b = 0u, r0 = 0u, rc = 0u;
    CalcChunk2D(flat, rEnd, rowsPad, maxR, b, r0, rc);
    uint32_t validR = (r0 < rows) ? ((rows - r0 < rc) ? (rows - r0) : rc) : 0u;
    Load2DPaddedToUb(
        dstUb, srcGm + static_cast<uint64_t>(b) * srcBatchElems + static_cast<uint64_t>(r0) * ldGm,
        validR, cols, ldGm, rc, colsPad);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    return rc;
}

static __aicore__ __attribute__((always_inline)) inline void SplitSlice2DLoop(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint32_t rStart, uint32_t rEnd, uint32_t rows, uint32_t cols,
    uint32_t rowsPad, uint32_t colsPad, uint32_t ldGm, uint64_t srcBatchElems,
    float scale, bool needScale)
{
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x16C00u)};
    __ubuf__ float* ubY[2] = {reinterpret_cast<__ubuf__ float*>(0x07900u), reinterpret_cast<__ubuf__ float*>(0x1E500u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x0F200u), reinterpret_cast<__ubuf__ half*>(0x25E00u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x12F00u), reinterpret_cast<__ubuf__ half*>(0x29B00u)};
    uint32_t maxR = (7680u / colsPad) > 0u ? (7680u / colsPad) : 1u;
    uint32_t rc = LoadSlice2DChunkToUb(
        ubX[0], srcGm, rStart, rEnd, rows, cols, rowsPad, colsPad, ldGm, srcBatchElems, maxR, EVENT_ID0);
    uint32_t curFlat = rStart;
    for (uint32_t cIdx = 0u; curFlat < rEnd; ++cIdx) {
        uint32_t nxtFlat = curFlat + rc;
        uint32_t s = cIdx & 1u, ns = s ^ 1u;
        event_t evCur = s ? EVENT_ID1 : EVENT_ID0, evNxt = ns ? EVENT_ID1 : EVENT_ID0;
        uint32_t rcN = 0u;
        if (nxtFlat < rEnd) {
            if (cIdx >= 1u) {
                wait_flag(PIPE_V, PIPE_MTE2, evNxt);
            }
            rcN = LoadSlice2DChunkToUb(
                ubX[ns], srcGm, nxtFlat, rEnd, rows, cols, rowsPad, colsPad, ldGm, srcBatchElems, maxR, evNxt);
        }
        if (cIdx >= 2u) {
            wait_flag(PIPE_MTE3, PIPE_V, evCur);
        }
        wait_flag(PIPE_MTE2, PIPE_V, evCur);
        uint32_t tot = rc * colsPad;
        uint64_t dOff = static_cast<uint64_t>(curFlat) * colsPad;
        DekkerEmitDbSlotToGm(
            ubX[s], ubY[s], ubH[s], ubL[s], dstHiGm + dOff, dstLoGm + dOff,
            static_cast<uint8_t>(Align64(tot) >> 6), static_cast<uint16_t>((tot + 15u) >> 4),
            scale, needScale, evCur, s ? EVENT_ID3 : EVENT_ID2, (nxtFlat + rcN < rEnd));
        curFlat = nxtFlat;
        rc = rcN;
    }
}

static __aicore__ __attribute__((noinline)) void SplitSlice2D(
    __gm__ const float* srcGm, __gm__ half* dstHiGm, __gm__ half* dstLoGm,
    uint32_t cb, uint32_t rows, uint32_t cols, uint32_t rowsPad, uint32_t colsPad,
    uint32_t ldGm, uint64_t srcBatchElems, float scale, bool needScale,
    uint32_t workerId, uint32_t numWorkers)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        if (rows == rowsPad && cols == colsPad && cols == ldGm &&
            (cb == 1u || static_cast<uint64_t>(rows) * cols == srcBatchElems)) {
            SplitFlat1D(
                srcGm, dstHiGm, dstLoGm, static_cast<uint64_t>(cb) * rows * cols,
                scale, needScale, workerId, numWorkers);
            return;
        }
        if (cols < 16u && colsPad == 16u && ldGm == cols) {
            SplitSlicePad16(
                srcGm, dstHiGm, dstLoGm, cb, rows, cols, rowsPad, srcBatchElems,
                scale, needScale, workerId, numWorkers);
            return;
        }
        uint32_t totalRows = cb * rowsPad;
        uint32_t rStart = (totalRows * workerId) / numWorkers;
        uint32_t rEnd = (totalRows * (workerId + 1u)) / numWorkers;
        if (rStart < rEnd) {
            SplitSlice2DLoop(
                srcGm, dstHiGm, dstLoGm, rStart, rEnd, rows, cols, rowsPad, colsPad,
                ldGm, srcBatchElems, scale, needScale);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void DrainDbSplitEvents(const bool xB[2], const bool lB[2])
{
    if (xB[0]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    if (xB[1]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    if (lB[0]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    if (lB[1]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

static __aicore__ __attribute__((always_inline)) inline void Split2DDBFastStep(
    const __gm__ float* src, __gm__ half* dstH, __gm__ half* dstL,
    uint32_t cur, uint32_t rows, uint32_t maxR, uint32_t cols, uint32_t ld,
    float scaleVal, bool needScale, uint32_t idx, bool xB[2], bool lB[2])
{
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x16C00u)};
    __ubuf__ float* ubY[2] = {reinterpret_cast<__ubuf__ float*>(0x07900u), reinterpret_cast<__ubuf__ float*>(0x1E500u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x0F200u), reinterpret_cast<__ubuf__ half*>(0x25E00u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x12F00u), reinterpret_cast<__ubuf__ half*>(0x29B00u)};
    uint32_t rc = (rows - cur < maxR) ? (rows - cur) : maxR;
    uint32_t nxt = cur + rc;
    uint32_t s = idx & 1u, ns = s ^ 1u;
    event_t ec = s ? EVENT_ID1 : EVENT_ID0, en = ns ? EVENT_ID1 : EVENT_ID0;
    if (nxt < rows) {
        if (xB[ns]) { wait_flag(PIPE_V, PIPE_MTE2, en); xB[ns] = false; }
        CopyRectGmToUb(ubX[ns], src + static_cast<uint64_t>(nxt) * ld, (rows - nxt < maxR) ? (rows - nxt) : maxR, cols, ld);
        set_flag(PIPE_MTE2, PIPE_V, en);
    }
    if (lB[s]) { wait_flag(PIPE_MTE3, PIPE_V, ec); lB[s] = false; }
    wait_flag(PIPE_MTE2, PIPE_V, ec);
    uint32_t tot = rc * cols;
    uint64_t dO = static_cast<uint64_t>(cur) * cols;
    DekkerEmitDbSlotToGm(
        ubX[s], ubY[s], ubH[s], ubL[s], dstH + dO, dstL + dO,
        static_cast<uint8_t>((tot + 63u) >> 6), static_cast<uint16_t>(tot >> 4),
        scaleVal, needScale, ec, s ? EVENT_ID3 : EVENT_ID2, (nxt < rows));
    xB[s] = (nxt < rows);
    lB[s] = (nxt < rows);
}

static __aicore__ __attribute__((always_inline)) inline void Split2DDBFast(
    const __gm__ float* src, __gm__ half* dstH, __gm__ half* dstL,
    uint32_t rows, uint32_t cols, uint32_t ld, float scaleVal, bool needScale)
{
    if (rows == 0u || cols == 0u) {
        return;
    }
    uint32_t maxR = (7680u / cols) > 0u ? (7680u / cols) : 1u;
    if ((cols & 63u) != 0u && maxR >= 4u) {
        maxR &= ~3u;
    }
    CopyRectGmToUb(reinterpret_cast<__ubuf__ float*>(0x00000u), src, (rows < maxR) ? rows : maxR, cols, ld);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    bool xB[2] = {false, false};
    bool lB[2] = {false, false};
    uint32_t idx = 0u;
    for (uint32_t cur = 0u; cur < rows; cur += maxR, ++idx) {
        Split2DDBFastStep(src, dstH, dstL, cur, rows, maxR, cols, ld, scaleVal, needScale, idx, xB, lB);
    }
    DrainDbSplitEvents(xB, lB);
}

static __aicore__ __attribute__((always_inline)) inline void SplitASlicesContig(
    const __gm__ float* aB, __gm__ uint8_t* wABase, uint32_t r0, uint32_t rc, uint32_t K,
    uint64_t aP, uint32_t sBeg, uint32_t sEnd, float sa, bool needSA)
{
    for (uint32_t s = sBeg; s < sEnd; ++s) {
        __gm__ uint8_t* pa = wABase + static_cast<uint64_t>(s) * 2ULL * aP;
        Split2DDBFast(
            aB + static_cast<uint64_t>(r0) * K + (s << 7),
            reinterpret_cast<__gm__ half*>(pa) + static_cast<uint64_t>(r0) * 128u,
            reinterpret_cast<__gm__ half*>(pa + aP) + static_cast<uint64_t>(r0) * 128u,
            rc, 128u, K, sa, needSA);
        if (s + 1u < sEnd) {
            SyncMte3ToMte2AndV(EVENT_ID6);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void SplitASlicesContigDBLoop(
    const __gm__ float* aB, __gm__ uint8_t* wABase, uint32_t r0, uint32_t rc, uint32_t K,
    uint64_t aP, uint32_t sBeg, uint32_t nR, uint32_t maxR, uint32_t nTasks, float sa, bool needSA)
{
    __ubuf__ float* ubX[2] = {reinterpret_cast<__ubuf__ float*>(0x00000u), reinterpret_cast<__ubuf__ float*>(0x16C00u)};
    __ubuf__ float* ubY[2] = {reinterpret_cast<__ubuf__ float*>(0x07900u), reinterpret_cast<__ubuf__ float*>(0x1E500u)};
    __ubuf__ half* ubH[2] = {reinterpret_cast<__ubuf__ half*>(0x0F200u), reinterpret_cast<__ubuf__ half*>(0x25E00u)};
    __ubuf__ half* ubL[2] = {reinterpret_cast<__ubuf__ half*>(0x12F00u), reinterpret_cast<__ubuf__ half*>(0x29B00u)};
    uint16_t sGap = static_cast<uint16_t>((K - 128u) >> 3);
    copy_gm_to_ubuf(
        ubX[0], const_cast<__gm__ float*>(aB + static_cast<uint64_t>(r0) * K + (sBeg << 7)),
        0, static_cast<uint16_t>((rc < maxR) ? rc : maxR), 16u, sGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t tIdx = 0u; tIdx < nTasks; ++tIdx) {
        uint32_t s = tIdx & 1u, ns = s ^ 1u;
        event_t ec = s ? EVENT_ID1 : EVENT_ID0, en = ns ? EVENT_ID1 : EVENT_ID0;
        if (tIdx + 1u < nTasks) {
            if (tIdx >= 1u) {
                wait_flag(PIPE_V, PIPE_MTE2, en);
            }
            uint32_t nt = tIdx + 1u;
            uint32_t slN = sBeg + nt / nR;
            uint32_t rOffN = (nt - (slN - sBeg) * nR) * maxR;
            copy_gm_to_ubuf(
                ubX[ns], const_cast<__gm__ float*>(aB + static_cast<uint64_t>(r0 + rOffN) * K + (slN << 7)),
                0, static_cast<uint16_t>((rc - rOffN < maxR) ? (rc - rOffN) : maxR), 16u, sGap, 0);
            set_flag(PIPE_MTE2, PIPE_V, en);
        }
        if (tIdx >= 2u) {
            wait_flag(PIPE_MTE3, PIPE_V, ec);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ec);
        uint32_t sl = sBeg + tIdx / nR;
        uint32_t rOff = (tIdx - (sl - sBeg) * nR) * maxR;
        uint32_t tot = ((rc - rOff < maxR) ? (rc - rOff) : maxR) * 128u;
        __gm__ uint8_t* pa = wABase + static_cast<uint64_t>(sl) * 2ULL * aP;
        uint64_t dOff = static_cast<uint64_t>(r0 + rOff) * 128u;
        DekkerEmitDbSlotToGm(
            ubX[s], ubY[s], ubH[s], ubL[s],
            reinterpret_cast<__gm__ half*>(pa) + dOff, reinterpret_cast<__gm__ half*>(pa + aP) + dOff,
            static_cast<uint8_t>(tot >> 6), static_cast<uint16_t>(tot >> 4),
            sa, needSA, ec, s ? EVENT_ID3 : EVENT_ID2, (tIdx + 2u < nTasks));
    }
}

static __aicore__ __attribute__((always_inline)) inline void SplitASlicesContigDB(
    const __gm__ float* aB, __gm__ uint8_t* wABase, uint32_t r0, uint32_t rc, uint32_t K,
    uint64_t aP, uint32_t sBeg, uint32_t sEnd, float sa, bool needSA)
{
    if (rc == 0u || sBeg >= sEnd) {
        return;
    }
    uint32_t nSl = sEnd - sBeg;
    uint32_t maxR = (nSl == 1u && rc >= 8u) ? ((rc >> 1) & ~3u) : 56u;
    if (maxR > 56u) {
        maxR = 56u;
    }
    if (maxR < 4u) {
        maxR = 4u;
    }
    uint32_t nR = (rc + maxR - 1u) / maxR;
    uint32_t nTasks = nSl * nR;
    if (nTasks == 1u) {
        SplitASlicesContig(aB, wABase, r0, rc, K, aP, sBeg, sEnd, sa, needSA);
        return;
    }
    SplitASlicesContigDBLoop(aB, wABase, r0, rc, K, aP, sBeg, nR, maxR, nTasks, sa, needSA);
}

}  // namespace sgemm_v10

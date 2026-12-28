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

#include "body_slice_extract_gen_pad_impl.h"
#include "body_slice_extract_m4.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void RunGenBatchAllOob(
    __gm__ uint8_t* dstBatch, uint64_t batchBytes, uint32_t elemBytes, uint32_t padWord, uint32_t id, uint32_t cores)
{
    uint64_t bStart = 0ULL, bEnd = 0ULL;
    if (!SplitChunks512(batchBytes, id, cores, bStart, bEnd)) {
        return;
    }
    uint64_t myLen = bEnd - bStart;
    uint32_t fillLen = (myLen < 90112ULL) ? Align32(static_cast<uint32_t>(myLen)) : 90112u;
    FillUbPadExact(0u, fillLen, padWord);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    uint64_t off = 0ULL;
    while (off < myLen) {
        uint32_t n = (myLen - off < 90112ULL) ? static_cast<uint32_t>(myLen - off) : 90112u;
        CopyUbToGm1D(dstBatch + bStart + off, 0u, n, elemBytes);
        off += n;
    }
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void RunGenBatchContig1D(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay,
    uint64_t batchBytes, uint32_t elemBytes, uint32_t id, uint32_t cores)
{
    uint64_t bStart = 0ULL, bEnd = 0ULL;
    if (!SplitChunks512(batchBytes, id, cores, bStart, bEnd)) {
        return;
    }
    uint64_t srcBaseOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ax.start, ay.start, 0) * elemBytes;
    InitMte23Flags();
    uint32_t slot = 0u;
    CopyRangePingPong(dstBatch + bStart, xGm + srcBaseOff + bStart, bEnd - bStart, elemBytes, 90112u, slot);
    DrainMte23Flags();
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void RunGenBatchPlaneChunks(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay,
    uint32_t rowBytes, uint32_t elemBytes, uint32_t id, uint32_t cores)
{
    uint64_t planeBytes = static_cast<uint64_t>(p.S1) * rowBytes;
    uint64_t chunksPerPlane = (planeBytes + 90111ULL) / 90112ULL;
    uint64_t totalTasks = static_cast<uint64_t>(p.S0) * chunksPerPlane;
    uint64_t tPer = totalTasks / cores, tRem = totalTasks % cores;
    uint64_t tStart = static_cast<uint64_t>(id) * tPer + (id < tRem ? id : tRem);
    uint64_t tCnt = tPer + (id < tRem ? 1ULL : 0ULL);
    if (tCnt == 0ULL) {
        return;
    }
    InitMte23Flags();
    uint32_t slot = 0u;
    uint32_t x0 = static_cast<uint32_t>(tStart / chunksPerPlane);
    uint64_t ch = tStart % chunksPerPlane;
    for (uint64_t ti = 0ULL; ti < tCnt; ++ti) {
        uint64_t off = ch * 90112ULL;
        uint32_t len = (planeBytes - off < 90112ULL) ? static_cast<uint32_t>(planeBytes - off) : 90112u;
        int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
        uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, ay.start, 0) * elemBytes + off;
        uint64_t dOff = static_cast<uint64_t>(x0) * planeBytes + off;
        uint32_t ubOff = (slot == 0u) ? 0u : 92160u;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        CopyGmToUb1D(ubOff, xGm + sOff, len, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        CopyUbToGm1D(dstBatch + dOff, ubOff, len, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        ++ch;
        if (ch == chunksPerPlane) {
            ch = 0ULL;
            ++x0;
        }
    }
    DrainMte23Flags();
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline bool CanGenBatchSinglePlaneVor(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, const MainPlan& p,
    const Axis32& ay, const Axis32& az, uint32_t elemBytes, uint32_t rowBytes, uint64_t planeOutBytes)
{
    uint32_t srcRowB = p.D2 * elemBytes, planeInFullB = p.S1 * srcRowB;
    uint64_t alBits = reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(dstBatch) |
                      static_cast<uint64_t>(srcRowB) | (static_cast<uint64_t>(az.start) * elemBytes);
    bool shapeOk = (az.step == 1) && (ay.step == 1) && (p.S1 > 1u) && (p.S1 <= 255u) &&
                   (p.D2 <= 2u * p.S2) && (p.D2 <= 256u);
    return shapeOk && ((rowBytes & 31u) == 0u) && (rowBytes <= 256u) && ((alBits & 31ULL) == 0ULL) &&
           (planeInFullB <= 55296u) && (planeOutBytes <= 32768ULL) && ((srcRowB >> 5) <= 255u);
}

static __aicore__ __attribute__((always_inline)) inline void RunGenSinglePlaneVorLoop(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t xStart, uint32_t xCnt,
    uint64_t planeOutBytes, int64_t curOff, int64_t xStrideB,
    uint16_t spanBlk, uint16_t outBlk, uint8_t s1Rep, uint8_t dstRepBlk, uint8_t srcRepBlk)
{
    constexpr uint32_t UB_VIN0 = 0u, UB_VOUT0 = 63488u, UB_VIN1 = 96256u, UB_VOUT1 = 159744u;
    InitV23Flags();
    uint32_t slot = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < xCnt; ++k) {
        uint32_t uIn = (slot == 0u) ? UB_VIN0 : UB_VIN1, uOut = (slot == 0u) ? UB_VOUT0 : UB_VOUT1;
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(uIn), const_cast<__gm__ uint8_t*>(xGm + curOff), 0, 1, spanBlk, 0, 0);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, slot);
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(uOut), reinterpret_cast<__ubuf__ uint16_t*>(uIn),
            reinterpret_cast<__ubuf__ uint16_t*>(uIn), s1Rep, 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
        copy_ubuf_to_gm(dstBatch + static_cast<uint64_t>(xStart + k) * planeOutBytes, reinterpret_cast<__ubuf__ uint8_t*>(uOut), 0, 1, outBlk, 0, 0);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
        curOff += xStrideB;
        slot ^= 1u;
    }
    set_vector_mask(~0ULL, ~0ULL);
    DrainV23Flags();
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline bool TryRunGenBatchSinglePlaneVor(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t rowBytes, uint64_t planeOutBytes, uint32_t id, uint32_t cores)
{
    if (!CanGenBatchSinglePlaneVor(xGm, dstBatch, p, ay, az, elemBytes, rowBytes, planeOutBytes)) {
        return false;
    }
    uint32_t pPer = p.S0 / cores, pRem = p.S0 % cores;
    uint32_t xStart = id * pPer + (id < pRem ? id : pRem);
    uint32_t xCnt = pPer + (id < pRem ? 1u : 0u);
    if (xCnt == 0u) {
        return true;
    }
    uint64_t vorHi = 0ULL, vorLo = ~0ULL;
    ComputeVorMask16(rowBytes, vorHi, vorLo);
    set_mask_norm();
    set_vector_mask(vorHi, vorLo);
    uint32_t srcRowB = p.D2 * elemBytes;
    uint16_t spanBlk = static_cast<uint16_t>((((p.S1 - 1u) * p.D2 + p.S2) * elemBytes) >> 5);
    int64_t xStrideB = static_cast<int64_t>(ax.step) * p.D1 * p.D2 * elemBytes;
    int64_t curOff = static_cast<int64_t>(SrcElemOff4(p.D0, p.D1, p.D2, b, ax.start + static_cast<int32_t>(xStart) * ax.step, ay.start, az.start) * elemBytes);
    RunGenSinglePlaneVorLoop(xGm, dstBatch, xStart, xCnt, planeOutBytes, curOff, xStrideB, spanBlk,
                             static_cast<uint16_t>(planeOutBytes >> 5), static_cast<uint8_t>(p.S1),
                             static_cast<uint8_t>(rowBytes >> 5), static_cast<uint8_t>(srcRowB >> 5));
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void StoreGen2DSlot(
    __gm__ uint8_t* dstPtr, uint32_t ubBase, uint32_t rows, uint32_t totalBytes,
    uint32_t rowBytes, uint32_t elemBytes, bool fastAligned)
{
    if (fastAligned) {
        copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(ubBase),
                        0, 1, static_cast<uint16_t>(totalBytes >> 5), 0, 0);
    } else if ((rowBytes & 31u) == 0u) {
        CopyUbToGm1D(dstPtr, ubBase, totalBytes, elemBytes);
    } else {
        CopyUbToGmAlign2D(dstPtr, ubBase, static_cast<uint16_t>(rows), rowBytes, 0u, elemBytes);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunGenBatch2DPlanes(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t rowBytes, uint64_t planeUbBytes, uint64_t planeOutBytes,
    uint64_t srcGapBytes, bool fastAligned, uint32_t id, uint32_t cores)
{
    constexpr uint32_t SLOT_BYTES = 81920u, UB_S0 = 0u, UB_S1 = 86016u;
    uint32_t planesPerSlot = static_cast<uint32_t>(SLOT_BYTES / planeUbBytes);
    planesPerSlot = (planesPerSlot > p.S0) ? p.S0 : planesPerSlot;
    if (!fastAligned && (static_cast<uint64_t>(planesPerSlot) * p.S1 > 4095ULL)) {
        planesPerSlot = 4095u / p.S1;
        planesPerSlot = (planesPerSlot == 0u) ? 1u : planesPerSlot;
    }
    uint32_t pPer = p.S0 / cores, pRem = p.S0 % cores;
    uint32_t xCur = id * pPer + (id < pRem ? id : pRem);
    uint32_t xEnd = xCur + pPer + (id < pRem ? 1u : 0u);
    uint16_t lenBlk = static_cast<uint16_t>(rowBytes >> 5), gapBlk = static_cast<uint16_t>(srcGapBytes >> 5);
    uint32_t slot = 0u;
    while (xCur < xEnd) {
        uint32_t batchX = (xEnd - xCur < planesPerSlot) ? (xEnd - xCur) : planesPerSlot;
        uint32_t ubBase = (slot == 0u) ? UB_S0 : UB_S1;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        for (uint32_t k = 0u; k < batchX; ++k) {
            int32_t ix = ax.start + static_cast<int32_t>(xCur + k) * ax.step;
            uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, ay.start, az.start) * elemBytes;
            uint32_t ubDst = ubBase + k * static_cast<uint32_t>(planeUbBytes);
            if (fastAligned) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubDst), const_cast<__gm__ uint8_t*>(xGm + sOff),
                                0, static_cast<uint16_t>(p.S1), lenBlk, gapBlk, 0);
            } else {
                CopyGmToUbAlign2D(ubDst, xGm + sOff, static_cast<uint16_t>(p.S1), rowBytes, static_cast<uint32_t>(srcGapBytes), elemBytes);
            }
        }
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        StoreGen2DSlot(dstBatch + static_cast<uint64_t>(xCur) * planeOutBytes, ubBase,
                       batchX * p.S1, static_cast<uint32_t>(batchX * planeOutBytes), rowBytes, elemBytes, fastAligned);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        xCur += batchX;
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadGen2DRowsUb(
    __gm__ const uint8_t* srcPtr, uint32_t ubBase, uint32_t rows, uint32_t rowBytes,
    uint16_t lenBlk, uint16_t gapBlk, uint32_t srcGapBytes, uint32_t elemBytes, bool fastAligned)
{
    if (fastAligned) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubBase), const_cast<__gm__ uint8_t*>(srcPtr),
                        0, static_cast<uint16_t>(rows), lenBlk, gapBlk, 0);
    } else {
        CopyGmToUbAlign2D(ubBase, srcPtr, static_cast<uint16_t>(rows), rowBytes, srcGapBytes, elemBytes);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunGenBatch2DTiles(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t rowBytes, uint32_t alignedRow,
    uint64_t srcGapBytes, bool fastAligned, uint32_t id, uint32_t cores)
{
    constexpr uint32_t SLOT_BYTES = 81920u, UB_S0 = 0u, UB_S1 = 86016u;
    uint32_t rowsPerTile = SLOT_BYTES / alignedRow;
    rowsPerTile = (rowsPerTile > 4095u) ? 4095u : rowsPerTile;
    rowsPerTile = (rowsPerTile > p.S1) ? p.S1 : ((rowsPerTile == 0u) ? 1u : rowsPerTile);
    uint32_t yTiles = (p.S1 + rowsPerTile - 1u) / rowsPerTile;
    uint64_t totalTasks = static_cast<uint64_t>(p.S0) * yTiles;
    uint64_t tPer = totalTasks / cores, tRem = totalTasks % cores;
    uint64_t tStart = static_cast<uint64_t>(id) * tPer + (id < tRem ? id : tRem);
    uint64_t tCnt = tPer + (id < tRem ? 1ULL : 0ULL);
    uint32_t x0 = static_cast<uint32_t>(tStart / yTiles), yt = static_cast<uint32_t>(tStart % yTiles);
    uint16_t lenBlk = static_cast<uint16_t>(rowBytes >> 5), gapBlk = static_cast<uint16_t>(srcGapBytes >> 5);
    uint32_t slot = 0u;
    for (uint64_t ti = 0ULL; ti < tCnt; ++ti) {
        uint32_t y0 = yt * rowsPerTile;
        uint32_t curRows = (p.S1 - y0 < rowsPerTile) ? (p.S1 - y0) : rowsPerTile;
        int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
        int32_t iy = ay.start + static_cast<int32_t>(y0) * ay.step;
        uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, iy, az.start) * elemBytes;
        uint64_t dOff = (static_cast<uint64_t>(x0) * p.S1 + y0) * rowBytes;
        uint32_t ubBase = (slot == 0u) ? UB_S0 : UB_S1;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        LoadGen2DRowsUb(xGm + sOff, ubBase, curRows, rowBytes, lenBlk, gapBlk, static_cast<uint32_t>(srcGapBytes), elemBytes, fastAligned);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        StoreGen2DSlot(dstBatch + dOff, ubBase, curRows, curRows * rowBytes, rowBytes, elemBytes, fastAligned);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        if (++yt == yTiles) {
            yt = 0u;
            ++x0;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunGenBatchRowChunks(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t rowBytes, uint32_t id, uint32_t cores)
{
    uint64_t totalRowsB = static_cast<uint64_t>(p.S0) * p.S1;
    uint64_t chunksPerRow = (rowBytes + 90111ULL) / 90112ULL;
    uint64_t totalTasks = totalRowsB * chunksPerRow;
    uint64_t tPer = totalTasks / cores, tRem = totalTasks % cores;
    uint64_t tStart = static_cast<uint64_t>(id) * tPer + (id < tRem ? id : tRem);
    uint64_t tCnt = tPer + (id < tRem ? 1ULL : 0ULL);
    if (tCnt == 0ULL) {
        return;
    }
    InitMte23Flags();
    uint32_t slot = 0u;
    for (uint64_t ti = 0ULL; ti < tCnt; ++ti) {
        uint64_t task = tStart + ti;
        uint64_t ch = task % chunksPerRow, rIdx = task / chunksPerRow;
        uint32_t y0 = static_cast<uint32_t>(rIdx % p.S1), x0 = static_cast<uint32_t>(rIdx / p.S1);
        uint64_t off = ch * 90112ULL;
        uint32_t len = (rowBytes - off < 90112ULL) ? static_cast<uint32_t>(rowBytes - off) : 90112u;
        int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
        int32_t iy = ay.start + static_cast<int32_t>(y0) * ay.step;
        uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, iy, az.start) * elemBytes + off;
        uint32_t ubOff = (slot == 0u) ? 0u : 92160u;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        CopyGmToUb1D(ubOff, xGm + sOff, len, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        CopyUbToGm1D(dstBatch + rIdx * rowBytes + off, ubOff, len, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
    }
    DrainMte23Flags();
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void RunGenBatch2DDispatch(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t rowBytes, uint32_t alignedRow,
    uint64_t planeUbBytes, uint64_t planeOutBytes, uint32_t id, uint32_t cores)
{
    constexpr uint32_t SLOT_BYTES = 81920u;
    uint64_t srcGapBytes = (p.S1 == 1u) ? 0ULL : (static_cast<uint64_t>(p.D2) * static_cast<uint64_t>(ay.step) - p.S2) * elemBytes;
    uint64_t alBits = static_cast<uint64_t>(rowBytes) | srcGapBytes |
                      reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(dstBatch) |
                      (static_cast<uint64_t>(p.D2) * elemBytes) | (static_cast<uint64_t>(az.start) * elemBytes);
    bool fastAligned = ((alBits & 31ULL) == 0ULL) && ((srcGapBytes >> 5) <= 65535ULL);
    if (alignedRow > SLOT_BYTES || srcGapBytes > 0xFFFFFFFFULL) {
        RunGenBatchRowChunks(xGm, dstBatch, b, p, ax, ay, az, elemBytes, rowBytes, id, cores);
        return;
    }
    InitMte23Flags();
    if (planeUbBytes <= SLOT_BYTES && p.S1 <= 4095u) {
        RunGenBatch2DPlanes(xGm, dstBatch, b, p, ax, ay, az, elemBytes, rowBytes, planeUbBytes, planeOutBytes, srcGapBytes, fastAligned, id, cores);
    } else {
        RunGenBatch2DTiles(xGm, dstBatch, b, p, ax, ay, az, elemBytes, rowBytes, alignedRow, srcGapBytes, fastAligned, id, cores);
    }
    DrainMte23Flags();
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline bool IsGenBatchAllInBounds(
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az)
{
    return (ax.lo == 0) && (ax.hi >= static_cast<int32_t>(p.S0)) &&
           (ay.lo == 0) && (ay.hi >= static_cast<int32_t>(p.S1)) &&
           (az.lo == 0) && (az.hi >= static_cast<int32_t>(p.S2));
}

static __aicore__ __attribute__((always_inline)) inline bool TryRunGenBatchFullRow1D(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint64_t batchBytes, uint32_t rowBytes, uint32_t elemBytes, uint32_t id, uint32_t cores)
{
    if (az.step != 1 || az.start != 0 || p.S2 != p.D2 || (p.S1 != 1u && ay.step != 1)) {
        return false;
    }
    if (p.S0 == 1u || (ay.step == 1 && ay.start == 0 && p.S1 == p.D1 && ax.step == 1)) {
        RunGenBatchContig1D(xGm, dstBatch, b, p, ax, ay, batchBytes, elemBytes, id, cores);
    } else {
        RunGenBatchPlaneChunks(xGm, dstBatch, b, p, ax, ay, rowBytes, elemBytes, id, cores);
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void RunGenOneBatch(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, __gm__ const int32_t* stGm, __gm__ const int32_t* stepGm,
    uint32_t b, const MainPlan& p, bool crop, uint32_t elemBytes, uint64_t batchBytes,
    uint32_t rowBytes, uint32_t alignedRow, uint64_t planeUbBytes, uint64_t planeOutBytes, uint32_t id, uint32_t cores)
{
    uint32_t base = b * 3u;
    Axis32 ax = ComputeAxisLeaf32(stGm[base + 0u], static_cast<int32_t>(p.S0), stepGm[base + 0u], p.D0, crop);
    Axis32 ay = ComputeAxisLeaf32(stGm[base + 1u], static_cast<int32_t>(p.S1), stepGm[base + 1u], p.D1, crop);
    Axis32 az = ComputeAxisLeaf32(stGm[base + 2u], static_cast<int32_t>(p.S2), stepGm[base + 2u], p.D2, crop);
    __gm__ uint8_t* dstBatch = yGm + static_cast<uint64_t>(b) * batchBytes;
    if ((ax.lo >= ax.hi) || (ay.lo >= ay.hi) || (az.lo >= az.hi)) {
        RunGenBatchAllOob(dstBatch, batchBytes, elemBytes, p.padWord, id, cores);
        return;
    }
    bool allInBounds = IsGenBatchAllInBounds(p, ax, ay, az);
    if (allInBounds && TryRunGenBatchFullRow1D(xGm, dstBatch, b, p, ax, ay, az, batchBytes, rowBytes, elemBytes, id, cores)) {
        return;
    }
    if (!allInBounds && TryRunGenLargeRowPad(xGm, dstBatch, b, p, ax, ay, az, elemBytes, rowBytes, id, cores)) {
        return;
    }
    if (allInBounds && TryRunGenBatchSinglePlaneVor(xGm, dstBatch, b, p, ax, ay, az, elemBytes, rowBytes, planeOutBytes, id, cores)) {
        return;
    }
    if (allInBounds && az.step == 1 && (p.S1 == 1u || ay.step > 0)) {
        RunGenBatch2DDispatch(xGm, dstBatch, b, p, ax, ay, az, elemBytes, rowBytes, alignedRow, planeUbBytes, planeOutBytes, id, cores);
        return;
    }
    RunBatchM4(xGm, yGm, b, p, ax, ay, az, id, cores);
}

static __aicore__ __attribute__((always_inline)) inline void MainGenImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y, const MainPlan& p)
{
    y = ApplyOutCacheHint(y, p.flags);
    uint32_t id = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t cores = static_cast<uint32_t>(AscendC::GetBlockNum());
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    __gm__ const int32_t* stGm = reinterpret_cast<__gm__ const int32_t*>(starts);
    __gm__ const int32_t* stepGm = reinterpret_cast<__gm__ const int32_t*>(steps);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    uint32_t elemBytes = (p.flags & 2u) ? 2u : 4u;
    bool crop = (p.flags & 1u) != 0u;
    uint64_t batchBytes = static_cast<uint64_t>(p.S0) * p.S1 * p.S2 * elemBytes;
    uint32_t rowBytes = p.S2 * elemBytes, alignedRow = Align32(rowBytes);
    uint64_t planeUbBytes = static_cast<uint64_t>(p.S1) * alignedRow;
    uint64_t planeOutBytes = static_cast<uint64_t>(p.S1) * rowBytes;

    if (!crop && TryRunGenFastSmallPlanePad(xGm, yGm, starts, steps, p, elemBytes, rowBytes, planeOutBytes, id, cores)) {
        return;
    }
    for (uint32_t b = 0u; b < p.B; ++b) {
        if (b > 0u) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        }
        RunGenOneBatch(xGm, yGm, stGm, stepGm, b, p, crop, elemBytes, batchBytes,
                       rowBytes, alignedRow, planeUbBytes, planeOutBytes, id, cores);
    }
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

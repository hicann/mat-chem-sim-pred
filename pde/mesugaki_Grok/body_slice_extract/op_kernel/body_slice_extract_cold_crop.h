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

#include "body_slice_extract_masks.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void CopyCropStridedZChunk(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t elemBytes,
    uint32_t b, int32_t ix, int32_t iy, int32_t iz, int32_t tz,
    uint32_t w, uint64_t dstOff)
{
    constexpr uint32_t UB_OUT = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < w; ++k) {
        uint64_t sIdx = SrcElemOff4(D0, D1, D2, b, ix, iy, iz);
        if (elemBytes == 4u) {
            reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT)[k] =
                reinterpret_cast<__gm__ const uint32_t*>(xGm)[sIdx];
        } else {
            reinterpret_cast<__ubuf__ uint16_t*>(UB_OUT)[k] =
                reinterpret_cast<__gm__ const uint16_t*>(xGm)[sIdx];
        }
        iz += tz;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1D(yGm + dstOff, UB_OUT, w * elemBytes, elemBytes);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void AdvanceCropRowCoords(
    uint32_t S0, uint32_t S1, uint32_t& b, uint32_t& x0, uint32_t& y0)
{
    ++y0;
    if (y0 == S1) {
        y0 = 0u;
        ++x0;
        if (x0 == S0) {
            x0 = 0u;
            ++b;
        }
    }
}

static __attribute__((noinline)) __aicore__ void RunCropStridedRangeUb(
    __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb,
    __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint64_t rStart, uint64_t rCnt, uint32_t b, uint32_t x0, uint32_t y0)
{
    if (rCnt == 0ULL) {
        return;
    }
    uint32_t rowBytes = S2 * elemBytes;
    uint32_t zChunkMax = (elemBytes == 4u) ? 1024u : 2048u;
#pragma clang loop unroll(disable)
    for (uint64_t ri = 0ULL; ri < rCnt; ++ri) {
        uint32_t j = b * 3u;
        int32_t tx = stepUb[j + 0u];
        int32_t ty = stepUb[j + 1u];
        int32_t tz = stepUb[j + 2u];
        int32_t sx = 0;
        int32_t sy = 0;
        int32_t sz = 0;
        CropStart3(stUb[j + 0u], stUb[j + 1u], stUb[j + 2u], tx, ty, tz, D0, D1, D2, sx, sy, sz);
        int32_t ix = sx + static_cast<int32_t>(x0) * tx;
        int32_t iy = sy + static_cast<int32_t>(y0) * ty;
        uint64_t dstOff = (rStart + ri) * rowBytes;
#pragma clang loop unroll(disable)
        for (uint32_t z0 = 0u; z0 < S2; z0 += zChunkMax) {
            uint32_t w = (S2 - z0 < zChunkMax) ? (S2 - z0) : zChunkMax;
            int32_t iz = sz + static_cast<int32_t>(z0) * tz;
            CopyCropStridedZChunk(xGm, yGm, D0, D1, D2, elemBytes, b, ix, iy, iz, tz, w, dstOff + z0 * elemBytes);
        }
        AdvanceCropRowCoords(S0, S1, b, x0, y0);
    }
    pipe_barrier(PIPE_MTE3);
}

static __attribute__((noinline)) __aicore__ void RunCropStridedColdUb(
    __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb,
    __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm,
    uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t id, uint32_t cores)
{
    uint64_t totalRows = static_cast<uint64_t>(B) * S0 * S1;
    uint64_t rPer = totalRows / cores;
    uint64_t rRem = totalRows - rPer * cores;
    uint64_t rStart = static_cast<uint64_t>(id) * rPer + (id < rRem ? id : rRem);
    uint64_t rCnt = rPer + (id < rRem ? 1ULL : 0ULL);
    if (rCnt == 0ULL) {
        return;
    }
    uint64_t planeRows = static_cast<uint64_t>(S0) * S1;
    uint32_t b = static_cast<uint32_t>(rStart / planeRows);
    uint64_t rem = rStart - static_cast<uint64_t>(b) * planeRows;
    uint32_t x0 = static_cast<uint32_t>(rem / S1);
    uint32_t y0 = static_cast<uint32_t>(rem - static_cast<uint64_t>(x0) * S1);
    RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, S2, elemBytes, rStart, rCnt, b, x0, y0);
}

struct BulkShiftedCursor {
    uint32_t b;
    uint32_t x0;
    uint32_t y0;
    uint32_t mis;
    int64_t xStrideB;
    int64_t curPlaneOff;
};

static __aicore__ __attribute__((always_inline)) inline void InitBulkShiftedBatch(
    BulkShiftedCursor& cur, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t elemBytes, uint32_t alignElems, uint32_t xOff)
{
    uint32_t jb = cur.b * 3u;
    int32_t tx = stepUb[jb + 0u];
    int32_t sx = CropStartFast(stUb[jb + 0u], tx, D0);
    int32_t sy = CropStartFast(stUb[jb + 1u], 1, D1);
    int32_t sz = CropStartFast(stUb[jb + 2u], 1, D2);
    cur.mis = static_cast<uint32_t>(sz) & (alignElems - 1u);
    int32_t szAl = sz - static_cast<int32_t>(cur.mis);
    cur.xStrideB = static_cast<int64_t>(tx) * D1 * D2 * elemBytes;
    cur.curPlaneOff = static_cast<int64_t>(
        SrcElemOff4(D0, D1, D2, cur.b, sx + static_cast<int32_t>(xOff) * tx, sy, szAl) * elemBytes);
}

static __aicore__ __attribute__((always_inline)) inline bool AdvanceBulkShiftedPlane(
    BulkShiftedCursor& cur, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0,
    uint32_t elemBytes, uint32_t alignElems, uint32_t slotMis)
{
    cur.y0 = 0u;
    ++cur.x0;
    if (cur.x0 < S0) {
        cur.curPlaneOff += cur.xStrideB;
        return false;
    }
    cur.x0 = 0u;
    ++cur.b;
    if (cur.b < B) {
        InitBulkShiftedBatch(cur, stUb, stepUb, D0, D1, D2, elemBytes, alignElems, 0u);
    }
    return cur.mis != slotMis;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t LoadBulkShiftedSlot(
    BulkShiftedCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1, uint32_t S2,
    uint32_t elemBytes, uint32_t alignElems, uint32_t srcRowBytes,
    uint32_t ubIn, uint32_t left, uint32_t slotMis)
{
    uint32_t loadedRows = 0u;
#pragma clang loop unroll(disable)
    while (left > 0u) {
        uint32_t takeY = (S1 - cur.y0 < left) ? (S1 - cur.y0) : left;
        uint32_t spanAlB = Align32(((takeY - 1u) * D2 + cur.mis + S2) * elemBytes);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                        const_cast<__gm__ uint8_t*>(xGm + cur.curPlaneOff + static_cast<int64_t>(cur.y0) * srcRowBytes),
                        0, 1, static_cast<uint16_t>(spanAlB >> 5), 0, 0);
        ubIn += takeY * srcRowBytes;
        loadedRows += takeY;
        left -= takeY;
        cur.y0 += takeY;
        if (cur.y0 == S1 && AdvanceBulkShiftedPlane(cur, stUb, stepUb, B, D0, D1, D2, S0, elemBytes, alignElems, slotMis)) {
            break;
        }
    }
    return loadedRows;
}

static __aicore__ __attribute__((always_inline)) inline void RunBulkShiftedVredStore(
    __gm__ uint8_t* yGm, uint32_t curSlot, uint32_t prevR, uint32_t prevRows,
    uint32_t D2, uint32_t rowBytes, uint32_t elemBytes,
    uint32_t ubIn, uint32_t ubOut, uint32_t ubMask)
{
    BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, curSlot);
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, curSlot);
    RunVreduceV2Count<false>(ubOut, ubIn, ubMask, static_cast<uint64_t>(prevRows) * D2, elemBytes);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, curSlot);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, curSlot);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, curSlot);
    CopyUbToGm1D(yGm + static_cast<uint64_t>(prevR) * rowBytes, ubOut, prevRows * rowBytes, elemBytes);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, curSlot);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t ComputeBulkShiftedMaxRows(
    uint32_t srcRowBytes, uint32_t rowBytes, uint32_t D2, uint32_t rCnt)
{
    uint32_t rowMaskBytes = D2 >> 3;
    uint32_t maxRows = 55296u / srcRowBytes;
    uint32_t maxOut = 38144u / rowBytes;
    uint32_t maxMask = 5120u / (rowMaskBytes > 0u ? rowMaskBytes : 1u);
    maxRows = (maxOut < maxRows) ? maxOut : maxRows;
    maxRows = (maxMask < maxRows) ? maxMask : maxRows;
    if (rCnt >= 2u && maxRows >= rCnt) {
        maxRows = (rCnt + 1u) >> 1;
    }
    return (maxRows == 0u) ? 1u : maxRows;
}

static __aicore__ __attribute__((always_inline)) inline void RunBulkShiftedSwpLoop(
    BulkShiftedCursor& cur, __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1, uint32_t S2,
    uint32_t elemBytes, uint32_t alignElems, uint32_t srcRowBytes, uint32_t rowBytes, uint32_t maxRows,
    uint32_t rCur, uint32_t rEnd, uint32_t prevR, uint32_t prevRows, uint32_t prevMis)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 55552u, UB_IN1 = 93952u, UB_OUT1 = 149504u, UB_MASK = 187904u;
    uint32_t curSlot = 0u, curMaskMis = 999u;
#pragma clang loop unroll(disable)
    while (true) {
        uint32_t nxtSlot = curSlot ^ 1u, nxtR = rCur, nxtRows = 0u, nxtMis = cur.mis;
        bool hasNxt = (rCur < rEnd);
        if (hasNxt) {
            BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, nxtSlot);
            uint32_t left = (rEnd - rCur < maxRows) ? (rEnd - rCur) : maxRows;
            nxtRows = LoadBulkShiftedSlot(cur, xGm, stUb, stepUb, B, D0, D1, D2, S0, S1, S2, elemBytes,
                                          alignElems, srcRowBytes, (nxtSlot == 0u) ? UB_IN0 : UB_IN1, left, nxtMis);
            rCur += nxtRows;
            BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, nxtSlot);
        }
        if (__builtin_expect(prevMis != curMaskMis, 0)) {
            if (curMaskMis != 999u) {
                pipe_barrier(PIPE_V);
            }
            BuildShiftedMaskUb(UB_MASK, maxRows, D2, S2, prevMis);
            curMaskMis = prevMis;
        }
        RunBulkShiftedVredStore(yGm, curSlot, prevR, prevRows, D2, rowBytes, elemBytes,
                                (curSlot == 0u) ? UB_IN0 : UB_IN1, (curSlot == 0u) ? UB_OUT0 : UB_OUT1, UB_MASK);
        if (!hasNxt) {
            break;
        }
        curSlot = nxtSlot; prevR = nxtR; prevRows = nxtRows; prevMis = nxtMis;
    }
}

// TRUE 3-STAGE SWP + MULTI-SEGMENT BATCHED SHIFTED vreducev2 ENGINE
// Supports BOTH 32B-aligned AND unaligned rowBytes whenever srcRowBytes = D2*elemBytes is 32B-aligned & D2 <= 256!
static __attribute__((noinline)) __aicore__ void RunBulkShiftedSwp(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t rStart, uint32_t rCnt, uint32_t b, uint32_t x0, uint32_t y0)
{
    uint32_t rowBytes = S2 * elemBytes, srcRowBytes = D2 * elemBytes;
    uint32_t alignElems = (elemBytes == 4u) ? 8u : 16u;
    uint32_t maxRows = ComputeBulkShiftedMaxRows(srcRowBytes, rowBytes, D2, rCnt);

    BulkShiftedCursor cur;
    cur.b = b; cur.x0 = x0; cur.y0 = y0;
    InitBulkShiftedBatch(cur, stUb, stepUb, D0, D1, D2, elemBytes, alignElems, x0);

    uint32_t rCur = rStart, rEnd = rStart + rCnt, prevMis = cur.mis;
    uint32_t left0 = (rEnd - rCur < maxRows) ? (rEnd - rCur) : maxRows;
    uint32_t prevRows = LoadBulkShiftedSlot(cur, xGm, stUb, stepUb, B, D0, D1, D2, S0, S1, S2,
                                            elemBytes, alignElems, srcRowBytes, 0u, left0, prevMis);
    rCur += prevRows;
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    RunBulkShiftedSwpLoop(cur, xGm, stUb, stepUb, yGm, B, D0, D1, D2, S0, S1, S2,
                          elemBytes, alignElems, srcRowBytes, rowBytes, maxRows,
                          rCur, rEnd, rStart, prevRows, prevMis);
    set_vector_mask(~0ULL, ~0ULL);
    DrainV23Flags();
}

static __aicore__ __attribute__((always_inline)) inline void CopyTinyCropRowScalar(
    __gm__ const uint8_t* xGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S2, uint32_t elemBytes, uint32_t b, int32_t ix, int32_t iy,
    int32_t sz, int32_t tz, uint32_t& outIdx)
{
    constexpr uint32_t UB_OUT = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t z0 = 0u; z0 < S2; ++z0) {
        int32_t iz = sz + static_cast<int32_t>(z0) * tz;
        uint64_t sIdx = SrcElemOff4(D0, D1, D2, b, ix, iy, iz);
        if (elemBytes == 4u) {
            reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT)[outIdx++] =
                reinterpret_cast<__gm__ const uint32_t*>(xGm)[sIdx];
        } else {
            reinterpret_cast<__ubuf__ uint16_t*>(UB_OUT)[outIdx++] =
                reinterpret_cast<__gm__ const uint16_t*>(xGm)[sIdx];
        }
    }
}

static __attribute__((noinline)) __aicore__ void TinyCropScalarGmToUbLeaf(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1, uint32_t S2,
    uint32_t elemBytes, uint32_t pStart, uint32_t pCnt, uint32_t b0, uint32_t x0,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb)
{
    uint32_t b = b0, curX = x0, outIdx = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t p = 0u; p < pCnt; ++p) {
        uint32_t j = b * 3u;
        int32_t tx = stepUb[j + 0u], ty = stepUb[j + 1u], tz = stepUb[j + 2u];
        int32_t sx = 0, sy = 0, sz = 0;
        CropStart3(stUb[j + 0u], stUb[j + 1u], stUb[j + 2u], tx, ty, tz, D0, D1, D2, sx, sy, sz);
        int32_t ix = sx + static_cast<int32_t>(curX) * tx;
#pragma clang loop unroll(disable)
        for (uint32_t y0 = 0u; y0 < S1; ++y0) {
            int32_t iy = sy + static_cast<int32_t>(y0) * ty;
            CopyTinyCropRowScalar(xGm, D0, D1, D2, S2, elemBytes, b, ix, iy, sz, tz, outIdx);
        }
        ++curX;
        if (curX == S0) {
            curX = 0u;
            ++b;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1D(yGm + static_cast<uint64_t>(pStart) * S1 * S2 * elemBytes, 0u, outIdx * elemBytes, elemBytes);
}

static __attribute__((noinline)) __aicore__ void StoreTinyRowsNoVredCold(
    __gm__ uint8_t* dstPtr, uint32_t myRows, uint32_t rowBytes, uint32_t myBytes, uint32_t elemBytes)
{
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if ((rowBytes & 31u) == 0u) {
        CopyUbToGm1D(dstPtr, 0u, myBytes, elemBytes);
    } else if (elemBytes == 4u) {
        copy_ubuf_to_gm_align_b32(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(0u),
                                  0, static_cast<uint16_t>(myRows), rowBytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(0u),
                                  0, static_cast<uint16_t>(myRows), rowBytes, 0, 0, 0, 0);
    }
}

static __attribute__((noinline)) __aicore__ void Tiny1Crop2DFallback(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t tx, int32_t ty, int32_t tz, uint32_t myBytes)
{
    constexpr uint32_t UB_OUT = 0u;
    uint32_t outIdx = 0u;
    int64_t base0 = static_cast<int64_t>(SrcElemOff4(D0, D1, D2, 0u, sx, sy, sz));
    int64_t dx = static_cast<int64_t>(tx) * D1 * D2;
    int64_t dy = static_cast<int64_t>(ty) * D2;
    __gm__ const uint32_t* x32 = reinterpret_cast<__gm__ const uint32_t*>(xGm);
    __ubuf__ uint32_t* o32 = reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT);
#pragma clang loop unroll(disable)
    for (uint32_t x0 = 0u; x0 < S0; ++x0) {
        int64_t oy = base0 + static_cast<int64_t>(x0) * dx;
#pragma clang loop unroll(disable)
        for (uint32_t y0 = 0u; y0 < S1; ++y0) {
            int64_t oz = oy + static_cast<int64_t>(y0) * dy;
#pragma clang loop unroll(disable)
            for (uint32_t z0 = 0u; z0 < S2; ++z0) {
                o32[outIdx++] = x32[oz];
                oz += tz;
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1DF32(yGm, UB_OUT, myBytes);
}

static __aicore__ __attribute__((always_inline)) inline void CopyTiny1PadRowScalar(
    __gm__ const uint32_t* x32, __ubuf__ uint32_t* o32,
    uint32_t D2, uint32_t S2, uint64_t baseXY,
    int32_t s2, int32_t t2, uint32_t& outIdx)
{
    int64_t iz = static_cast<int64_t>(s2);
#pragma clang loop unroll(disable)
    for (uint32_t z0 = 0u; z0 < S2; ++z0) {
        if (iz >= 0 && iz < static_cast<int64_t>(D2)) {
            o32[outIdx] = x32[baseXY + static_cast<uint64_t>(iz)];
        }
        ++outIdx;
        iz += static_cast<int64_t>(t2);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyTiny1PadPlaneScalar(
    __gm__ const uint32_t* x32, __ubuf__ uint32_t* o32,
    uint32_t D1, uint32_t D2, uint32_t S1, uint32_t S2,
    int64_t ix, int32_t s1, int32_t s2, int32_t t1, int32_t t2, uint32_t& outIdx)
{
    int64_t iy = static_cast<int64_t>(s1);
#pragma clang loop unroll(disable)
    for (uint32_t y0 = 0u; y0 < S1; ++y0) {
        if (iy >= 0 && iy < static_cast<int64_t>(D1)) {
            uint64_t baseXY = (static_cast<uint64_t>(ix) * D1 + static_cast<uint64_t>(iy)) * D2;
            CopyTiny1PadRowScalar(x32, o32, D2, S2, baseXY, s2, t2, outIdx);
        } else {
            outIdx += S2;
        }
        iy += static_cast<int64_t>(t1);
    }
}

static __attribute__((noinline)) __aicore__ void Tiny1LargeXPadFallback(
    GM_ADDR x, GM_ADDR y,
    uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2,
    int32_t s0, int32_t s1, int32_t s2,
    int32_t t0, int32_t t1, int32_t t2, uint16_t nBlks)
{
    constexpr uint32_t UB_OUT = 0u;
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    __gm__ const uint32_t* x32 = reinterpret_cast<__gm__ const uint32_t*>(x);
    __ubuf__ uint32_t* o32 = reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT);
    uint32_t outIdx = 0u;
    int64_t ix = static_cast<int64_t>(s0);
#pragma clang loop unroll(disable)
    for (uint32_t x0 = 0u; x0 < S0; ++x0) {
        if (ix >= 0 && ix < static_cast<int64_t>(D0)) {
            CopyTiny1PadPlaneScalar(x32, o32, D1, D2, S1, S2, ix, s1, s2, t1, t2, outIdx);
        } else {
            outIdx += S1 * S2;
        }
        ix += static_cast<int64_t>(t0);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t*>(y), reinterpret_cast<__ubuf__ uint8_t*>(UB_OUT),
                    0, 1, nBlks, 0, 0);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

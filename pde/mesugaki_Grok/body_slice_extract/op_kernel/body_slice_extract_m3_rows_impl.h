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

#include "body_slice_extract_strided_cold.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

struct Rows2DCursor {
    uint32_t b;
    uint32_t x0;
    uint32_t y0;
    int64_t xStrideB;
    int64_t yStrideB;
    int64_t curPlaneOff;
    uint32_t srcGapB;
};

static __aicore__ __attribute__((always_inline)) inline void AdvanceRows2DTable(
    Rows2DCursor& cur, __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    __ubuf__ const int64_t* bYStrUb, __ubuf__ const uint32_t* bGapUb, uint32_t S0, uint32_t bLast)
{
    cur.y0 = 0u;
    ++cur.x0;
    if (__builtin_expect(cur.x0 == S0, 0)) {
        cur.x0 = 0u;
        ++cur.b;
        if (cur.b <= bLast) {
            cur.curPlaneOff = bBaseUb[cur.b];
            cur.xStrideB = bStrideUb[cur.b];
            cur.yStrideB = bYStrUb[cur.b];
            cur.srcGapB = bGapUb[cur.b];
        }
    } else {
        cur.curPlaneOff += cur.xStrideB;
    }
}

template <bool Fast2D>
static __aicore__ __attribute__((always_inline)) inline void LoadRows2DSlot(
    Rows2DCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    __ubuf__ const int64_t* bYStrUb, __ubuf__ const uint32_t* bGapUb,
    uint32_t ubDst, uint32_t left, uint32_t S0, uint32_t S1, uint32_t bLast,
    uint16_t lenBlk, uint32_t rowBytes, uint32_t elemBytes)
{
#pragma clang loop unroll(disable)
    while (left > 0u) {
        uint32_t takeY = (S1 - cur.y0 < left) ? (S1 - cur.y0) : left;
        takeY = (takeY > 4095u) ? 4095u : takeY;
        const __gm__ uint8_t* srcPtr = xGm + cur.curPlaneOff + static_cast<int64_t>(cur.y0) * cur.yStrideB;
        if constexpr (Fast2D) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubDst),
                            const_cast<__gm__ uint8_t*>(srcPtr),
                            0, static_cast<uint16_t>(takeY), lenBlk, static_cast<uint16_t>(cur.srcGapB >> 5), 0);
        } else {
            CopyGmToUbAlign2D(ubDst, srcPtr, static_cast<uint16_t>(takeY), rowBytes, cur.srcGapB, elemBytes);
        }
        ubDst += takeY * rowBytes;
        left -= takeY;
        cur.y0 += takeY;
        if (cur.y0 == S1) {
            AdvanceRows2DTable(cur, bBaseUb, bStrideUb, bYStrUb, bGapUb, S0, bLast);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void Run2DRowsFastSwp(
    Rows2DCursor& cur, __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    __ubuf__ const int64_t* bYStrUb, __ubuf__ const uint32_t* bGapUb,
    uint32_t S0, uint32_t S1, uint32_t bLast, uint16_t lenBlk, uint32_t rowBytes,
    uint32_t elemBytes, uint32_t rStart, uint32_t rCnt, uint32_t maxRowsSlot)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 86016u;
    uint32_t rCur = rStart, rEnd = rStart + rCnt;
    InitMte23Flags();
    uint32_t prevSlot = 0u, prevR = 0u, prevTake = 0u, loadSlot = 0u;
    bool hasPrev = false;
#pragma clang loop unroll(disable)
    while (true) {
        bool hasCur = (rCur < rEnd);
        uint32_t curR = rCur, curTake = 0u;
        if (hasCur) {
            BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, loadSlot);
            curTake = (rEnd - rCur < maxRowsSlot) ? (rEnd - rCur) : maxRowsSlot;
            LoadRows2DSlot<true>(cur, xGm, bBaseUb, bStrideUb, bYStrUb, bGapUb,
                                 (loadSlot == 0u) ? UB_S0 : UB_S1, curTake, S0, S1, bLast, lenBlk, rowBytes, elemBytes);
            rCur += curTake;
            BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, loadSlot);
        }
        if (hasPrev) {
            BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, prevSlot);
            copy_ubuf_to_gm(yGm + static_cast<uint64_t>(prevR) * rowBytes,
                            reinterpret_cast<__ubuf__ uint8_t*>((prevSlot == 0u) ? UB_S0 : UB_S1),
                            0, 1, static_cast<uint16_t>((prevTake * rowBytes) >> 5), 0, 0);
            BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, prevSlot);
        }
        if (!hasCur) {
            break;
        }
        prevSlot = loadSlot; prevR = curR; prevTake = curTake;
        hasPrev = true;
        loadSlot ^= 1u;
    }
    DrainMte23Flags();
}

static __aicore__ __attribute__((always_inline)) inline void Run2DRowsAlignSwp(
    Rows2DCursor& cur, __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    __ubuf__ const int64_t* bYStrUb, __ubuf__ const uint32_t* bGapUb,
    uint32_t S0, uint32_t S1, uint32_t bLast, uint16_t lenBlk, uint32_t rowBytes,
    uint32_t elemBytes, uint32_t rStart, uint32_t rCnt, uint32_t maxRowsSlot)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 86016u;
    uint32_t rCur = rStart, rEnd = rStart + rCnt, slot = 0u;
    InitMte23Flags();
#pragma clang loop unroll(disable)
    while (rCur < rEnd) {
        uint32_t budget = (rEnd - rCur < maxRowsSlot) ? (rEnd - rCur) : maxRowsSlot;
        uint32_t ubBase = (slot == 0u) ? UB_S0 : UB_S1;
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        LoadRows2DSlot<false>(cur, xGm, bBaseUb, bStrideUb, bYStrUb, bGapUb,
                              ubBase, budget, S0, S1, bLast, lenBlk, rowBytes, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        CopyUbToGm1D(yGm + static_cast<uint64_t>(rCur) * rowBytes, ubBase, budget * rowBytes, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_MTE2, slot);
        slot ^= 1u;
        rCur += budget;
    }
    DrainMte23Flags();
}

static __aicore__ __attribute__((always_inline)) inline void MainM32DRowsImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    WorkSlice32 ws = SplitWork24(work, static_cast<uint32_t>(AscendC::GetBlockIdx()));
    uint32_t maxRowsSlot = static_cast<uint32_t>(work >> 36);
    if (ws.cnt == 0u) {
        return;
    }
    constexpr uint32_t UB_ST = 192000u, UB_STEP = 192512u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t b = 0u, bLast = 0u, x0 = 0u, y0 = 0u;
    ResolveRowBatchCoords(s.b, s.s0, s.s1, ws.start, ws.cnt, invPack, b, bLast, x0, y0);
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u, rowBytes = s.s2 * elemBytes;
    uint16_t lenBlk = static_cast<uint16_t>(rowBytes >> 5);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    bool allFast2D = (((reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(ApplyOutCacheHint(y, s.flags));
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    __ubuf__ int64_t* bBaseUb = reinterpret_cast<__ubuf__ int64_t*>(193024u);
    __ubuf__ int64_t* bStrideUb = reinterpret_cast<__ubuf__ int64_t*>(193088u);
    __ubuf__ int64_t* bYStrUb = reinterpret_cast<__ubuf__ int64_t*>(193152u);
    __ubuf__ uint32_t* bGapUb = reinterpret_cast<__ubuf__ uint32_t*>(193216u);
    if (!__builtin_expect(InitBatches2DTable<true>(stUb, stepUb, bBaseUb, bStrideUb, bYStrUb, bGapUb,
                                                   b, bLast, d.d0, d.d1, d.d2, s.s1, s.s2, elemBytes, allFast2D), 1)) {
        RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes, ws.start, ws.cnt, b, x0, y0);
        return;
    }
    Rows2DCursor cur = {b, x0, y0, bStrideUb[b], bYStrUb[b], bBaseUb[b] + static_cast<int64_t>(x0) * bStrideUb[b], bGapUb[b]};
    if (__builtin_expect(allFast2D, 1)) {
        Run2DRowsFastSwp(cur, xGm, yGm, bBaseUb, bStrideUb, bYStrUb, bGapUb, s.s0, s.s1, bLast, lenBlk, rowBytes, elemBytes, ws.start, ws.cnt, maxRowsSlot);
    } else {
        Run2DRowsAlignSwp(cur, xGm, yGm, bBaseUb, bStrideUb, bYStrUb, bGapUb, s.s0, s.s1, bLast, lenBlk, rowBytes, elemBytes, ws.start, ws.cnt, maxRowsSlot);
    }
}

static __aicore__ __attribute__((always_inline)) inline void InitUnalignedBatchCursor(
    Rows2DCursor& cur, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t elemBytes, uint32_t xOff)
{
    uint32_t jb = cur.b * 3u;
    int32_t tx = stepUb[jb + 0u], ty = stepUb[jb + 1u];
    int32_t sx = CropStartFast(stUb[jb + 0u], tx, d.d0);
    int32_t sy = CropStartFast(stUb[jb + 1u], ty, d.d1);
    int32_t sz = CropStartFast(stUb[jb + 2u], 1, d.d2);
    cur.xStrideB = static_cast<int64_t>(tx) * d.d1 * d.d2 * elemBytes;
    cur.yStrideB = static_cast<int64_t>(ty) * d.d2 * elemBytes;
    cur.curPlaneOff = static_cast<int64_t>(
        SrcElemOff4(d.d0, d.d1, d.d2, cur.b, sx + static_cast<int32_t>(xOff) * tx, sy, sz) * elemBytes);
    cur.srcGapB = (s.s1 == 1u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(d.d2) * static_cast<uint64_t>(ty) - s.s2) * elemBytes);
}

static __aicore__ __attribute__((always_inline)) inline void AdvanceUnalignedRowPlane(
    Rows2DCursor& cur, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t bLast, uint32_t elemBytes)
{
    cur.y0 = 0u;
    ++cur.x0;
    if (cur.x0 == s.s0) {
        cur.x0 = 0u;
        ++cur.b;
        if (cur.b <= bLast) {
            InitUnalignedBatchCursor(cur, stUb, stepUb, d, s, elemBytes, 0u);
        }
    } else {
        cur.curPlaneOff += cur.xStrideB;
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadUnalignedRowsSlot(
    Rows2DCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t bLast,
    uint32_t ubDst, uint32_t left, uint32_t rowBytes, uint32_t alignedRow, uint32_t elemBytes)
{
#pragma clang loop unroll(disable)
    while (left > 0u) {
        uint32_t takeY = (s.s1 - cur.y0 < left) ? (s.s1 - cur.y0) : left;
        takeY = (takeY > 4095u) ? 4095u : takeY;
        CopyGmToUbAlign2D(ubDst, xGm + cur.curPlaneOff + static_cast<int64_t>(cur.y0) * cur.yStrideB,
                          static_cast<uint16_t>(takeY), rowBytes, cur.srcGapB, elemBytes);
        ubDst += takeY * alignedRow;
        left -= takeY;
        cur.y0 += takeY;
        if (cur.y0 == s.s1) {
            AdvanceUnalignedRowPlane(cur, stUb, stepUb, d, s, bLast, elemBytes);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunM3UnalignedSwp(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t elemBytes,
    uint32_t rStart, uint32_t rCnt, uint32_t maxRowsSlot, uint32_t b, uint32_t bLast, uint32_t x0, uint32_t y0)
{
    uint32_t rowBytes = s.s2 * elemBytes, alignedRow = Align32(rowBytes);
    uint32_t inRowElems = (elemBytes == 4u) ? (alignedRow >> 2) : (alignedRow >> 1);
    uint32_t rowMaskBytes = inRowElems >> 3;
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 41216u, UB_IN1 = 82432u, UB_OUT1 = 123648u, UB_MASK = 165888u;

    uint32_t maxMaskRows = 25600u / (rowMaskBytes > 0u ? rowMaskBytes : 1u);
    maxRowsSlot = (maxRowsSlot > maxMaskRows) ? maxMaskRows : maxRowsSlot;
    maxRowsSlot = (maxRowsSlot > rCnt) ? rCnt : maxRowsSlot;
    maxRowsSlot = (maxRowsSlot == 0u) ? 1u : maxRowsSlot;
    BuildUnalignedMaskUb(UB_MASK, maxRowsSlot, rowMaskBytes, s.s2, elemBytes);

    Rows2DCursor cur;
    cur.b = b; cur.x0 = x0; cur.y0 = y0;
    InitUnalignedBatchCursor(cur, stUb, stepUb, d, s, elemBytes, x0);

    InitV23Flags();
    uint32_t slot = 0u, rCur = rStart, rEnd = rStart + rCnt;
#pragma clang loop unroll(disable)
    while (rCur < rEnd) {
        uint32_t budget = (rEnd - rCur < maxRowsSlot) ? (rEnd - rCur) : maxRowsSlot;
        uint32_t ubInBase = (slot == 0u) ? UB_IN0 : UB_IN1;
        uint32_t ubOutBase = (slot == 0u) ? UB_OUT0 : UB_OUT1;
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
        LoadUnalignedRowsSlot(cur, xGm, stUb, stepUb, d, s, bLast, ubInBase, budget, rowBytes, alignedRow, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, slot);
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
        RunVreduceV2Count<true>(ubOutBase, ubInBase, UB_MASK, static_cast<uint64_t>(budget) * inRowElems, elemBytes);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
        CopyUbToGm1D(yGm + static_cast<uint64_t>(rCur) * rowBytes, ubOutBase, budget * rowBytes, elemBytes);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
        slot ^= 1u;
        rCur += budget;
    }
    DrainV23Flags();
}

static __aicore__ __attribute__((always_inline)) inline void MainM3UnalignedImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    y = ApplyOutCacheHint(y, s.flags);
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u;
    uint32_t grpShift = (elemBytes == 4u) ? 3u : 4u;
    uint32_t maxRowsSlot = static_cast<uint32_t>(work >> 36);
    WorkSlice32 ws = SplitGroupWork24(work, static_cast<uint32_t>(AscendC::GetBlockIdx()), grpShift, s.b * s.s0 * s.s1);
    if (ws.cnt == 0u) {
        return;
    }
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);

    constexpr uint32_t UB_ST = 192000u, UB_STEP = 192512u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t b = 0u, bLast = 0u, x0 = 0u, y0 = 0u;
    ResolveRowBatchCoords(s.b, s.s0, s.s1, ws.start, ws.cnt, invPack, b, bLast, x0, y0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);

    if (__builtin_expect(CheckBatchesAllZ1PosY(stepUb, b, bLast, d.d2, s.s1, s.s2, elemBytes), 1)) {
        RunM3UnalignedSwp(xGm, yGm, stUb, stepUb, d, s, elemBytes, ws.start, ws.cnt, maxRowsSlot, b, bLast, x0, y0);
        return;
    }
    RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes,
                          ws.start, ws.cnt, b, x0, y0);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

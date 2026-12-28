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

#include "body_slice_extract_vor_cold.h"
#include "body_slice_extract_strided_cold.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

template <uint32_t Slot, uint32_t UbIn, uint32_t UbOut>
static __aicore__ __attribute__((always_inline)) inline void VorPlanesFastB1ComputeStore(
    __gm__ uint8_t*& dstPtr, uint32_t take, uint32_t S1, uint32_t planeOutB,
    uint8_t dstRepBlk, uint8_t srcRepBlk, uint32_t iter, bool hasNext)
{
    BODY_WAIT_FLAG_SLOT(PIPE_MTE2, PIPE_V, Slot);
    if (iter > 0u) {
        BODY_WAIT_FLAG_SLOT(PIPE_MTE3, PIPE_V, Slot);
    }
    vor(reinterpret_cast<__ubuf__ uint16_t*>(UbOut),
        reinterpret_cast<__ubuf__ uint16_t*>(UbIn),
        reinterpret_cast<__ubuf__ uint16_t*>(UbIn),
        static_cast<uint8_t>(take * S1), 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
    if (hasNext) {
        BODY_SET_FLAG_SLOT(PIPE_V, PIPE_MTE2, Slot);
    }
    BODY_SET_FLAG_SLOT(PIPE_V, PIPE_MTE3, Slot);
    BODY_WAIT_FLAG_SLOT(PIPE_V, PIPE_MTE3, Slot);
    uint32_t bytes = take * planeOutB;
    copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(UbOut),
                    0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    dstPtr += bytes;
    if (hasNext) {
        BODY_SET_FLAG_SLOT(PIPE_MTE3, PIPE_V, Slot);
    }
}

static __aicore__ __attribute__((always_inline)) inline void VorPlanesFastB1TwoWave(
    __gm__ uint8_t* srcPtr, __gm__ uint8_t* dstPtr, uint32_t take0, uint32_t remP,
    uint32_t S1, uint32_t planeOutB, uint16_t spanBlk, uint16_t planeGapBlk,
    uint16_t dstGapBlk, uint8_t dstRepBlk, uint8_t srcRepBlk)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 63488u, UB_IN1 = 96256u, UB_OUT1 = 159744u;
    if (remP > 0u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UB_IN1), srcPtr,
                        0, static_cast<uint16_t>(remP), spanBlk, planeGapBlk, dstGapBlk);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    __gm__ uint8_t* d0 = dstPtr;
    VorPlanesFastB1ComputeStore<0u, UB_IN0, UB_OUT0>(d0, take0, S1, planeOutB, dstRepBlk, srcRepBlk, 0u, false);
    if (remP > 0u) {
        VorPlanesFastB1ComputeStore<1u, UB_IN1, UB_OUT1>(d0, remP, S1, planeOutB, dstRepBlk, srcRepBlk, 0u, false);
    }
}

static __aicore__ __attribute__((always_inline)) inline void VorPlanesFastB1SwpLoop(
    __gm__ uint8_t* srcPtr, __gm__ uint8_t* dstPtr, int64_t xStrideB,
    uint32_t take0, uint32_t remP, uint32_t vorCap, uint32_t S1, uint32_t planeOutB,
    uint16_t spanBlk, uint16_t planeGapBlk, uint16_t dstGapBlk, uint8_t dstRepBlk, uint8_t srcRepBlk)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 63488u, UB_IN1 = 96256u, UB_OUT1 = 159744u;
    uint32_t iter = 0u;
#pragma clang loop unroll(disable)
    while (true) {
        uint32_t take1 = (remP < vorCap) ? remP : vorCap;
        if (take1 > 0u) {
            if (iter > 0u) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UB_IN1), srcPtr,
                            0, static_cast<uint16_t>(take1), spanBlk, planeGapBlk, dstGapBlk);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            srcPtr += static_cast<int64_t>(take1) * xStrideB;
            remP -= take1;
        }
        bool hasNextA = (remP > 0u);
        VorPlanesFastB1ComputeStore<0u, UB_IN0, UB_OUT0>(dstPtr, take0, S1, planeOutB, dstRepBlk, srcRepBlk, iter, hasNextA);
        if (take1 == 0u) {
            break;
        }
        uint32_t nextTake0 = (remP < vorCap) ? remP : vorCap;
        if (hasNextA) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UB_IN0), srcPtr,
                            0, static_cast<uint16_t>(nextTake0), spanBlk, planeGapBlk, dstGapBlk);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            srcPtr += static_cast<int64_t>(nextTake0) * xStrideB;
            remP -= nextTake0;
        }
        bool hasNextB = (remP > 0u);
        VorPlanesFastB1ComputeStore<1u, UB_IN1, UB_OUT1>(dstPtr, take1, S1, planeOutB, dstRepBlk, srcRepBlk, iter, hasNextB);
        if (!hasNextA) {
            break;
        }
        take0 = nextTake0;
        ++iter;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunVorPlanesFastB1(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, __ubuf__ const int32_t* stUb,
    const PackedDims& d, const PackedSliceBF& s, uint32_t elemBytes, uint32_t rowBytes,
    uint32_t srcRowBytes, uint32_t planeOutB, uint32_t spanPlaneB, int32_t txi0,
    int64_t xStrideB, int64_t pg0, uint32_t pStart, uint32_t pCnt, uint32_t x0, uint32_t vorCap)
{
    uint64_t vorHi = 0ULL, vorLo = ~0ULL;
    ComputeVorMask16(rowBytes, vorHi, vorLo);
    set_mask_norm();
    set_vector_mask(vorHi, vorLo);

    int32_t sxi = CropStartFast(stUb[0u], txi0, d.d0);
    int32_t syi = CropStartFast(stUb[1u], 1, d.d1);
    int32_t szi = CropStartFast(stUb[2u], 1, d.d2);
    __gm__ uint8_t* srcPtr = const_cast<__gm__ uint8_t*>(
        xGm + static_cast<int64_t>(SrcElemOff4(d.d0, d.d1, d.d2, 0u, sxi + static_cast<int32_t>(x0) * txi0, syi, szi) * elemBytes));
    __gm__ uint8_t* dstPtr = yGm + static_cast<uint64_t>(pStart) * planeOutB;

    uint16_t spanBlk = static_cast<uint16_t>(spanPlaneB >> 5);
    uint16_t planeGapBlk = static_cast<uint16_t>(pg0 >> 5);
    uint16_t dstGapBlk = static_cast<uint16_t>((srcRowBytes - rowBytes) >> 5);
    uint8_t srcRepBlk = static_cast<uint8_t>(srcRowBytes >> 5);
    uint8_t dstRepBlk = static_cast<uint8_t>(rowBytes >> 5);

    uint32_t take0 = (pCnt < vorCap) ? pCnt : vorCap;
    uint32_t remP = pCnt - take0;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(0u), srcPtr,
                    0, static_cast<uint16_t>(take0), spanBlk, planeGapBlk, dstGapBlk);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    srcPtr += static_cast<int64_t>(take0) * xStrideB;

    if (__builtin_expect(remP <= vorCap, 1)) {
        VorPlanesFastB1TwoWave(srcPtr, dstPtr, take0, remP, s.s1, planeOutB,
                               spanBlk, planeGapBlk, dstGapBlk, dstRepBlk, srcRepBlk);
    } else {
        VorPlanesFastB1SwpLoop(srcPtr, dstPtr, xStrideB, take0, remP, vorCap, s.s1, planeOutB,
                               spanBlk, planeGapBlk, dstGapBlk, dstRepBlk, srcRepBlk);
    }
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckVorPlanesZ1Ty1(
    const VorPlaneMetaCtx& m, bool& allMis0)
{
    allMis0 = true;
#pragma clang loop unroll(disable)
    for (uint32_t bi = m.b; bi <= m.bLast; ++bi) {
        uint32_t j = bi * 3u;
        if (m.stepUb[j + 2u] != 1 || m.stepUb[j + 1u] != 1) {
            return false;
        }
        int32_t szi = CropStartFast(m.stUb[j + 2u], 1, m.d.d2);
        if ((static_cast<uint32_t>(szi) & m.alignMask) != 0u) {
            allMis0 = false;
        }
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void MainM3VorPlanesImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    VorPlaneMetaCtx m;
    if (!PrepareVorPlaneMeta(m, x, starts, steps, y, d012, s012bf, work)) {
        return;
    }
    bool allMis0 = true;
    bool allZ1Ty1 = CheckVorPlanesZ1Ty1(m, allMis0);
    if (__builtin_expect(allZ1Ty1 && allMis0, 1)) {
        uint32_t vorCap = static_cast<uint32_t>((work >> 32) & 0xFFFFu);
        uint32_t rowBytes = m.s.s2 * m.elemBytes, srcRowBytes = m.d.d2 * m.elemBytes, planeOutB = m.s.s1 * rowBytes;
        uint32_t spanPlaneB = ((m.s.s1 - 1u) * m.d.d2 + m.s.s2) * m.elemBytes;
        int32_t txi0 = m.stepUb[m.b * 3u + 0u];
        int64_t xStrideB = static_cast<int64_t>(txi0) * m.d.d1 * m.d.d2 * m.elemBytes;
        int64_t pg0 = xStrideB - static_cast<int64_t>(spanPlaneB);
        if (__builtin_expect((m.s.b == 1u) && (rowBytes <= 256u) && (txi0 > 0) && (pg0 >= 0) && ((pg0 >> 5) <= 65535LL), 1)) {
            RunVorPlanesFastB1(m.xGm, m.yGm, m.stUb, m.d, m.s, m.elemBytes, rowBytes, srcRowBytes, planeOutB,
                               spanPlaneB, txi0, xStrideB, pg0, m.ws.start, m.ws.cnt, m.x0, vorCap);
            return;
        }
        RunVorPlanesGeneralCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                                m.elemBytes, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0, vorCap);
        return;
    }
    if (__builtin_expect(allZ1Ty1 && m.d.d2 <= 256u, 1)) {
        RunVorPlanesShiftedCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                                m.elemBytes, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0, static_cast<uint32_t>(work >> 48));
        return;
    }
    RunVorPlanesStridedCold(m.xGm, m.stUb, m.stepUb, m.yGm, m.d.d0, m.d.d1, m.d.d2, m.s.s0, m.s.s1, m.s.s2,
                            m.elemBytes, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0);
}

static __aicore__ __attribute__((always_inline)) inline bool InitVorRowsBatches(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __ubuf__ int64_t* bBaseUb, __ubuf__ int64_t* bStrideUb,
    uint32_t b, uint32_t bLast, const PackedDims& d, uint32_t elemBytes, uint32_t alignElems, bool& allMis0)
{
    allMis0 = true;
#pragma clang loop unroll(disable)
    for (uint32_t bi = b; bi <= bLast; ++bi) {
        uint32_t j = bi * 3u;
        if (stepUb[j + 2u] != 1 || stepUb[j + 1u] != 1) {
            return false;
        }
        int32_t txi = stepUb[j + 0u];
        int32_t sxi = CropStartFast(stUb[j + 0u], txi, d.d0);
        int32_t syi = CropStartFast(stUb[j + 1u], 1, d.d1);
        int32_t szi = CropStartFast(stUb[j + 2u], 1, d.d2);
        if ((static_cast<uint32_t>(szi) & (alignElems - 1u)) != 0u) {
            allMis0 = false;
        }
        bBaseUb[bi] = static_cast<int64_t>(SrcElemOff4(d.d0, d.d1, d.d2, bi, sxi, syi, szi) * elemBytes);
        bStrideUb[bi] = static_cast<int64_t>(txi) * d.d1 * d.d2 * elemBytes;
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void AdvanceVorRowsPlane(
    __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    uint32_t S0, uint32_t bLast, uint32_t& b, uint32_t& x0, uint32_t& y0,
    int64_t& curPlaneOff, int64_t& xStrideB)
{
    y0 = 0u;
    ++x0;
    if (__builtin_expect(x0 == S0, 0)) {
        x0 = 0u;
        ++b;
        if (b <= bLast) {
            curPlaneOff = bBaseUb[b];
            xStrideB = bStrideUb[b];
        }
    } else {
        curPlaneOff += xStrideB;
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadVorRowsSlot(
    __gm__ const uint8_t* xGm, __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    uint32_t ubIn, uint32_t left, uint32_t S0, uint32_t S1, uint32_t bLast,
    uint32_t srcRowBytes, uint32_t gapRowBytes,
    uint32_t& b, uint32_t& x0, uint32_t& y0, int64_t& curPlaneOff, int64_t& xStrideB,
    uint32_t& curRows, uint32_t& curNSeg, uint64_t& curPack)
{
#pragma clang loop unroll(disable)
    while (left > 0u && curNSeg < 8u) {
        uint32_t takeY = (S1 - y0 < left) ? (S1 - y0) : left;
        takeY = (takeY > 255u) ? 255u : takeY;
        uint32_t spanB = takeY * srcRowBytes - gapRowBytes;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                        const_cast<__gm__ uint8_t*>(xGm + curPlaneOff + static_cast<int64_t>(y0) * srcRowBytes),
                        0, 1, static_cast<uint16_t>(spanB >> 5), 0, 0);
        ubIn += takeY * srcRowBytes;
        curPack |= (static_cast<uint64_t>(takeY) << (curNSeg << 3));
        ++curNSeg;
        curRows += takeY;
        left -= takeY;
        y0 += takeY;
        if (y0 == S1) {
            AdvanceVorRowsPlane(bBaseUb, bStrideUb, S0, bLast, b, x0, y0, curPlaneOff, xStrideB);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ProcessVorRowsPrevSlot(
    __gm__ uint8_t* yGm, uint32_t prevSlot, uint32_t prevR, uint32_t prevRows,
    uint32_t prevNSeg, uint64_t prevPack, uint32_t srcRowBytes, uint32_t rowBytes,
    uint8_t dstRepBlk, uint8_t srcRepBlk)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 63488u, UB_IN1 = 96256u, UB_OUT1 = 159744u;
    BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, prevSlot);
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, prevSlot);
    uint32_t vIn = (prevSlot == 0u) ? UB_IN0 : UB_IN1;
    uint32_t vOut = (prevSlot == 0u) ? UB_OUT0 : UB_OUT1;
#pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < prevNSeg; ++s) {
        uint32_t takeY = static_cast<uint32_t>((prevPack >> (s << 3)) & 0xFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vOut),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn),
            static_cast<uint8_t>(takeY), 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
        vIn += takeY * srcRowBytes;
        vOut += takeY * rowBytes;
    }
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, prevSlot);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, prevSlot);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, prevSlot);
    copy_ubuf_to_gm(yGm + static_cast<uint64_t>(prevR) * rowBytes,
                    reinterpret_cast<__ubuf__ uint8_t*>((prevSlot == 0u) ? UB_OUT0 : UB_OUT1),
                    0, 1, static_cast<uint16_t>((prevRows * rowBytes) >> 5), 0, 0);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, prevSlot);
}

static __aicore__ __attribute__((always_inline)) inline void RunVorRowsSwpLoop(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int64_t* bBaseUb, __ubuf__ const int64_t* bStrideUb,
    uint32_t S0, uint32_t S1, uint32_t b, uint32_t bLast, uint32_t x0, uint32_t y0,
    uint32_t rStart, uint32_t rCnt, uint32_t maxRowsSlot, uint32_t srcRowBytes, uint32_t rowBytes)
{
    constexpr uint32_t UB_IN0 = 0u, UB_IN1 = 96256u;
    int64_t xStrideB = bStrideUb[b];
    int64_t curPlaneOff = bBaseUb[b] + static_cast<int64_t>(x0) * xStrideB;
    uint32_t gapRowBytes = srcRowBytes - rowBytes;
    uint8_t srcRepBlk = static_cast<uint8_t>(srcRowBytes >> 5), dstRepBlk = static_cast<uint8_t>(rowBytes >> 5);
    uint32_t rCur = rStart, rEnd = rStart + rCnt;
    InitV23Flags();

    uint32_t prevSlot = 0u, prevR = 0u, prevRows = 0u, prevNSeg = 0u, loadSlot = 0u;
    uint64_t prevPack = 0ULL;
    bool hasPrev = false;
#pragma clang loop unroll(disable)
    while (true) {
        bool hasCur = (rCur < rEnd);
        uint32_t curR = rCur, curRows = 0u, curNSeg = 0u;
        uint64_t curPack = 0ULL;
        if (hasCur) {
            BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, loadSlot);
            uint32_t left = (rEnd - rCur < maxRowsSlot) ? (rEnd - rCur) : maxRowsSlot;
            LoadVorRowsSlot(xGm, bBaseUb, bStrideUb, (loadSlot == 0u) ? UB_IN0 : UB_IN1, left, S0, S1, bLast,
                            srcRowBytes, gapRowBytes, b, x0, y0, curPlaneOff, xStrideB, curRows, curNSeg, curPack);
            rCur += curRows;
            BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, loadSlot);
        }
        if (hasPrev) {
            ProcessVorRowsPrevSlot(yGm, prevSlot, prevR, prevRows, prevNSeg, prevPack,
                                   srcRowBytes, rowBytes, dstRepBlk, srcRepBlk);
        }
        if (!hasCur) {
            break;
        }
        prevSlot = loadSlot; prevR = curR; prevRows = curRows; prevNSeg = curNSeg; prevPack = curPack;
        hasPrev = true;
        loadSlot ^= 1u;
    }
    set_vector_mask(~0ULL, ~0ULL);
    DrainV23Flags();
}

static __aicore__ __attribute__((always_inline)) inline void MainM3VorRowsImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    y = ApplyOutCacheHint(y, s.flags);
    WorkSlice32 ws = SplitWork24(work, static_cast<uint32_t>(AscendC::GetBlockIdx()));
    uint32_t maxRowsSlot = static_cast<uint32_t>(work >> 36);
    if (ws.cnt == 0u) {
        return;
    }
    constexpr uint32_t UB_ST = 193536u, UB_STEP = 194048u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u, rowBytes = s.s2 * elemBytes, srcRowBytes = d.d2 * elemBytes;
    uint32_t alignElems = (elemBytes == 4u) ? 8u : 16u;
    uint64_t vorHi = 0ULL, vorLo = ~0ULL;
    ComputeVorMask16(rowBytes, vorHi, vorLo);
    set_mask_norm();
    set_vector_mask(vorHi, vorLo);

    uint32_t b = 0u, bLast = 0u, x0 = 0u, y0 = 0u;
    ResolveRowBatchCoords(s.b, s.s0, s.s1, ws.start, ws.cnt, invPack, b, bLast, x0, y0);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    __ubuf__ int64_t* bBaseUb = reinterpret_cast<__ubuf__ int64_t*>(194560u);
    __ubuf__ int64_t* bStrideUb = reinterpret_cast<__ubuf__ int64_t*>(194624u);

    bool allMis0 = true;
    bool allZ1Ty1 = InitVorRowsBatches(stUb, stepUb, bBaseUb, bStrideUb, b, bLast, d, elemBytes, alignElems, allMis0);
    if (__builtin_expect(allZ1Ty1 && allMis0, 1)) {
        RunVorRowsSwpLoop(xGm, yGm, bBaseUb, bStrideUb, s.s0, s.s1, b, bLast, x0, y0, ws.start, ws.cnt, maxRowsSlot, srcRowBytes, rowBytes);
    } else if (allZ1Ty1 && d.d2 <= 256u) {
        RunBulkShiftedSwp(xGm, stUb, stepUb, yGm, s.b, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes, ws.start, ws.cnt, b, x0, y0);
    } else {
        RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes, ws.start, ws.cnt, b, x0, y0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void MainM3BulkUnalignedImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work, uint64_t invPack)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    y = ApplyOutCacheHint(y, s.flags);
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u;
    uint32_t grpShift = (elemBytes == 4u) ? 3u : 4u;
    WorkSlice32 ws = SplitGroupWork24(work, static_cast<uint32_t>(AscendC::GetBlockIdx()), grpShift, s.b * s.s0 * s.s1);
    if (ws.cnt == 0u) {
        return;
    }
    constexpr uint32_t UB_ST = 193536u, UB_STEP = 194048u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t b = 0u, bLast = 0u, x0 = 0u, y0 = 0u;
    ResolveRowBatchCoords(s.b, s.s0, s.s1, ws.start, ws.cnt, invPack, b, bLast, x0, y0);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);

    bool allZ1Ty1 = true;
#pragma clang loop unroll(disable)
    for (uint32_t bi = b; bi <= bLast; ++bi) {
        uint32_t j = bi * 3u;
        if (stepUb[j + 2u] != 1 || stepUb[j + 1u] != 1) {
            allZ1Ty1 = false;
            break;
        }
    }
    if (__builtin_expect(allZ1Ty1, 1)) {
        RunBulkShiftedSwp(xGm, stUb, stepUb, yGm, s.b, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes,
                          ws.start, ws.cnt, b, x0, y0);
        return;
    }
    RunCropStridedRangeUb(xGm, stUb, stepUb, yGm, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, elemBytes,
                          ws.start, ws.cnt, b, x0, y0);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

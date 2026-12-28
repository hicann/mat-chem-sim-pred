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

static __aicore__ __attribute__((always_inline)) inline void CopyPlaneWaveBurst(
    __gm__ const uint8_t* xGm, uint32_t ubIn, int64_t curSrcOff, int64_t xStrideB,
    uint32_t take, uint32_t planeUbStep, uint16_t spanBlk,
    bool canBurst2D, uint16_t planeGapBlk, uint16_t dstGapBlk)
{
    if (take == 1u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                        const_cast<__gm__ uint8_t*>(xGm + curSrcOff), 0, 1, spanBlk, 0, 0);
    } else if (__builtin_expect(canBurst2D, 1)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                        const_cast<__gm__ uint8_t*>(xGm + curSrcOff),
                        0, static_cast<uint16_t>(take), spanBlk, planeGapBlk, dstGapBlk);
    } else {
        uint32_t u = ubIn;
        int64_t s = curSrcOff;
#pragma clang loop unroll(disable)
        for (uint32_t k = 0u; k < take; ++k) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(u),
                            const_cast<__gm__ uint8_t*>(xGm + s), 0, 1, spanBlk, 0, 0);
            u += planeUbStep;
            s += xStrideB;
        }
    }
}

struct VorWaveCursor {
    uint32_t pCur;
    uint32_t pEnd;
    uint32_t b;
    uint32_t x0;
    int64_t curSrcOff;
    int64_t xStrideB;
    uint32_t planeGapBlk;
    bool canBurst2D;
};

static __aicore__ __attribute__((always_inline)) inline void InitVorBatchState(
    VorWaveCursor& cur, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t elemBytes, uint32_t spanPlaneB, uint32_t xOff)
{
    uint32_t jb = cur.b * 3u;
    int32_t txi = stepUb[jb + 0u];
    int32_t sxi = CropStartFast(stUb[jb + 0u], txi, D0);
    int32_t syi = CropStartFast(stUb[jb + 1u], 1, D1);
    int32_t szi = CropStartFast(stUb[jb + 2u], 1, D2);
    cur.xStrideB = static_cast<int64_t>(txi) * D1 * D2 * elemBytes;
    cur.curSrcOff = static_cast<int64_t>(
        SrcElemOff4(D0, D1, D2, cur.b, sxi + static_cast<int32_t>(xOff) * txi, syi, szi) * elemBytes);
    int64_t pg = cur.xStrideB - static_cast<int64_t>(spanPlaneB);
    cur.canBurst2D = (txi > 0) && (pg >= 0) && ((pg >> 5) <= 65535LL);
    cur.planeGapBlk = cur.canBurst2D ? static_cast<uint32_t>(pg >> 5) : 0u;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t LoadVorPlanesWave(
    VorWaveCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t elemBytes,
    uint32_t planeInFull, uint32_t spanPlaneB, uint16_t spanBlk, uint16_t dstGapBlk,
    uint32_t vorCap, uint32_t bLast, uint32_t ubIn)
{
    uint32_t take = cur.pEnd - cur.pCur;
    take = (take > vorCap) ? vorCap : take;
    uint32_t remInB = S0 - cur.x0;
    take = (take > remInB) ? remInB : take;
    CopyPlaneWaveBurst(xGm, ubIn, cur.curSrcOff, cur.xStrideB, take, planeInFull, spanBlk,
                       cur.canBurst2D, static_cast<uint16_t>(cur.planeGapBlk), dstGapBlk);
    cur.pCur += take;
    cur.x0 += take;
    if (__builtin_expect(cur.x0 == S0, 0)) {
        cur.x0 = 0u;
        ++cur.b;
        if (cur.b <= bLast) {
            InitVorBatchState(cur, stUb, stepUb, D0, D1, D2, elemBytes, spanPlaneB, 0u);
        }
    } else {
        cur.curSrcOff += static_cast<int64_t>(take) * cur.xStrideB;
    }
    return take;
}

static __aicore__ __attribute__((always_inline)) inline void RunVorWave(
    uint32_t vOut, uint32_t vIn, uint32_t take, uint32_t S1,
    uint32_t rowBytes, uint8_t dstRepBlk, uint8_t srcRepBlk,
    uint64_t vorHi2, uint64_t vorLo2)
{
    uint8_t reps = static_cast<uint8_t>(take * S1);
    if (__builtin_expect(rowBytes <= 256u, 1)) {
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vOut),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn),
            reps, 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
    } else {
        set_vector_mask(~0ULL, ~0ULL);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vOut),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn),
            reps, 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
        set_vector_mask(vorHi2, vorLo2);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(vOut + 256u),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn + 256u),
            reinterpret_cast<__ubuf__ uint16_t*>(vIn + 256u),
            reps, 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
    }
}

struct ShiftedWaveCursor {
    uint32_t pCur;
    uint32_t pEnd;
    uint32_t b;
    uint32_t x0;
    int32_t tx;
    uint32_t mis;
    int64_t xStrideB;
    int64_t curSrcOff;
};

static __aicore__ __attribute__((always_inline)) inline void InitShiftedBatchState(
    ShiftedWaveCursor& cur, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t elemBytes, uint32_t alignMask, uint32_t xOff)
{
    uint32_t jb = cur.b * 3u;
    cur.tx = stepUb[jb + 0u];
    int32_t sx = CropStartFast(stUb[jb + 0u], cur.tx, D0);
    int32_t sy = CropStartFast(stUb[jb + 1u], 1, D1);
    int32_t sz = CropStartFast(stUb[jb + 2u], 1, D2);
    cur.mis = static_cast<uint32_t>(sz) & alignMask;
    int32_t szAl = sz - static_cast<int32_t>(cur.mis);
    cur.xStrideB = static_cast<int64_t>(cur.tx) * D1 * D2 * elemBytes;
    cur.curSrcOff = static_cast<int64_t>(
        SrcElemOff4(D0, D1, D2, cur.b, sx + static_cast<int32_t>(xOff) * cur.tx, sy, szAl) * elemBytes);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t LoadShiftedPlanesWave(
    ShiftedWaveCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1, uint32_t S2,
    uint32_t elemBytes, uint32_t alignMask, uint32_t planeInB,
    uint32_t shCap, uint32_t bLast, uint32_t ubIn, uint32_t& outMis)
{
    outMis = cur.mis;
    uint32_t take = cur.pEnd - cur.pCur;
    take = (take > shCap) ? shCap : take;
    uint32_t remInB = S0 - cur.x0;
    take = (take > remInB) ? remInB : take;
    uint32_t spanB = Align32(((S1 - 1u) * D2 + cur.mis + S2) * elemBytes);
    uint16_t spanBlk = static_cast<uint16_t>(spanB >> 5);
    int64_t pg = cur.xStrideB - static_cast<int64_t>(spanB);
    bool can2D = (cur.tx > 0) && (pg >= 0) && ((pg >> 5) <= 65535LL) && (planeInB >= spanB);
    uint16_t dstGap = can2D ? static_cast<uint16_t>((planeInB - spanB) >> 5) : 0u;
    uint16_t srcGap = can2D ? static_cast<uint16_t>(pg >> 5) : 0u;
    CopyPlaneWaveBurst(xGm, ubIn, cur.curSrcOff, cur.xStrideB, take, planeInB, spanBlk, can2D, srcGap, dstGap);
    cur.pCur += take;
    cur.x0 += take;
    if (__builtin_expect(cur.x0 == S0, 0)) {
        cur.x0 = 0u;
        ++cur.b;
        if (cur.b <= bLast) {
            InitShiftedBatchState(cur, stUb, stepUb, D0, D1, D2, elemBytes, alignMask, 0u);
        }
    } else {
        cur.curSrcOff += static_cast<int64_t>(take) * cur.xStrideB;
    }
    return take;
}

template <uint32_t Slot, uint32_t UbOut>
static __aicore__ __attribute__((always_inline)) inline void FinishAndStorePlaneSlot(
    __gm__ uint8_t* yGm, uint32_t pIdx, uint32_t take, uint32_t planeOutB, bool hasNext)
{
    if (hasNext) {
        BODY_SET_FLAG_SLOT(PIPE_V, PIPE_MTE2, Slot);
    }
    BODY_SET_FLAG_SLOT(PIPE_V, PIPE_MTE3, Slot);
    BODY_WAIT_FLAG_SLOT(PIPE_V, PIPE_MTE3, Slot);
    copy_ubuf_to_gm(yGm + static_cast<uint64_t>(pIdx) * planeOutB,
                    reinterpret_cast<__ubuf__ uint8_t*>(UbOut),
                    0, 1, static_cast<uint16_t>((take * planeOutB) >> 5), 0, 0);
    if (hasNext) {
        BODY_SET_FLAG_SLOT(PIPE_MTE3, PIPE_V, Slot);
    }
}

template <uint32_t Slot, uint32_t UbIn, uint32_t UbOut>
static __aicore__ __attribute__((always_inline)) inline void ProcessShiftedPlaneSlot(
    __gm__ uint8_t* yGm, uint32_t ubMask, uint32_t pIdx, uint32_t take, uint32_t misSlot,
    uint32_t& curMaskMis, uint32_t shCap, uint32_t D2, uint32_t S1, uint32_t S2,
    uint32_t planeOutB, uint32_t elemBytes, uint32_t iter, bool hasNext)
{
    if (__builtin_expect(misSlot != curMaskMis, 0)) {
        pipe_barrier(PIPE_V);
        BuildShiftedMaskUb(ubMask, shCap * S1, D2, S2, misSlot);
        curMaskMis = misSlot;
    }
    BODY_WAIT_FLAG_SLOT(PIPE_MTE2, PIPE_V, Slot);
    if (iter > 0u) {
        BODY_WAIT_FLAG_SLOT(PIPE_MTE3, PIPE_V, Slot);
    }
    RunVreduceV2Count<false>(UbOut, UbIn, ubMask, static_cast<uint64_t>(take * S1) * D2, elemBytes);
    FinishAndStorePlaneSlot<Slot, UbOut>(yGm, pIdx, take, planeOutB, hasNext);
}

static __aicore__ __attribute__((always_inline)) inline void RunVorPlanesShiftedLoop(
    ShiftedWaveCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb, __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1, uint32_t S2,
    uint32_t elemBytes, uint32_t alignMask, uint32_t planeInB, uint32_t planeOutB,
    uint32_t shCap, uint32_t bLast, uint32_t pA, uint32_t take0, uint32_t misA, uint32_t curMaskMis)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 55552u, UB_IN1 = 93952u, UB_OUT1 = 149504u, UB_MASK = 187904u;
    uint32_t iter = 0u;
#pragma clang loop unroll(disable)
    while (true) {
        bool hasB = (cur.pCur < cur.pEnd);
        uint32_t pB = cur.pCur, take1 = 0u, misB = cur.mis;
        if (hasB) {
            if (iter > 0u) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            take1 = LoadShiftedPlanesWave(cur, xGm, stUb, stepUb, D0, D1, D2, S0, S1, S2, elemBytes,
                                          alignMask, planeInB, shCap, bLast, UB_IN1, misB);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        bool hasNextA = (cur.pCur < cur.pEnd);
        ProcessShiftedPlaneSlot<0u, UB_IN0, UB_OUT0>(yGm, UB_MASK, pA, take0, misA, curMaskMis,
                                                     shCap, D2, S1, S2, planeOutB, elemBytes, iter, hasNextA);
        if (!hasB) {
            break;
        }
        uint32_t nextPA = cur.pCur, nextTake0 = 0u, nextMisA = cur.mis;
        if (hasNextA) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            nextTake0 = LoadShiftedPlanesWave(cur, xGm, stUb, stepUb, D0, D1, D2, S0, S1, S2, elemBytes,
                                              alignMask, planeInB, shCap, bLast, UB_IN0, nextMisA);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        bool hasNextB = (cur.pCur < cur.pEnd);
        ProcessShiftedPlaneSlot<1u, UB_IN1, UB_OUT1>(yGm, UB_MASK, pB, take1, misB, curMaskMis,
                                                     shCap, D2, S1, S2, planeOutB, elemBytes, iter, hasNextB);
        if (!hasNextA) {
            break;
        }
        pA = nextPA; take0 = nextTake0; misA = nextMisA; ++iter;
    }
}

static __attribute__((noinline)) __aicore__ void RunVorPlanesShiftedCold(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t b, uint32_t bLast, uint32_t x0, uint32_t shCap)
{
    constexpr uint32_t UB_IN0 = 0u, UB_MASK = 187904u;
    uint32_t planeInB = S1 * D2 * elemBytes, planeOutB = S1 * S2 * elemBytes;
    uint32_t alignMask = (elemBytes == 4u) ? 7u : 15u;

    ShiftedWaveCursor cur;
    cur.pCur = pStart; cur.pEnd = pStart + pCnt; cur.b = b; cur.x0 = x0;
    InitShiftedBatchState(cur, stUb, stepUb, D0, D1, D2, elemBytes, alignMask, x0);

    uint32_t pA = cur.pCur, misA = cur.mis;
    uint32_t take0 = LoadShiftedPlanesWave(cur, xGm, stUb, stepUb, D0, D1, D2, S0, S1, S2, elemBytes,
                                           alignMask, planeInB, shCap, bLast, UB_IN0, misA);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    BuildShiftedMaskUb(UB_MASK, shCap * S1, D2, S2, misA);
    RunVorPlanesShiftedLoop(cur, xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, S2, elemBytes,
                            alignMask, planeInB, planeOutB, shCap, bLast, pA, take0, misA, misA);
    set_vector_mask(~0ULL, ~0ULL);
}

template <uint32_t Slot, uint32_t UbIn, uint32_t UbOut>
static __aicore__ __attribute__((always_inline)) inline void ProcessVorPlaneSlot(
    __gm__ uint8_t* yGm, uint32_t pIdx, uint32_t take, uint32_t S1,
    uint32_t rowBytes, uint32_t planeOutB, uint8_t dstRepBlk, uint8_t srcRepBlk,
    uint64_t vorHi2, uint64_t vorLo2, uint32_t iter, bool hasNext)
{
    BODY_WAIT_FLAG_SLOT(PIPE_MTE2, PIPE_V, Slot);
    if (iter > 0u) {
        BODY_WAIT_FLAG_SLOT(PIPE_MTE3, PIPE_V, Slot);
    }
    RunVorWave(UbOut, UbIn, take, S1, rowBytes, dstRepBlk, srcRepBlk, vorHi2, vorLo2);
    FinishAndStorePlaneSlot<Slot, UbOut>(yGm, pIdx, take, planeOutB, hasNext);
}

static __aicore__ __attribute__((always_inline)) inline void SetupVorRowMask(
    uint32_t rowBytes, uint64_t& vorHi2, uint64_t& vorLo2)
{
    set_mask_norm();
    vorHi2 = 0ULL;
    vorLo2 = ~0ULL;
    if (__builtin_expect(rowBytes <= 256u, 1)) {
        uint64_t vorHi = 0ULL, vorLo = ~0ULL;
        ComputeVorMask16(rowBytes, vorHi, vorLo);
        set_vector_mask(vorHi, vorLo);
    } else {
        ComputeVorMask16(rowBytes - 256u, vorHi2, vorLo2);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunVorPlanesGeneralLoop(
    VorWaveCursor& cur, __gm__ const uint8_t* xGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb, __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S0, uint32_t S1, uint32_t elemBytes,
    uint32_t rowBytes, uint32_t planeInFull, uint32_t planeOutB, uint32_t spanPlaneB,
    uint16_t spanBlk, uint16_t dstGapBlk, uint8_t dstRepBlk, uint8_t srcRepBlk,
    uint64_t vorHi2, uint64_t vorLo2, uint32_t vorCap, uint32_t bLast, uint32_t pA, uint32_t take0)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 63488u, UB_IN1 = 96256u, UB_OUT1 = 159744u;
    uint32_t iter = 0u;
#pragma clang loop unroll(disable)
    while (true) {
        bool hasB = (cur.pCur < cur.pEnd);
        uint32_t pB = cur.pCur, take1 = 0u;
        if (hasB) {
            if (iter > 0u) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            take1 = LoadVorPlanesWave(cur, xGm, stUb, stepUb, D0, D1, D2, S0, elemBytes, planeInFull,
                                      spanPlaneB, spanBlk, dstGapBlk, vorCap, bLast, UB_IN1);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        bool hasNextA = (cur.pCur < cur.pEnd);
        ProcessVorPlaneSlot<0u, UB_IN0, UB_OUT0>(yGm, pA, take0, S1, rowBytes, planeOutB,
                                                 dstRepBlk, srcRepBlk, vorHi2, vorLo2, iter, hasNextA);
        if (!hasB) {
            break;
        }
        uint32_t nextPA = cur.pCur, nextTake0 = 0u;
        if (hasNextA) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            nextTake0 = LoadVorPlanesWave(cur, xGm, stUb, stepUb, D0, D1, D2, S0, elemBytes, planeInFull,
                                          spanPlaneB, spanBlk, dstGapBlk, vorCap, bLast, UB_IN0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        bool hasNextB = (cur.pCur < cur.pEnd);
        ProcessVorPlaneSlot<1u, UB_IN1, UB_OUT1>(yGm, pB, take1, S1, rowBytes, planeOutB,
                                                 dstRepBlk, srcRepBlk, vorHi2, vorLo2, iter, hasNextB);
        if (!hasNextA) {
            break;
        }
        pA = nextPA; take0 = nextTake0; ++iter;
    }
}

static __attribute__((noinline)) __aicore__ void RunVorPlanesGeneralCold(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes,
    uint32_t pStart, uint32_t pCnt, uint32_t b, uint32_t bLast, uint32_t x0, uint32_t vorCap)
{
    uint32_t rowBytes = S2 * elemBytes, srcRowBytes = D2 * elemBytes, planeOutB = S1 * rowBytes;
    uint64_t vorHi2 = 0ULL, vorLo2 = ~0ULL;
    SetupVorRowMask(rowBytes, vorHi2, vorLo2);

    uint32_t spanPlaneB = ((S1 - 1u) * D2 + S2) * elemBytes, planeInFull = S1 * srcRowBytes;
    uint16_t spanBlk = static_cast<uint16_t>(spanPlaneB >> 5);
    uint16_t dstGapBlk = static_cast<uint16_t>((srcRowBytes - rowBytes) >> 5);
    uint8_t srcRepBlk = static_cast<uint8_t>(srcRowBytes >> 5), dstRepBlk = static_cast<uint8_t>(rowBytes >> 5);

    VorWaveCursor cur;
    cur.pCur = pStart; cur.pEnd = pStart + pCnt; cur.b = b; cur.x0 = x0;
    InitVorBatchState(cur, stUb, stepUb, D0, D1, D2, elemBytes, spanPlaneB, x0);

    uint32_t pA = cur.pCur;
    uint32_t take0 = LoadVorPlanesWave(cur, xGm, stUb, stepUb, D0, D1, D2, S0, elemBytes, planeInFull,
                                       spanPlaneB, spanBlk, dstGapBlk, vorCap, bLast, 0u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RunVorPlanesGeneralLoop(cur, xGm, stUb, stepUb, yGm, D0, D1, D2, S0, S1, elemBytes,
                            rowBytes, planeInFull, planeOutB, spanPlaneB, spanBlk, dstGapBlk,
                            dstRepBlk, srcRepBlk, vorHi2, vorLo2, vorCap, bLast, pA, take0);
    set_vector_mask(~0ULL, ~0ULL);
}

struct VorPlaneMetaCtx {
    WorkSlice32 ws;
    PackedDims d;
    PackedSliceBF s;
    uint32_t b;
    uint32_t bLast;
    uint32_t x0;
    uint32_t elemBytes;
    uint32_t alignMask;
    __gm__ const uint8_t* xGm;
    __gm__ uint8_t* yGm;
    __ubuf__ const int32_t* stUb;
    __ubuf__ const int32_t* stepUb;
};

static __aicore__ __attribute__((always_inline)) inline bool PrepareVorPlaneMeta(
    VorPlaneMetaCtx& m, GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint64_t work)
{
    m.ws = SplitWork16(work, static_cast<uint32_t>(AscendC::GetBlockIdx()));
    if (m.ws.cnt == 0u) {
        return false;
    }
    m.s = UnpackS012BF(s012bf);
    constexpr uint32_t UB_ST = 193536u, UB_STEP = 194048u;
    LoadMetaFast32(UB_ST, UB_STEP, starts, steps, m.s.b);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    ResolvePlaneBatchRange(m.s.b, m.s.s0, m.ws.start, m.ws.cnt, m.b, m.bLast, m.x0);
    m.xGm = reinterpret_cast<__gm__ const uint8_t*>(x);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint32_t elemShift = 2u - ((m.s.flags >> 1) & 1u);
    m.elemBytes = 1u << elemShift;
    m.alignMask = (32u >> elemShift) - 1u;
    m.d = UnpackD012(d012);
    m.yGm = reinterpret_cast<__gm__ uint8_t*>(ApplyOutCacheHint(y, m.s.flags));
    m.stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    m.stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    return true;
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

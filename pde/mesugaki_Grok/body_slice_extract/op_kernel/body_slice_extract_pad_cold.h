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

#include "body_slice_extract_dma.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

struct PadPartialBatchInfo {
    Axis32 ax;
    Axis32 ay;
    Axis32 az;
    bool yzValid;
    bool tz1PosY;
    bool canBulkVor;
    uint32_t yLo;
    uint32_t yCnt;
    uint32_t zLo;
    uint32_t zCnt;
    uint32_t zBytes;
    uint32_t zPitch;
    uint32_t zLoB;
    uint32_t srcGapB;
    uint16_t dstGapBlk;
    uint32_t bulkSpanB;
    uint64_t vorHi;
    uint64_t vorLo;
};

static __aicore__ __attribute__((always_inline)) inline void InitPadPartialFastFlags(
    PadPartialBatchInfo& info, uint32_t D2, uint32_t elemBytes, uint32_t rowBytes, uint32_t srcRowBytes)
{
    uint64_t gap64 = (info.ay.step > 0)
        ? (static_cast<uint64_t>(D2) * static_cast<uint64_t>(info.ay.step) - info.zCnt) * elemBytes : 0ULL;
    info.tz1PosY = info.yzValid && (info.az.step == 1) &&
                   (info.yCnt == 1u || (info.ay.step > 0 && gap64 <= 0xFFFFFFFFULL));
    info.srcGapB = (info.tz1PosY && info.yCnt > 1u) ? static_cast<uint32_t>(gap64) : 0u;
    info.dstGapBlk = (info.yCnt > 1u) ? static_cast<uint16_t>((rowBytes - info.zBytes) >> 5) : 0u;
    info.canBulkVor = info.tz1PosY && (info.ay.step == 1) && ((info.zLoB & 31u) == 0u) &&
                      ((info.zBytes & 31u) == 0u) && (info.zBytes <= 256u);
    info.bulkSpanB = info.canBulkVor ? ((info.yCnt - 1u) * srcRowBytes + info.zBytes) : 0u;
    info.vorHi = 0ULL;
    info.vorLo = ~0ULL;
    if (info.canBulkVor) {
        ComputeVorMask16(info.zBytes, info.vorHi, info.vorLo);
    }
}

static __aicore__ __attribute__((always_inline)) inline void InitPadPartialBatch(
    PadPartialBatchInfo& info, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t cb, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes, uint32_t rowBytes, uint32_t srcRowBytes)
{
    uint32_t jb = cb * 3u;
    info.ax = ComputeAxisLeaf32(stUb[jb + 0u], static_cast<int32_t>(S0), stepUb[jb + 0u], D0, false);
    info.ay = ComputeAxisLeaf32(stUb[jb + 1u], static_cast<int32_t>(S1), stepUb[jb + 1u], D1, false);
    info.az = ComputeAxisLeaf32(stUb[jb + 2u], static_cast<int32_t>(S2), stepUb[jb + 2u], D2, false);
    info.yzValid = (info.ay.hi > info.ay.lo) && (info.az.hi > info.az.lo);
    info.yLo = info.yzValid ? static_cast<uint32_t>(info.ay.lo) : 0u;
    info.yCnt = info.yzValid ? static_cast<uint32_t>(info.ay.hi - info.ay.lo) : 0u;
    info.zLo = info.yzValid ? static_cast<uint32_t>(info.az.lo) : 0u;
    info.zCnt = info.yzValid ? static_cast<uint32_t>(info.az.hi - info.az.lo) : 0u;
    info.zBytes = info.zCnt * elemBytes;
    info.zPitch = Align32(info.zBytes);
    info.zLoB = info.zLo * elemBytes;
    InitPadPartialFastFlags(info, D2, elemBytes, rowBytes, srcRowBytes);
}

static __aicore__ __attribute__((always_inline)) inline void CopyUb2DContigScalar(
    uint32_t ubIn, uint32_t ubOut, uint32_t yLo, uint32_t yCnt, uint32_t zCnt,
    uint32_t zPitch, uint32_t rowBytes, uint32_t zLoB, uint32_t elemBytes)
{
    if (elemBytes == 4u) {
#pragma clang loop unroll(disable)
        for (uint32_t ry = 0u; ry < yCnt; ++ry) {
            __ubuf__ const uint32_t* s32 = reinterpret_cast<__ubuf__ const uint32_t*>(ubIn + ry * zPitch);
            __ubuf__ uint32_t* d32 = reinterpret_cast<__ubuf__ uint32_t*>(ubOut + (yLo + ry) * rowBytes + zLoB);
#pragma clang loop unroll(disable)
            for (uint32_t rz = 0u; rz < zCnt; ++rz) {
                d32[rz] = s32[rz];
            }
        }
    } else {
#pragma clang loop unroll(disable)
        for (uint32_t ry = 0u; ry < yCnt; ++ry) {
            __ubuf__ const uint16_t* s16 = reinterpret_cast<__ubuf__ const uint16_t*>(ubIn + ry * zPitch);
            __ubuf__ uint16_t* d16 = reinterpret_cast<__ubuf__ uint16_t*>(ubOut + (yLo + ry) * rowBytes + zLoB);
#pragma clang loop unroll(disable)
            for (uint32_t rz = 0u; rz < zCnt; ++rz) {
                d16[rz] = s16[rz];
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunPadPartialBulkVor(
    __gm__ const uint8_t* xGm, uint64_t sOff, const PadPartialBatchInfo& info,
    uint32_t ubIn, uint32_t ubOut, uint32_t rowBytes, uint32_t planeOutB,
    uint32_t padWord, uint8_t dstRepBlk, uint8_t srcRepBlk, uint32_t slot)
{
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                    const_cast<__gm__ uint8_t*>(xGm + sOff),
                    0, 1, static_cast<uint16_t>(info.bulkSpanB >> 5), 0, 0);
    BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, slot);
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    FillUbPadExact(ubOut, planeOutB, padWord);
    pipe_barrier(PIPE_V);
    BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, slot);
    set_mask_norm();
    set_vector_mask(info.vorHi, info.vorLo);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(ubOut + info.yLo * rowBytes + info.zLoB),
        reinterpret_cast<__ubuf__ uint16_t*>(ubIn),
        reinterpret_cast<__ubuf__ uint16_t*>(ubIn),
        static_cast<uint8_t>(info.yCnt), 1, 1, 1, dstRepBlk, srcRepBlk, srcRepBlk);
    set_vector_mask(~0ULL, ~0ULL);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
}

static __aicore__ __attribute__((always_inline)) inline void RunPadPartialTz1PosY(
    __gm__ const uint8_t* xGm, const PadPartialBatchInfo& info, uint32_t cb, uint32_t curX,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t elemBytes, uint32_t rowBytes, uint32_t planeOutB,
    uint32_t padWord, uint8_t dstRepBlk, uint8_t srcRepBlk, uint32_t ubIn, uint32_t ubOut, uint32_t slot)
{
    int32_t ix = info.ax.start + static_cast<int32_t>(curX) * info.ax.step;
    int32_t iy0 = info.ay.start + info.ay.lo * info.ay.step;
    int32_t iz0 = info.az.start + info.az.lo;
    uint64_t sOff = SrcElemOff4(D0, D1, D2, cb, ix, iy0, iz0) * elemBytes;
    if (info.canBulkVor && ((static_cast<uint32_t>(sOff) & 31u) == 0u) && info.bulkSpanB <= 55296u) {
        RunPadPartialBulkVor(xGm, sOff, info, ubIn, ubOut, rowBytes, planeOutB, padWord, dstRepBlk, srcRepBlk, slot);
        return;
    }
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    FillUbPadExact(ubOut, planeOutB, padWord);
    bool direct2D = (((info.zLoB | info.zBytes | static_cast<uint32_t>(sOff) | info.srcGapB) & 31u) == 0u) &&
                    ((info.srcGapB >> 5) <= 65535u) && (((rowBytes - info.zBytes) >> 5) <= 65535u);
    if (direct2D) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubOut + info.yLo * rowBytes + info.zLoB),
                        const_cast<__gm__ uint8_t*>(xGm + sOff),
                        0, static_cast<uint16_t>(info.yCnt), static_cast<uint16_t>(info.zBytes >> 5),
                        static_cast<uint16_t>(info.srcGapB >> 5), info.dstGapBlk);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        return;
    }
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
    CopyGmToUbAlign2D(ubIn, xGm + sOff, static_cast<uint16_t>(info.yCnt), info.zBytes, info.srcGapB, elemBytes);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    CopyUb2DContigScalar(ubIn, ubOut, info.yLo, info.yCnt, info.zCnt, info.zPitch, rowBytes, info.zLoB, elemBytes);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
    BODY_SET_FLAG01(PIPE_S, PIPE_MTE3, slot);
    BODY_WAIT_FLAG01(PIPE_S, PIPE_MTE3, slot);
}

static __aicore__ __attribute__((always_inline)) inline void CopyPadRowStridedScalar(
    uint32_t ubIn, uint32_t ubOutRow, uint32_t zCnt, int32_t iz, int32_t zStep, uint32_t elemBytes)
{
    if (elemBytes == 4u) {
        __ubuf__ const uint32_t* s32 = reinterpret_cast<__ubuf__ const uint32_t*>(ubIn);
        __ubuf__ uint32_t* d32 = reinterpret_cast<__ubuf__ uint32_t*>(ubOutRow);
#pragma clang loop unroll(disable)
        for (uint32_t rz = 0u; rz < zCnt; ++rz) {
            d32[rz] = s32[static_cast<uint32_t>(iz)];
            iz += zStep;
        }
    } else {
        __ubuf__ const uint16_t* s16 = reinterpret_cast<__ubuf__ const uint16_t*>(ubIn);
        __ubuf__ uint16_t* d16 = reinterpret_cast<__ubuf__ uint16_t*>(ubOutRow);
#pragma clang loop unroll(disable)
        for (uint32_t rz = 0u; rz < zCnt; ++rz) {
            d16[rz] = s16[static_cast<uint32_t>(iz)];
            iz += zStep;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunPadPartialGeneral(
    __gm__ const uint8_t* xGm, const PadPartialBatchInfo& info, uint32_t cb, uint32_t curX,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t elemBytes, uint32_t rowBytes, uint32_t planeOutB,
    uint32_t padWord, uint16_t srcRowBlk, uint32_t ubIn, uint32_t ubOut, uint32_t slot)
{
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    FillUbPadExact(ubOut, planeOutB, padWord);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
    int32_t ix = info.ax.start + static_cast<int32_t>(curX) * info.ax.step;
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
#pragma clang loop unroll(disable)
    for (uint32_t ry = 0u; ry < info.yCnt; ++ry) {
        int32_t iy = info.ay.start + (info.ay.lo + static_cast<int32_t>(ry)) * info.ay.step;
        uint64_t rowOff = SrcElemOff4(D0, D1, D2, cb, ix, iy, 0) * elemBytes;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubIn),
                        const_cast<__gm__ uint8_t*>(xGm + rowOff), 0, 1, srcRowBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        int32_t iz = info.az.start + info.az.lo * info.az.step;
        CopyPadRowStridedScalar(ubIn, ubOut + (info.yLo + ry) * rowBytes + info.zLoB,
                                info.zCnt, iz, info.az.step, elemBytes);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
    }
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
    BODY_SET_FLAG01(PIPE_S, PIPE_MTE3, slot);
    BODY_WAIT_FLAG01(PIPE_S, PIPE_MTE3, slot);
}

static __aicore__ __attribute__((always_inline)) inline void RunPadPartialOnePlane(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, const PadPartialBatchInfo& info,
    uint32_t cb, uint32_t curX, uint32_t pCur, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t elemBytes, uint32_t rowBytes, uint32_t planeOutB, uint16_t planeOutBlk, uint16_t srcRowBlk,
    uint32_t padWord, uint8_t dstRepBlk, uint8_t srcRepBlk, uint32_t slot)
{
    constexpr uint32_t UB_OUT0 = 0u, UB_OUT1 = 33024u, UB_IN0 = 66048u, UB_IN1 = 129536u;
    uint32_t ubOut = (slot == 0u) ? UB_OUT0 : UB_OUT1;
    uint32_t ubIn = (slot == 0u) ? UB_IN0 : UB_IN1;
    bool validPlane = info.yzValid && (static_cast<int32_t>(curX) >= info.ax.lo) &&
                      (static_cast<int32_t>(curX) < info.ax.hi);
    if (!validPlane) {
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
        FillUbPadExact(ubOut, planeOutB, padWord);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
    } else if (info.tz1PosY) {
        RunPadPartialTz1PosY(xGm, info, cb, curX, D0, D1, D2, elemBytes, rowBytes, planeOutB,
                             padWord, dstRepBlk, srcRepBlk, ubIn, ubOut, slot);
    } else {
        RunPadPartialGeneral(xGm, info, cb, curX, D0, D1, D2, elemBytes, rowBytes, planeOutB,
                             padWord, srcRowBlk, ubIn, ubOut, slot);
    }
    copy_ubuf_to_gm(yGm + static_cast<uint64_t>(pCur) * planeOutB,
                    reinterpret_cast<__ubuf__ uint8_t*>(ubOut), 0, 1, planeOutBlk, 0, 0);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
}

static __attribute__((noinline)) __aicore__ void RunPadPartialPlanesCold(
    __gm__ const uint8_t* xGm, __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    __gm__ uint8_t* yGm, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t elemBytes, uint32_t padWord,
    uint32_t pStart, uint32_t pCnt, uint32_t b, uint32_t x0)
{
    uint32_t rowBytes = S2 * elemBytes, srcRowBytes = D2 * elemBytes, planeOutB = S1 * rowBytes;
    uint16_t planeOutBlk = static_cast<uint16_t>(planeOutB >> 5);
    uint16_t srcRowBlk = static_cast<uint16_t>(srcRowBytes >> 5);
    uint8_t srcRepBlk = static_cast<uint8_t>(srcRowBytes >> 5);
    uint8_t dstRepBlk = static_cast<uint8_t>(rowBytes >> 5);

    InitV23Flags();
    uint32_t slot = 0u, pCur = pStart, pEnd = pStart + pCnt, cb = b, cx = x0;
#pragma clang loop unroll(disable)
    while (pCur < pEnd) {
        PadPartialBatchInfo info;
        InitPadPartialBatch(info, stUb, stepUb, cb, D0, D1, D2, S0, S1, S2, elemBytes, rowBytes, srcRowBytes);
        uint32_t remB = S0 - cx;
        uint32_t takeB = (pEnd - pCur < remB) ? (pEnd - pCur) : remB;
#pragma clang loop unroll(disable)
        for (uint32_t k = 0u; k < takeB; ++k) {
            RunPadPartialOnePlane(xGm, yGm, info, cb, cx + k, pCur, D0, D1, D2, elemBytes,
                                  rowBytes, planeOutB, planeOutBlk, srcRowBlk, padWord, dstRepBlk, srcRepBlk, slot);
            slot ^= 1u;
            ++pCur;
        }
        cx = 0u;
        ++cb;
    }
    DrainV23Flags();
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

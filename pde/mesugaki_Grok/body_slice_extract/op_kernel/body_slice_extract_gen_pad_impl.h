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

static __aicore__ __attribute__((always_inline)) inline bool CheckGenFastSmallPlanePad(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb, const MainPlan& p)
{
    for (uint32_t b = 0u; b < p.B; ++b) {
        uint32_t j = b * 3u;
        int32_t ty = stepUb[j + 1u], tz = stepUb[j + 2u];
        if (tz != 1 || (p.S1 > 1u && ty <= 0)) {
            return false;
        }
        Axis32 az = ComputeAxisLeaf32(stUb[j + 2u], static_cast<int32_t>(p.S2), tz, p.D2, false);
        if (az.hi > az.lo && az.lo > 0) {
            return false;
        }
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void GenFastPadFullZPlane(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstPtr, uint64_t sOff,
    uint32_t ubOut, uint32_t yLo, uint32_t yCnt, uint32_t S1, uint32_t rowBytes,
    uint32_t zBytes, uint32_t srcGap, uint32_t planeB32, uint32_t elemBytes, uint32_t padWord, uint32_t slot)
{
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    if (yLo > 0u) {
        FillUbPadExact(ubOut, yLo * rowBytes, padWord);
    }
    if (yLo + yCnt < S1) {
        FillUbPadExact(ubOut + (yLo + yCnt) * rowBytes, (S1 - yLo - yCnt) * rowBytes, padWord);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    __gm__ const uint8_t* sp = xGm + sOff;
    if (srcGap == 0u && ((reinterpret_cast<uint64_t>(sp) & 31ULL) == 0ULL)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubOut + yLo * rowBytes),
                        const_cast<__gm__ uint8_t*>(sp), 0, 1, static_cast<uint16_t>((yCnt * zBytes) >> 5), 0, 0);
    } else if (((reinterpret_cast<uint64_t>(sp) | srcGap) & 31ULL) == 0ULL && (srcGap >> 5) <= 65535u) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubOut + yLo * rowBytes),
                        const_cast<__gm__ uint8_t*>(sp), 0, static_cast<uint16_t>(yCnt),
                        static_cast<uint16_t>(zBytes >> 5), static_cast<uint16_t>(srcGap >> 5), 0);
    } else {
        CopyGmToUbAlign2D(ubOut + yLo * rowBytes, sp, static_cast<uint16_t>(yCnt), zBytes, srcGap, elemBytes);
    }
    BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
    BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
    copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(ubOut),
                    0, 1, static_cast<uint16_t>(planeB32 >> 5), 0, 0);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
}

static __aicore__ __attribute__((always_inline)) inline void GenFastPadPartialZPlane(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstPtr, uint64_t sOff, const MainPlan& p,
    const Axis32& ay, uint32_t ubIn, uint32_t ubOut, uint32_t yLo, uint32_t yCnt, uint32_t zCnt,
    uint32_t zBytes, uint32_t zPitch, uint32_t srcGap, uint32_t rowBytes, uint32_t srcRowBytes,
    uint32_t planeB32, uint32_t elemBytes, bool d2Al32, uint32_t slot)
{
    uint64_t span1D = (static_cast<uint64_t>(yCnt - 1u) * p.D2 + zCnt) * elemBytes;
    bool use1DBulk = (ay.step == 1) && d2Al32 && (p.D2 <= 2u * zCnt) && (span1D <= 32768ULL);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
    if (use1DBulk) {
        CopyGmToUb1D(ubIn, xGm + sOff, static_cast<uint32_t>(span1D), elemBytes);
    } else {
        CopyGmToUbAlign2D(ubIn, xGm + sOff, static_cast<uint16_t>(yCnt), zBytes, srcGap, elemBytes);
    }
    BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, slot);
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    FillUbPadExact(ubOut, planeB32, p.padWord);
    pipe_barrier(PIPE_V);
    BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, slot);

    uint64_t mHi = 0ULL, mLo = ~0ULL;
    ComputeVorMask16(zBytes, mHi, mLo);
    set_vector_mask(mHi, mLo);
    uint32_t inRowStride = use1DBulk ? srcRowBytes : zPitch;
    uint8_t sRep = static_cast<uint8_t>(inRowStride >> 5), dRep = static_cast<uint8_t>(rowBytes >> 5);
    uint32_t remY = yCnt, cIn = ubIn, cOut = ubOut + yLo * rowBytes;
    while (remY > 0u) {
        uint32_t r = (remY > 255u) ? 255u : remY;
        vor(reinterpret_cast<__ubuf__ uint16_t*>(cOut), reinterpret_cast<__ubuf__ uint16_t*>(cIn),
            reinterpret_cast<__ubuf__ uint16_t*>(cIn), static_cast<uint8_t>(r), 1, 1, 1, dRep, sRep, sRep);
        cIn += r * inRowStride;
        cOut += r * rowBytes;
        remY -= r;
    }
    set_vector_mask(~0ULL, ~0ULL);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
    copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(ubOut),
                    0, 1, static_cast<uint16_t>(planeB32 >> 5), 0, 0);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
}

static __aicore__ __attribute__((always_inline)) inline void GenFastPadOnePlane(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstPtr, const MainPlan& p,
    const Axis32& ax, const Axis32& ay, const Axis32& az, uint32_t b, uint32_t x0,
    uint32_t rowBytes, uint32_t srcRowBytes, uint32_t planeB32, uint32_t elemBytes, bool d2Al32, uint32_t slot)
{
    constexpr uint32_t UB_IN0 = 0u, UB_OUT0 = 33024u, UB_IN1 = 66048u, UB_OUT1 = 99072u;
    uint32_t ubIn = (slot == 0u) ? UB_IN0 : UB_IN1;
    uint32_t ubOut = (slot == 0u) ? UB_OUT0 : UB_OUT1;
    bool validPlane = (static_cast<int32_t>(x0) >= ax.lo) && (static_cast<int32_t>(x0) < ax.hi) &&
                      (ay.hi > ay.lo) && (az.hi > az.lo);
    uint32_t yLo = validPlane ? static_cast<uint32_t>(ay.lo) : 0u;
    uint32_t yHi = validPlane ? static_cast<uint32_t>(ay.hi) : 0u;
    yHi = (yHi > p.S1) ? p.S1 : yHi;
    uint32_t yCnt = (yHi > yLo) ? (yHi - yLo) : 0u;
    uint32_t zCnt = validPlane ? static_cast<uint32_t>(az.hi) : 0u;
    zCnt = (zCnt > p.S2) ? p.S2 : zCnt;
    if (!validPlane || yCnt == 0u || zCnt == 0u) {
        BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
        FillUbPadExact(ubOut, planeB32, p.padWord);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
        copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(ubOut),
                        0, 1, static_cast<uint16_t>(planeB32 >> 5), 0, 0);
        BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
        return;
    }
    uint32_t zBytes = zCnt * elemBytes, zPitch = Align32(zBytes);
    int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
    int32_t iy0 = ay.start + ay.lo * ay.step;
    uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, iy0, az.start) * elemBytes;
    uint32_t srcGap = (yCnt <= 1u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(p.D2) * static_cast<uint64_t>(ay.step) - zCnt) * elemBytes);
    if (zCnt == p.S2) {
        GenFastPadFullZPlane(xGm, dstPtr, sOff, ubOut, yLo, yCnt, p.S1, rowBytes, zBytes, srcGap, planeB32, elemBytes, p.padWord, slot);
    } else {
        GenFastPadPartialZPlane(xGm, dstPtr, sOff, p, ay, ubIn, ubOut, yLo, yCnt, zCnt, zBytes, zPitch,
                                srcGap, rowBytes, srcRowBytes, planeB32, elemBytes, d2Al32, slot);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadGenPadBatchAxes(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t b, const MainPlan& p, Axis32& ax, Axis32& ay, Axis32& az)
{
    uint32_t jb = b * 3u;
    ax = ComputeAxisLeaf32(stUb[jb + 0u], static_cast<int32_t>(p.S0), stepUb[jb + 0u], p.D0, false);
    ay = ComputeAxisLeaf32(stUb[jb + 1u], static_cast<int32_t>(p.S1), stepUb[jb + 1u], p.D1, false);
    az = ComputeAxisLeaf32(stUb[jb + 2u], static_cast<int32_t>(p.S2), stepUb[jb + 2u], p.D2, false);
}

static __aicore__ __attribute__((always_inline)) inline void RunGenFastSmallPlanePadLoop(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    const MainPlan& p, uint32_t elemBytes, uint32_t rowBytes, uint32_t planeB32, uint32_t pStart, uint32_t pCnt)
{
    uint32_t srcRowBytes = p.D2 * elemBytes;
    bool d2Al32 = ((srcRowBytes & 31u) == 0u) && ((srcRowBytes >> 5) <= 255u);
    InitV23Flags();
    uint32_t b = 0u, x0 = pStart;
    while (x0 >= p.S0) {
        x0 -= p.S0;
        ++b;
    }
    Axis32 ax, ay, az;
    LoadGenPadBatchAxes(stUb, stepUb, b, p, ax, ay, az);
    uint32_t slot = 0u;
    for (uint32_t pi = 0u; pi < pCnt; ++pi) {
        GenFastPadOnePlane(xGm, yGm + static_cast<uint64_t>(pStart + pi) * planeB32, p, ax, ay, az, b, x0,
                           rowBytes, srcRowBytes, planeB32, elemBytes, d2Al32, slot);
        slot ^= 1u;
        ++x0;
        if (x0 == p.S0) {
            x0 = 0u;
            ++b;
            if (b < p.B) {
                LoadGenPadBatchAxes(stUb, stepUb, b, p, ax, ay, az);
            }
        }
    }
    DrainV23Flags();
}

static __aicore__ __attribute__((always_inline)) inline bool TryRunGenFastSmallPlanePad(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, GM_ADDR starts, GM_ADDR steps,
    const MainPlan& p, uint32_t elemBytes, uint32_t rowBytes, uint64_t planeOutBytes, uint32_t id, uint32_t cores)
{
    if (p.B > 8u || (rowBytes & 31u) != 0u || rowBytes > 256u || planeOutBytes > 32768ULL ||
        p.S1 > 4095u || (reinterpret_cast<uint64_t>(yGm) & 31ULL) != 0ULL) {
        return false;
    }
    constexpr uint32_t UB_ST = 192000u, UB_STEP = 192512u;
    LoadMetaNat32(UB_ST, UB_STEP, starts, steps, p.B);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    if (!CheckGenFastSmallPlanePad(stUb, stepUb, p)) {
        return false;
    }
    uint32_t totalPlanes = p.B * p.S0;
    uint32_t pPer = totalPlanes / cores, pRem = totalPlanes % cores;
    uint32_t pStart = id * pPer + (id < pRem ? id : pRem);
    uint32_t pCnt = pPer + (id < pRem ? 1u : 0u);
    if (pCnt > 0u) {
        RunGenFastSmallPlanePadLoop(xGm, yGm, stUb, stepUb, p, elemBytes, rowBytes,
                                    static_cast<uint32_t>(planeOutBytes), pStart, pCnt);
    }
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void PadGenLargeRowSlotMargins(
    uint32_t ubSlot, uint32_t outBytes, uint32_t rowBytes, uint32_t takeY,
    uint32_t yValStart, uint32_t yValEnd, uint32_t padWord, bool fullZ, uint32_t slot)
{
    if (fullZ && yValStart == 0u && yValEnd == takeY) {
        return;
    }
    if (!fullZ) {
        FillUbPadExact(ubSlot, outBytes, padWord);
    } else {
        if (yValStart > 0u) {
            FillUbPadExact(ubSlot, yValStart * rowBytes, padWord);
        }
        if (yValEnd < takeY) {
            FillUbPadExact(ubSlot + yValEnd * rowBytes, (takeY - yValEnd) * rowBytes, padWord);
        }
    }
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
}

static __aicore__ __attribute__((always_inline)) inline void ComputeGenLargeRowValidY(
    bool validX, uint32_t y0, uint32_t takeY, const Axis32& ay, uint32_t& yValStart, uint32_t& yValEnd)
{
    yValStart = 0u;
    yValEnd = 0u;
    if (!validX) {
        return;
    }
    int32_t vLo = (static_cast<int32_t>(y0) > ay.lo) ? static_cast<int32_t>(y0) : ay.lo;
    int32_t vHi = (static_cast<int32_t>(y0 + takeY) < ay.hi) ? static_cast<int32_t>(y0 + takeY) : ay.hi;
    if (vHi > vLo) {
        yValStart = static_cast<uint32_t>(vLo - static_cast<int32_t>(y0));
        yValEnd = static_cast<uint32_t>(vHi - static_cast<int32_t>(y0));
    }
}

static __aicore__ __attribute__((always_inline)) inline void GenLargeRowPadOneSlot(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b, const MainPlan& p,
    const Axis32& ax, const Axis32& ay, int32_t srcZ0, uint32_t zLoBytes, uint32_t rowBytes,
    uint32_t elemBytes, uint16_t lenBlk, uint16_t srcGapBlk, uint16_t dstGapBlk, bool fullZ,
    uint64_t rCur, uint32_t x0, uint32_t y0, uint32_t takeY, uint32_t slot)
{
    constexpr uint32_t UB_S0 = 0u, UB_S1 = 86016u;
    uint32_t ubSlot = (slot == 0u) ? UB_S0 : UB_S1;
    uint32_t outBytes = takeY * rowBytes;
    bool validX = (static_cast<int32_t>(x0) >= ax.lo) && (static_cast<int32_t>(x0) < ax.hi);
    uint32_t yValStart = 0u, yValEnd = 0u;
    ComputeGenLargeRowValidY(validX, y0, takeY, ay, yValStart, yValEnd);
    uint32_t yValCnt = yValEnd - yValStart;
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    if (yValCnt == 0u) {
        FillUbPadExact(ubSlot, outBytes, p.padWord);
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
    } else {
        PadGenLargeRowSlotMargins(ubSlot, outBytes, rowBytes, takeY, yValStart, yValEnd, p.padWord, fullZ, slot);
        int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
        int32_t iy0 = ay.start + static_cast<int32_t>(y0 + yValStart) * ay.step;
        uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, iy0, srcZ0) * elemBytes;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubSlot + yValStart * rowBytes + zLoBytes),
                        const_cast<__gm__ uint8_t*>(xGm + sOff),
                        0, static_cast<uint16_t>(yValCnt), lenBlk, srcGapBlk, dstGapBlk);
        BODY_SET_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
        BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_MTE3, slot);
    }
    copy_ubuf_to_gm(dstBatch + rCur * rowBytes, reinterpret_cast<__ubuf__ uint8_t*>(ubSlot),
                    0, 1, static_cast<uint16_t>(outBytes >> 5), 0, 0);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
}

static __aicore__ __attribute__((always_inline)) inline void RunGenLargeRowPadLoop(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b, const MainPlan& p,
    const Axis32& ax, const Axis32& ay, int32_t srcZ0, uint32_t zLoBytes, uint32_t rowBytes,
    uint32_t elemBytes, uint16_t lenBlk, uint16_t srcGapBlk, uint16_t dstGapBlk, bool fullZ,
    uint32_t rowsPerSlot, uint64_t rStart, uint64_t rCnt)
{
    uint32_t x0 = static_cast<uint32_t>(rStart / p.S1);
    uint32_t y0 = static_cast<uint32_t>(rStart - static_cast<uint64_t>(x0) * p.S1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    uint32_t slot = 0u;
    uint64_t rCur = rStart, rEnd = rStart + rCnt;
#pragma clang loop unroll(disable)
    while (rCur < rEnd) {
        uint32_t take = (rEnd - rCur < rowsPerSlot) ? static_cast<uint32_t>(rEnd - rCur) : rowsPerSlot;
        uint32_t takeY = (p.S1 - y0 < take) ? (p.S1 - y0) : take;
        GenLargeRowPadOneSlot(xGm, dstBatch, b, p, ax, ay, srcZ0, zLoBytes, rowBytes, elemBytes,
                              lenBlk, srcGapBlk, dstGapBlk, fullZ, rCur, x0, y0, takeY, slot);
        slot ^= 1u;
        rCur += takeY;
        y0 += takeY;
        if (y0 == p.S1) {
            y0 = 0u;
            ++x0;
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline bool TryRunGenLargeRowPad(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* dstBatch, uint32_t b, const MainPlan& p,
    const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t rowBytes, uint32_t id, uint32_t cores)
{
    constexpr uint32_t SLOT_BYTES = 81920u;
    if (az.step != 1 || (p.S1 > 1u && ay.step <= 0) || (rowBytes & 31u) != 0u || rowBytes > SLOT_BYTES ||
        ((reinterpret_cast<uint64_t>(xGm) | reinterpret_cast<uint64_t>(dstBatch)) & 31ULL) != 0ULL) {
        return false;
    }
    uint32_t zLo = static_cast<uint32_t>(az.lo), zHi = static_cast<uint32_t>(az.hi);
    uint32_t zCnt = zHi - zLo, zLoBytes = zLo * elemBytes, zBytes = zCnt * elemBytes;
    int32_t srcZ0 = az.start + az.lo;
    uint64_t srcGapBytes = (p.S1 == 1u) ? 0ULL : (static_cast<uint64_t>(p.D2) * static_cast<uint64_t>(ay.step) - zCnt) * elemBytes;
    uint32_t dstGapUb = rowBytes - zBytes;
    uint64_t alignMask = static_cast<uint64_t>(zLoBytes | zBytes) | srcGapBytes |
                         (static_cast<uint64_t>(p.D2) * elemBytes) | (static_cast<uint64_t>(srcZ0) * elemBytes);
    if ((alignMask & 31ULL) != 0ULL || (srcGapBytes >> 5) > 65535ULL || (dstGapUb >> 5) > 65535u) {
        return false;
    }
    uint32_t rowsPerSlot = SLOT_BYTES / rowBytes;
    rowsPerSlot = (rowsPerSlot > 4095u) ? 4095u : ((rowsPerSlot == 0u) ? 1u : rowsPerSlot);
    uint64_t totalRowsB = static_cast<uint64_t>(p.S0) * p.S1;
    uint64_t rPer = totalRowsB / cores, rRem = totalRowsB % cores;
    uint64_t rStart = static_cast<uint64_t>(id) * rPer + (id < rRem ? id : rRem);
    uint64_t rCnt = rPer + (id < rRem ? 1ULL : 0ULL);
    if (rCnt > 0ULL) {
        RunGenLargeRowPadLoop(xGm, dstBatch, b, p, ax, ay, srcZ0, zLoBytes, rowBytes, elemBytes,
                              static_cast<uint16_t>(zBytes >> 5), static_cast<uint16_t>(srcGapBytes >> 5),
                              static_cast<uint16_t>(dstGapUb >> 5), (zLo == 0u && zHi == p.S2), rowsPerSlot, rStart, rCnt);
    }
    return true;
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

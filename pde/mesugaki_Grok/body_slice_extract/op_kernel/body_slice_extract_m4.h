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

struct M4ZTileCfg {
    uint32_t z0;
    uint32_t width;
    uint32_t rowBytes;
    uint32_t outPitch;
    uint32_t dstGapBytes;
    int32_t zFirst;
    int32_t zLast;
    uint32_t zCnt;
    uint32_t spanElems;
    uint32_t spanBytes;
    uint32_t spanPitch;
    uint32_t spacing;
    uint32_t tileRows;
    uint32_t yTiles;
    uint32_t mapReps;
    int32_t lowZ;
    uint64_t srcGap2D;
    bool zAllPad;
    bool hasZPad;
    bool can2DLoad;
    bool useSpan;
};

static __aicore__ __attribute__((always_inline)) inline void InitM4ZTileRows(
    M4ZTileCfg& c, const MainPlan& p, const Axis32& ay, const Axis32& az, uint32_t elemBytes, bool useSpan)
{
    constexpr uint32_t OUT_SLOT_B = 24576u;
    uint32_t maxRowsSpan = (65536u - 32u) / c.spanPitch;
    uint32_t maxRowsOut = OUT_SLOT_B / c.outPitch;
    uint32_t tr = (maxRowsSpan < maxRowsOut) ? maxRowsSpan : maxRowsOut;
    tr = (tr > p.S1) ? p.S1 : tr;
    tr = (tr > 4095u) ? 4095u : tr;
    c.tileRows = (tr == 0u) ? 1u : tr;
    c.yTiles = (p.S1 + c.tileRows - 1u) / c.tileRows;
    c.mapReps = (c.width + 63u) >> 6;
    c.lowZ = c.zAllPad ? 0 : ((az.step > 0) ? (az.start + c.zFirst * az.step) : (az.start + (c.zLast - 1) * az.step));
    c.srcGap2D = (useSpan && ay.step > 0 && !c.zAllPad)
        ? (static_cast<uint64_t>(p.D2) * static_cast<uint64_t>(ay.step) - c.spanElems) * elemBytes
        : 0ULL;
    c.can2DLoad = useSpan && (ay.step > 0) && (c.srcGap2D <= 0xFFFFFFFFULL);
}

static __aicore__ __attribute__((always_inline)) inline void InitM4ZTileCfg(
    M4ZTileCfg& c, const MainPlan& p, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t stride, bool useSpan, uint32_t z0, uint32_t zTileMax)
{
    c.z0 = z0;
    c.useSpan = useSpan;
    c.width = (p.S2 - z0 < zTileMax) ? (p.S2 - z0) : zTileMax;
    c.rowBytes = c.width * elemBytes;
    c.outPitch = Align32(c.rowBytes);
    c.dstGapBytes = (p.S2 - c.width) * elemBytes;
    c.zFirst = (static_cast<int32_t>(z0) > az.lo) ? static_cast<int32_t>(z0) : az.lo;
    c.zLast = (static_cast<int32_t>(z0 + c.width) < az.hi) ? static_cast<int32_t>(z0 + c.width) : az.hi;
    c.zAllPad = (c.zLast <= c.zFirst);
    c.hasZPad = (!c.zAllPad) && ((c.zFirst > static_cast<int32_t>(z0)) || (c.zLast < static_cast<int32_t>(z0 + c.width)));
    c.zCnt = c.zAllPad ? 0u : static_cast<uint32_t>(c.zLast - c.zFirst);
    c.spanElems = c.zAllPad ? 0u : ((c.zCnt - 1u) * stride + 1u);
    c.spanBytes = useSpan ? (c.spanElems * elemBytes) : elemBytes;
    c.spanPitch = c.zAllPad ? 32u : (useSpan ? Align32(c.spanBytes) : (c.zCnt * 32u));
    c.spacing = useSpan ? (stride * elemBytes) : 32u;
    InitM4ZTileRows(c, p, ay, az, elemBytes, useSpan);
}

static __aicore__ __attribute__((always_inline)) inline void BuildM4GatherMap(
    const M4ZTileCfg& c, const Axis32& az, uint32_t ubMapBase, uint32_t ubDelta)
{
    if (c.zAllPad) {
        return;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    __ubuf__ uint32_t* mBase = reinterpret_cast<__ubuf__ uint32_t*>(ubMapBase);
    __ubuf__ uint32_t* mDelta = reinterpret_cast<__ubuf__ uint32_t*>(ubDelta);
    for (uint32_t k = 0u; k < c.width; ++k) {
        int32_t at = static_cast<int32_t>(c.z0 + k);
        if (at >= c.zFirst && at < c.zLast) {
            uint32_t rank = static_cast<uint32_t>(az.step > 0 ? (at - c.zFirst) : (c.zLast - 1 - at));
            mBase[k] = (c.hasZPad ? 32u : 0u) + rank * c.spacing;
            mDelta[k] = c.spanPitch;
        } else {
            mBase[k] = 0u;
            mDelta[k] = 0u;
        }
    }
    for (uint32_t k = c.width; k < (c.mapReps << 6); ++k) {
        mBase[k] = 0u;
        mDelta[k] = 0u;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void LoadM4SpanTile(
    __gm__ const uint8_t* xGm, uint32_t b, const MainPlan& p, const Axis32& ay,
    const M4ZTileCfg& c, uint32_t elemBytes, uint32_t stride,
    int32_t ix, uint32_t y0, uint32_t rStart, uint32_t yValidCnt, uint32_t spanSlot, uint32_t slot)
{
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE2, slot);
    if (c.can2DLoad) {
        int32_t iy0 = ay.start + static_cast<int32_t>(y0 + rStart) * ay.step;
        uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, iy0, c.lowZ) * elemBytes;
        CopyGmToUbAlign2D(spanSlot + 32u, xGm + sOff, static_cast<uint16_t>(yValidCnt),
                          c.spanBytes, static_cast<uint32_t>(c.srcGap2D), elemBytes);
    } else {
        for (uint32_t vr = 0u; vr < yValidCnt; ++vr) {
            int32_t iy = ay.start + static_cast<int32_t>(y0 + rStart + vr) * ay.step;
            uint64_t sOff = SrcElemOff4(p.D0, p.D1, p.D2, b, ix, iy, c.lowZ) * elemBytes;
            uint32_t dstSpan = spanSlot + 32u + vr * c.spanPitch;
            if (c.useSpan) {
                CopyGmToUb1D(dstSpan, xGm + sOff, c.spanBytes, elemBytes);
            } else {
                CopyGmToUbAlign2D(dstSpan, xGm + sOff, static_cast<uint16_t>(c.zCnt),
                                  elemBytes, (stride - 1u) * elemBytes, elemBytes);
            }
        }
    }
    BODY_SET_FLAG01(PIPE_MTE2, PIPE_V, slot);
    BODY_WAIT_FLAG01(PIPE_MTE2, PIPE_V, slot);
}

static __aicore__ __attribute__((always_inline)) inline void GatherM4RowsIntoOut(
    const M4ZTileCfg& c, uint32_t elemBytes, uint32_t spanSlot, uint32_t outSlot,
    uint32_t rStart, uint32_t yValidCnt,
    uint32_t ubMapBase, uint32_t ubDelta, uint32_t ubMapCur, uint32_t ubZero)
{
    if (!c.hasZPad) {
        for (uint32_t vr = 0u; vr < yValidCnt; ++vr) {
            GatherRow(outSlot + (rStart + vr) * c.outPitch, ubMapBase,
                      spanSlot + 32u + vr * c.spanPitch, c.width, elemBytes);
        }
        return;
    }
    set_vector_mask(~0ULL, ~0ULL);
    vadd(reinterpret_cast<__ubuf__ int32_t*>(ubMapCur),
         reinterpret_cast<__ubuf__ int32_t*>(ubMapBase),
         reinterpret_cast<__ubuf__ int32_t*>(ubZero),
         static_cast<uint8_t>(c.mapReps), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t vr = 0u; vr < yValidCnt; ++vr) {
        GatherRow(outSlot + (rStart + vr) * c.outPitch, ubMapCur, spanSlot, c.width, elemBytes);
        if (vr + 1u < yValidCnt) {
            pipe_barrier(PIPE_V);
            vadd(reinterpret_cast<__ubuf__ int32_t*>(ubMapCur),
                 reinterpret_cast<__ubuf__ int32_t*>(ubMapCur),
                 reinterpret_cast<__ubuf__ int32_t*>(ubDelta),
                 static_cast<uint8_t>(c.mapReps), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void StoreM4OutTile(
    __gm__ uint8_t* dstPtr, uint32_t outSlot, uint32_t curRows,
    uint32_t rowBytes, uint32_t dstGapBytes, uint32_t elemBytes)
{
    uint64_t dstAddr = reinterpret_cast<uint64_t>(dstPtr);
    if (dstGapBytes == 0u && ((dstAddr | static_cast<uint64_t>(rowBytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(outSlot),
                        0, 1, static_cast<uint16_t>((curRows * rowBytes) >> 5), 0, 0);
    } else if (((dstAddr | static_cast<uint64_t>(rowBytes) | static_cast<uint64_t>(dstGapBytes)) & 31ULL) == 0ULL &&
               (dstGapBytes >> 5) <= 65535u) {
        copy_ubuf_to_gm(dstPtr, reinterpret_cast<__ubuf__ uint8_t*>(outSlot),
                        0, static_cast<uint16_t>(curRows), static_cast<uint16_t>(rowBytes >> 5),
                        0, static_cast<uint16_t>(dstGapBytes >> 5));
    } else {
        CopyUbToGmAlign2D(dstPtr, outSlot, static_cast<uint16_t>(curRows), rowBytes, dstGapBytes, elemBytes);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ComputeM4ValidYRange(
    bool validX, uint32_t y0, uint32_t curRows, const Axis32& ay, uint32_t& rStart, uint32_t& rEnd)
{
    rStart = 0u;
    rEnd = 0u;
    if (!validX) {
        return;
    }
    int32_t yLo = (static_cast<int32_t>(y0) > ay.lo) ? static_cast<int32_t>(y0) : ay.lo;
    int32_t yHi = (static_cast<int32_t>(y0 + curRows) < ay.hi) ? static_cast<int32_t>(y0 + curRows) : ay.hi;
    if (yHi > yLo) {
        rStart = static_cast<uint32_t>(yLo - static_cast<int32_t>(y0));
        rEnd = static_cast<uint32_t>(yHi - static_cast<int32_t>(y0));
    }
}

static __aicore__ __attribute__((always_inline)) inline void ProcessM4Task(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, uint32_t b, uint64_t batchOutElems,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const M4ZTileCfg& c,
    uint32_t elemBytes, uint32_t stride, uint32_t x0, uint32_t y0, uint32_t& slot)
{
    constexpr uint32_t UB_SPAN0 = 0u, UB_SPAN1 = 65536u, UB_OUT0 = 131072u, UB_OUT1 = 155648u;
    constexpr uint32_t UB_MAP_BASE = 180224u, UB_DELTA = 182016u, UB_MAP_CUR = 184064u, UB_ZERO = 185344u;

    uint32_t curRows = (p.S1 - y0 < c.tileRows) ? (p.S1 - y0) : c.tileRows;
    bool validX = (!c.zAllPad) && (static_cast<int32_t>(x0) >= ax.lo) && (static_cast<int32_t>(x0) < ax.hi);
    int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
    uint32_t rStart = 0u, rEnd = 0u;
    ComputeM4ValidYRange(validX, y0, curRows, ay, rStart, rEnd);
    uint32_t yValidCnt = rEnd - rStart;
    uint32_t spanSlot = (slot == 0u) ? UB_SPAN0 : UB_SPAN1;
    uint32_t outSlot = (slot == 0u) ? UB_OUT0 : UB_OUT1;

    if (yValidCnt > 0u) {
        LoadM4SpanTile(xGm, b, p, ay, c, elemBytes, stride, ix, y0, rStart, yValidCnt, spanSlot, slot);
    }
    BODY_WAIT_FLAG01(PIPE_MTE3, PIPE_V, slot);
    if (yValidCnt == 0u) {
        FillUbPadExact(outSlot, curRows * c.outPitch, p.padWord);
    } else {
        if (rStart > 0u) {
            FillUbPadExact(outSlot, rStart * c.outPitch, p.padWord);
        }
        GatherM4RowsIntoOut(c, elemBytes, spanSlot, outSlot, rStart, yValidCnt,
                            UB_MAP_BASE, UB_DELTA, UB_MAP_CUR, UB_ZERO);
        if (rEnd < curRows) {
            FillUbPadExact(outSlot + rEnd * c.outPitch, (curRows - rEnd) * c.outPitch, p.padWord);
        }
    }
    if (yValidCnt > 0u) {
        BODY_SET_FLAG01(PIPE_V, PIPE_MTE2, slot);
    }
    BODY_SET_FLAG01(PIPE_V, PIPE_MTE3, slot);
    BODY_WAIT_FLAG01(PIPE_V, PIPE_MTE3, slot);
    uint64_t outElem = batchOutElems + (static_cast<uint64_t>(x0) * p.S1 + y0) * p.S2 + c.z0;
    StoreM4OutTile(yGm + outElem * elemBytes, outSlot, curRows, c.rowBytes, c.dstGapBytes, elemBytes);
    BODY_SET_FLAG01(PIPE_MTE3, PIPE_V, slot);
    slot ^= 1u;
}

static __aicore__ __attribute__((always_inline)) inline void RunM4ZTile(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, uint32_t b, uint64_t batchOutElems,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t stride, bool useSpan, uint32_t z0, uint32_t zTileMax,
    uint32_t id, uint32_t cores, uint32_t& slot)
{
    constexpr uint32_t UB_MAP_BASE = 180224u, UB_DELTA = 182016u;
    M4ZTileCfg c;
    InitM4ZTileCfg(c, p, ay, az, elemBytes, stride, useSpan, z0, zTileMax);
    uint64_t totalTasks = static_cast<uint64_t>(p.S0) * c.yTiles;
    uint64_t perCore = totalTasks / cores;
    uint64_t rem = totalTasks % cores;
    uint64_t tStart = static_cast<uint64_t>(id) * perCore + (id < rem ? id : rem);
    uint64_t tCount = perCore + (id < rem ? 1ULL : 0ULL);
    if (tCount == 0ULL) {
        return;
    }
    BuildM4GatherMap(c, az, UB_MAP_BASE, UB_DELTA);
    uint32_t x0 = static_cast<uint32_t>(tStart / c.yTiles);
    uint32_t yt = static_cast<uint32_t>(tStart % c.yTiles);
    for (uint64_t ti = 0ULL; ti < tCount; ++ti) {
        ProcessM4Task(xGm, yGm, b, batchOutElems, p, ax, ay, c, elemBytes, stride, x0, yt * c.tileRows, slot);
        ++yt;
        if (yt == c.yTiles) {
            yt = 0u;
            ++x0;
        }
    }
}

static __attribute__((noinline)) __aicore__ void RunBatchM4(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm, uint32_t b,
    const MainPlan& p, const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t id, uint32_t cores)
{
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    uint32_t elemBytes = (p.flags & 2u) ? 2u : 4u;
    uint32_t stride = static_cast<uint32_t>(az.step > 0 ? az.step : -az.step);
    bool useSpan = (stride * elemBytes <= 64u);
    uint32_t zTileMax = 128u;
    if (useSpan) {
        uint32_t maxBySpan = 8192u / (stride * elemBytes);
        zTileMax = (maxBySpan >= 256u) ? 256u : ((maxBySpan >= 128u) ? 128u : (maxBySpan > 0u ? maxBySpan : 1u));
    }

    constexpr uint32_t UB_SPAN0 = 0u, UB_SPAN1 = 65536u, UB_ZERO = 185344u;
    FillUbPadExact(UB_SPAN0, 32u, p.padWord);
    FillUbPadExact(UB_SPAN1, 32u, p.padWord);
    FillUbPadExact(UB_ZERO, 1024u, 0u);
    pipe_barrier(PIPE_V);
    InitV23Flags();

    uint32_t slot = 0u;
    uint64_t batchOutElems = static_cast<uint64_t>(b) * p.S0 * p.S1 * p.S2;
    for (uint32_t z0 = 0u; z0 < p.S2; z0 += zTileMax) {
        RunM4ZTile(xGm, yGm, b, batchOutElems, p, ax, ay, az, elemBytes, stride, useSpan, z0, zTileMax, id, cores, slot);
    }
    DrainV23Flags();
    pipe_barrier(PIPE_MTE3);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6

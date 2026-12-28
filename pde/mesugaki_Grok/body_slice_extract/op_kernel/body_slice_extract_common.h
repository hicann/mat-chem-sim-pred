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

#if defined(__NPU_DEVICE__) && !defined(__DAV_C220_CUBE__)
#define L2_CACHE_HINT 1
#endif
#include <cstdint>
#include "kernel_operator.h"
#include "body_slice_extract_tiling.h"

#if defined(__CCE_KT_TEST__) || defined(ASCENDC_DEBUG)
#define BODY_CPU_MODE 1
#endif

namespace body_v6 {

using ::MainPlan;

struct Axis32 {
    int32_t start;
    int32_t step;
    int32_t lo;
    int32_t hi;
};

struct PackedDims {
    uint32_t d0;
    uint32_t d1;
    uint32_t d2;
};

struct PackedSlice {
    uint32_t s0;
    uint32_t s1;
    uint32_t s2;
};

struct PackedSliceBF {
    uint32_t s0;
    uint32_t s1;
    uint32_t s2;
    uint32_t b;
    uint32_t flags;
};

struct WorkSlice32 {
    uint32_t start;
    uint32_t cnt;
};

static __aicore__ __attribute__((always_inline)) inline uint32_t Align32(uint32_t n)
{
    return (n + 31u) & ~31u;
}

static __aicore__ __attribute__((always_inline)) inline PackedDims UnpackD012(uint64_t d012)
{
    PackedDims d;
    d.d0 = static_cast<uint32_t>(d012 & 0xFFFFFu);
    d.d1 = static_cast<uint32_t>((d012 >> 20) & 0xFFFFFu);
    d.d2 = static_cast<uint32_t>((d012 >> 40) & 0xFFFFFu);
    return d;
}

static __aicore__ __attribute__((always_inline)) inline PackedSlice UnpackS012(uint64_t s012)
{
    PackedSlice s;
    s.s0 = static_cast<uint32_t>(s012 & 0xFFFFu);
    s.s1 = static_cast<uint32_t>((s012 >> 16) & 0xFFFFu);
    s.s2 = static_cast<uint32_t>((s012 >> 32) & 0xFFFFu);
    return s;
}

static __aicore__ __attribute__((always_inline)) inline PackedSliceBF UnpackS012BF(uint64_t s012bf)
{
    PackedSliceBF s;
    s.s0 = static_cast<uint32_t>(s012bf & 0xFFFFu);
    s.s1 = static_cast<uint32_t>((s012bf >> 16) & 0xFFFFu);
    s.s2 = static_cast<uint32_t>((s012bf >> 32) & 0xFFFFu);
    s.b = static_cast<uint32_t>((s012bf >> 48) & 0xFFu);
    s.flags = static_cast<uint32_t>(s012bf >> 56);
    return s;
}

static __aicore__ __attribute__((always_inline)) inline WorkSlice32 SplitWork16(uint64_t work, uint32_t id)
{
    uint32_t wPer = static_cast<uint32_t>(work & 0xFFFFu);
    uint32_t wRem = static_cast<uint32_t>((work >> 16) & 0xFFFFu);
    WorkSlice32 ws;
    ws.start = id * wPer + (id < wRem ? id : wRem);
    ws.cnt = wPer + (id < wRem ? 1u : 0u);
    return ws;
}

static __aicore__ __attribute__((always_inline)) inline WorkSlice32 SplitWork24(uint64_t work, uint32_t id)
{
    uint32_t rPer = static_cast<uint32_t>(work & 0xFFFFFFu);
    uint32_t rRem = static_cast<uint32_t>((work >> 24) & 0xFFFu);
    WorkSlice32 ws;
    ws.start = id * rPer + (id < rRem ? id : rRem);
    ws.cnt = rPer + (id < rRem ? 1u : 0u);
    return ws;
}

static __aicore__ __attribute__((always_inline)) inline WorkSlice32 SplitGroupWork24(
    uint64_t work, uint32_t id, uint32_t grpShift, uint32_t totalRows)
{
    WorkSlice32 g = SplitWork24(work, id);
    uint32_t rStart = g.start << grpShift;
    uint32_t rEnd = (g.start + g.cnt) << grpShift;
    WorkSlice32 ws;
    ws.start = rStart;
    if (rStart >= totalRows) {
        ws.cnt = 0u;
        return ws;
    }
    if (rEnd > totalRows) {
        rEnd = totalRows;
    }
    ws.cnt = rEnd - rStart;
    return ws;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t BarrettDiv32(
    uint32_t n, uint32_t d, uint32_t invD, uint32_t& remOut)
{
    if (d <= 1u) {
        remOut = 0u;
        return n;
    }
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(n) * static_cast<uint64_t>(invD)) >> 32);
    uint32_t r = n - q * d;
    if (r >= d) {
        r -= d;
        ++q;
    }
    remOut = r;
    return q;
}

static __aicore__ __attribute__((always_inline)) inline void ResolvePlaneBatchRange(
    uint32_t B, uint32_t S0, uint32_t pStart, uint32_t pCnt,
    uint32_t& b, uint32_t& bLast, uint32_t& x0)
{
    b = 0u;
    x0 = pStart;
    if (B > 1u) {
        while (x0 >= S0) {
            x0 -= S0;
            ++b;
        }
    }
    bLast = b;
    if (B > 1u) {
        uint32_t remP = x0 + pCnt - 1u;
        while (remP >= S0) {
            remP -= S0;
            ++bLast;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ResolveRowBatchCoords(
    uint32_t B, uint32_t S0, uint32_t S1, uint32_t rStart, uint32_t rCnt, uint64_t invPack,
    uint32_t& b, uint32_t& bLast, uint32_t& x0, uint32_t& y0)
{
    uint32_t invS1 = static_cast<uint32_t>(invPack & 0xFFFFFFFFULL);
    uint32_t invS01 = static_cast<uint32_t>(invPack >> 32);
    b = 0u;
    bLast = 0u;
    uint32_t remR = rStart;
    if (B > 1u) {
        uint32_t planeRows = S0 * S1;
        b = BarrettDiv32(rStart, planeRows, invS01, remR);
        uint32_t remLast = 0u;
        bLast = BarrettDiv32(rStart + rCnt - 1u, planeRows, invS01, remLast);
    }
    y0 = 0u;
    x0 = BarrettDiv32(remR, S1, invS1, y0);
}

static __aicore__ __attribute__((always_inline)) inline int32_t FloorDivPos32(int32_t a, int32_t b)
{
    uint32_t bu = static_cast<uint32_t>(b);
    if (a >= 0) {
        return static_cast<int32_t>(static_cast<uint32_t>(a) / bu);
    }
    uint32_t au = static_cast<uint32_t>(-static_cast<int64_t>(a));
    uint32_t q = au / bu;
    uint32_t rem = au - q * bu;
    return -static_cast<int32_t>(q + (rem ? 1u : 0u));
}

static __aicore__ __attribute__((always_inline)) inline int32_t CeilDivPos32(int32_t a, int32_t b)
{
    uint32_t bu = static_cast<uint32_t>(b);
    if (a >= 0) {
        uint32_t au = static_cast<uint32_t>(a);
        uint32_t q = au / bu;
        uint32_t rem = au - q * bu;
        return static_cast<int32_t>(q + (rem ? 1u : 0u));
    }
    uint32_t au = static_cast<uint32_t>(-static_cast<int64_t>(a));
    return -static_cast<int32_t>(au / bu);
}

static __aicore__ __attribute__((always_inline)) inline int32_t CropStartCold(
    int32_t s, int32_t t, uint32_t dimU)
{
    int32_t dim = static_cast<int32_t>(dimU);
    if (t == 1) {
        return 0;
    }
    if (t == -1) {
        return dim - 1;
    }
    uint32_t stepU = static_cast<uint32_t>(t > 0 ? t : -t);
    uint32_t dist = (s < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(s))
                            : static_cast<uint32_t>(static_cast<int64_t>(s) - (dim - 1));
    uint32_t q = (dist + stepU - 1u) / stepU;
    return s + static_cast<int32_t>(q) * t;
}

static __aicore__ __attribute__((always_inline)) inline int32_t CropStartFast(
    int32_t s, int32_t t, uint32_t dimU)
{
    if (s < 0) {
        s += static_cast<int32_t>(dimU);
    }
    if (__builtin_expect(static_cast<uint32_t>(s) >= dimU, 0)) {
        return CropStartCold(s, t, dimU);
    }
    return s;
}

static __aicore__ __attribute__((always_inline)) inline void CropStart3(
    int32_t s0, int32_t s1, int32_t s2,
    int32_t t0, int32_t t1, int32_t t2,
    uint32_t d0, uint32_t d1, uint32_t d2,
    int32_t& o0, int32_t& o1, int32_t& o2)
{
    if (s0 < 0) {
        s0 += static_cast<int32_t>(d0);
    }
    if (s1 < 0) {
        s1 += static_cast<int32_t>(d1);
    }
    if (s2 < 0) {
        s2 += static_cast<int32_t>(d2);
    }
    if (__builtin_expect(static_cast<uint32_t>(s0) >= d0 ||
                         static_cast<uint32_t>(s1) >= d1 ||
                         static_cast<uint32_t>(s2) >= d2, 0)) {
        if (static_cast<uint32_t>(s0) >= d0) {
            s0 = CropStartCold(s0, t0, d0);
        }
        if (static_cast<uint32_t>(s1) >= d1) {
            s1 = CropStartCold(s1, t1, d1);
        }
        if (static_cast<uint32_t>(s2) >= d2) {
            s2 = CropStartCold(s2, t2, d2);
        }
    }
    o0 = s0;
    o1 = s1;
    o2 = s2;
}

static __aicore__ __attribute__((always_inline)) inline Axis32 ComputeAxisLeaf32(
    int32_t s, int32_t n, int32_t t, uint32_t dimU, bool crop)
{
    Axis32 a;
    if (crop) {
        a.start = CropStartFast(s, t, dimU);
        a.step = t;
        a.lo = 0;
        a.hi = n;
        return a;
    }
    int32_t dim = static_cast<int32_t>(dimU);
    if (s < 0) {
        s += dim;
    }
    int32_t lo = 0;
    int32_t hi = 0;
    if (t == 1) {
        lo = (s < 0) ? -s : 0;
        hi = dim - s;
    } else if (t == -1) {
        lo = (s >= dim) ? (s - (dim - 1)) : 0;
        hi = s + 1;
    } else if (t > 0) {
        lo = CeilDivPos32(-s, t);
        hi = FloorDivPos32(dim - 1 - s, t) + 1;
    } else {
        int32_t u = -t;
        lo = CeilDivPos32(s - (dim - 1), u);
        hi = FloorDivPos32(s, u) + 1;
    }
    lo = (lo < 0) ? 0 : ((lo > n) ? n : lo);
    hi = (hi < lo) ? lo : ((hi > n) ? n : hi);
    a.step = t;
    a.start = s;
    a.lo = lo;
    a.hi = hi;
    return a;
}

static __aicore__ __attribute__((always_inline)) inline uint64_t SrcElemOff4(
    uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t b, int32_t ix, int32_t iy, int32_t iz)
{
    uint64_t off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D0) +
                   static_cast<uint64_t>(ix);
    off = off * static_cast<uint64_t>(D1) + static_cast<uint64_t>(iy);
    off = off * static_cast<uint64_t>(D2) + static_cast<uint64_t>(iz);
    return off;
}

static __aicore__ __attribute__((always_inline)) inline bool IsAxisRangeOob(
    int32_t s, int32_t t, uint32_t S, uint32_t D)
{
    int64_t endIdx = static_cast<int64_t>(s) + static_cast<int64_t>(S - 1u) * t;
    if (t > 0) {
        return s >= static_cast<int32_t>(D) || endIdx < 0;
    }
    return s < 0 || endIdx >= static_cast<int64_t>(D);
}

static __aicore__ __attribute__((always_inline)) inline bool IsBatchRangeOob3D(
    int32_t s0, int32_t s1, int32_t s2,
    int32_t t0, int32_t t1, int32_t t2,
    uint32_t S0, uint32_t S1, uint32_t S2,
    uint32_t D0, uint32_t D1, uint32_t D2)
{
    return IsAxisRangeOob(s0, t0, S0, D0) ||
           IsAxisRangeOob(s1, t1, S1, D1) ||
           IsAxisRangeOob(s2, t2, S2, D2);
}

static __aicore__ __attribute__((always_inline)) inline void LoadNormBatchStartsSteps(
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb, uint32_t b,
    const PackedDims& d, int32_t& sx, int32_t& sy, int32_t& sz,
    int64_t& tx, int64_t& ty, int64_t& tz)
{
    uint32_t j = b * 3u;
    sx = stUb[j + 0u];
    if (sx < 0) sx += static_cast<int32_t>(d.d0);
    sy = stUb[j + 1u];
    if (sy < 0) sy += static_cast<int32_t>(d.d1);
    sz = stUb[j + 2u];
    if (sz < 0) sz += static_cast<int32_t>(d.d2);
    tx = static_cast<int64_t>(stepUb[j + 0u]);
    ty = static_cast<int64_t>(stepUb[j + 1u]);
    tz = static_cast<int64_t>(stepUb[j + 2u]);
}

static __aicore__ __attribute__((always_inline)) inline bool SplitChunks512(
    uint64_t batchBytes, uint32_t id, uint32_t cores, uint64_t& bStart, uint64_t& bEnd)
{
    uint64_t chunks512 = (batchBytes + 511ULL) >> 9;
    uint64_t cPer = chunks512 / cores;
    uint64_t cRem = chunks512 % cores;
    uint64_t cStart = static_cast<uint64_t>(id) * cPer + (id < cRem ? id : cRem);
    uint64_t cCnt = cPer + (id < cRem ? 1ULL : 0ULL);
    bStart = cStart << 9;
    if (bStart >= batchBytes || cCnt == 0ULL) {
        bEnd = bStart;
        return false;
    }
    bEnd = (cStart + cCnt) << 9;
    if (bEnd > batchBytes) {
        bEnd = batchBytes;
    }
    return true;
}

#ifdef BODY_CPU_MODE
static __aicore__ __attribute__((always_inline)) inline void CpuSimWriteRow(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t D0, uint32_t D1, uint32_t D2, uint32_t S2,
    uint32_t b, int32_t ix, int32_t iy, const Axis32& az,
    uint64_t rowDstBase, bool vxy, uint32_t elemBytes, uint32_t padWord)
{
    uint16_t pad16 = static_cast<uint16_t>(padWord & 0xFFFFu);
    for (uint32_t z0 = 0u; z0 < S2; ++z0) {
        bool v = vxy && (static_cast<int32_t>(z0) >= az.lo) && (static_cast<int32_t>(z0) < az.hi);
        uint64_t dIdx = rowDstBase + z0;
        if (elemBytes == 4u) {
            uint32_t val = padWord;
            if (v) {
                int32_t iz = az.start + static_cast<int32_t>(z0) * az.step;
                val = reinterpret_cast<__gm__ const uint32_t*>(xGm)[SrcElemOff4(D0, D1, D2, b, ix, iy, iz)];
            }
            reinterpret_cast<__gm__ uint32_t*>(yGm)[dIdx] = val;
        } else {
            uint16_t val = pad16;
            if (v) {
                int32_t iz = az.start + static_cast<int32_t>(z0) * az.step;
                val = reinterpret_cast<__gm__ const uint16_t*>(xGm)[SrcElemOff4(D0, D1, D2, b, ix, iy, iz)];
            }
            reinterpret_cast<__gm__ uint16_t*>(yGm)[dIdx] = val;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void CpuSimExecuteBatch(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* yGm,
    uint32_t b, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2,
    const Axis32& ax, const Axis32& ay, const Axis32& az,
    uint32_t elemBytes, uint32_t padWord)
{
    for (uint32_t x0 = 0u; x0 < S0; ++x0) {
        bool vx = (static_cast<int32_t>(x0) >= ax.lo) && (static_cast<int32_t>(x0) < ax.hi);
        int32_t ix = ax.start + static_cast<int32_t>(x0) * ax.step;
        for (uint32_t y0 = 0u; y0 < S1; ++y0) {
            bool vxy = vx && (static_cast<int32_t>(y0) >= ay.lo) && (static_cast<int32_t>(y0) < ay.hi);
            int32_t iy = ay.start + static_cast<int32_t>(y0) * ay.step;
            uint64_t rowDstBase = ((static_cast<uint64_t>(b) * S0 + x0) * S1 + y0) * S2;
            CpuSimWriteRow(xGm, yGm, D0, D1, D2, S2, b, ix, iy, az, rowDstBase, vxy, elemBytes, padWord);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void CpuSimExecuteRaw(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint32_t B, uint32_t D0, uint32_t D1, uint32_t D2,
    uint32_t S0, uint32_t S1, uint32_t S2, uint32_t flags, uint32_t padWord)
{
    uint32_t elemBytes = (flags & 2u) ? 2u : 4u;
    bool crop = (flags & 1u) != 0u;
    __gm__ const int32_t* stGm = reinterpret_cast<__gm__ const int32_t*>(starts);
    __gm__ const int32_t* stepGm = reinterpret_cast<__gm__ const int32_t*>(steps);
    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* yGm = reinterpret_cast<__gm__ uint8_t*>(y);
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t base = b * 3u;
        Axis32 ax = ComputeAxisLeaf32(stGm[base + 0u], static_cast<int32_t>(S0), stepGm[base + 0u], D0, crop);
        Axis32 ay = ComputeAxisLeaf32(stGm[base + 1u], static_cast<int32_t>(S1), stepGm[base + 1u], D1, crop);
        Axis32 az = ComputeAxisLeaf32(stGm[base + 2u], static_cast<int32_t>(S2), stepGm[base + 2u], D2, crop);
        CpuSimExecuteBatch(xGm, yGm, b, D0, D1, D2, S0, S1, S2, ax, ay, az, elemBytes, padWord);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CpuSimRunSingle(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t flags, uint32_t padWord)
{
    PackedDims d = UnpackD012(d012);
    PackedSlice s = UnpackS012(s012);
    CpuSimExecuteRaw(x, starts, steps, y, 1u, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, flags, padWord);
}

static __aicore__ __attribute__((always_inline)) inline void CpuSimRunPacked(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord, bool checkCore0)
{
    if (checkCore0 && AscendC::GetBlockIdx() != 0) {
        return;
    }
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    CpuSimExecuteRaw(x, starts, steps, y, s.b, d.d0, d.d1, d.d2, s.s0, s.s1, s.s2, s.flags, padWord);
}
#endif

} // namespace body_v6

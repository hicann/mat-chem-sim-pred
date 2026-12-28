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

#include <cstdint>

#include "kernel_operator.h"

namespace sgemm_v10 {

constexpr uint32_t MAX_CLUSTERS = 32u;
constexpr uint64_t WS_TOTAL_BYTES = 24ULL * 1024ULL * 1024ULL + 16384ULL;

struct TinyArgs {
    uint32_t batch;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t mTiles;
    uint32_t nTiles;
    uint32_t flags;
    float sa;
    float sb;
    float sc;
};

struct PrivFastArgs {
    uint32_t batch;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t mStrips;
    uint32_t nStrips;
    uint32_t splitK;
    uint32_t tk;
    uint32_t wsClusterBytes;
    uint32_t flags;
    float sa;
    float sb;
    float sc;
};

struct CoopCubeArgs {
    uint32_t batch;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t bWave;
    uint32_t nWaveSize;
    uint32_t mStrips;
    uint32_t nStrips;
    uint32_t splitK;
    uint32_t kSlice;
    uint32_t tkL1;
    uint32_t flags;
    float sa;
    float sb;
    float sc;
};

struct MixArgs {
    uint32_t batch;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t mTiles;
    uint32_t nTiles;
    uint32_t batchChunk;
    uint32_t splitK;
    uint32_t kStripe;
    uint32_t flags;
    float sa;
    float sb;
    float sc;
};

struct PrivTileCoord {
    uint32_t b;
    uint32_t mi;
    uint32_t ni;
    uint32_t mr;
    uint32_t nr;
    uint32_t m0;
    uint32_t n0;
};

__aicore__ __attribute__((always_inline)) inline float ExpToF32(uint32_t biasedExp)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = biasedExp << 23;
    return cvt.f;
}

__aicore__ __attribute__((always_inline)) inline TinyArgs UnpackTiny(uint64_t p0, uint64_t p1)
{
    uint32_t saE = static_cast<uint32_t>((p0 >> 45) & 0xFu);
    uint32_t sbE = static_cast<uint32_t>((p0 >> 49) & 0xFu);
    TinyArgs a;
    a.M = static_cast<uint32_t>(p0 & 0x1FFFu);
    a.N = static_cast<uint32_t>((p0 >> 13) & 0x1FFFu);
    a.K = static_cast<uint32_t>((p0 >> 26) & 0x1FFFu);
    a.batch = static_cast<uint32_t>((p0 >> 39) & 0x3Fu);
    a.mTiles = static_cast<uint32_t>(p1 & 0xFFFFu);
    a.nTiles = static_cast<uint32_t>((p1 >> 16) & 0xFFFFu);
    a.flags = static_cast<uint32_t>(p1 >> 32);
    a.sa = ExpToF32(127u + saE);
    a.sb = ExpToF32(127u + sbE);
    a.sc = ExpToF32(127u - saE - sbE);
    return a;
}

__aicore__ __attribute__((always_inline)) inline PrivFastArgs UnpackPriv(uint64_t p0, uint64_t p1, uint64_t p2)
{
    uint32_t saE = static_cast<uint32_t>((p0 >> 45) & 0xFu);
    uint32_t sbE = static_cast<uint32_t>((p0 >> 49) & 0xFu);
    PrivFastArgs a;
    a.M = static_cast<uint32_t>(p0 & 0x1FFFu);
    a.N = static_cast<uint32_t>((p0 >> 13) & 0x1FFFu);
    a.K = static_cast<uint32_t>((p0 >> 26) & 0x1FFFu);
    a.batch = static_cast<uint32_t>((p0 >> 39) & 0x3Fu);
    a.mStrips = static_cast<uint32_t>(p1 & 0xFFu);
    a.nStrips = static_cast<uint32_t>((p1 >> 8) & 0xFFu);
    a.splitK = static_cast<uint32_t>((p1 >> 16) & 0xFFu);
    a.tk = static_cast<uint32_t>((p1 >> 24) & 0xFFFFu);
    a.flags = static_cast<uint32_t>((p1 >> 40) & 0xFFFFFFu);
    a.wsClusterBytes = static_cast<uint32_t>(p2);
    a.sa = ExpToF32(127u + saE);
    a.sb = ExpToF32(127u + sbE);
    a.sc = ExpToF32(127u - saE - sbE);
    return a;
}

__aicore__ __attribute__((always_inline)) inline CoopCubeArgs UnpackCoop(uint64_t p0, uint64_t p1, uint64_t p2)
{
    uint32_t saE = static_cast<uint32_t>((p0 >> 45) & 0xFu);
    uint32_t sbE = static_cast<uint32_t>((p0 >> 49) & 0xFu);
    CoopCubeArgs a;
    a.M = static_cast<uint32_t>(p0 & 0x1FFFu);
    a.N = static_cast<uint32_t>((p0 >> 13) & 0x1FFFu);
    a.K = static_cast<uint32_t>((p0 >> 26) & 0x1FFFu);
    a.batch = static_cast<uint32_t>((p0 >> 39) & 0x3Fu);
    a.bWave = static_cast<uint32_t>(p1 & 0x3Fu);
    a.mStrips = static_cast<uint32_t>((p1 >> 6) & 0x3Fu);
    a.nStrips = static_cast<uint32_t>((p1 >> 12) & 0x3Fu);
    a.splitK = static_cast<uint32_t>((p1 >> 18) & 0x3Fu);
    a.nWaveSize = static_cast<uint32_t>((p1 >> 24) & 0x1FFFu);
    a.kSlice = static_cast<uint32_t>((p1 >> 37) & 0x1FFFu);
    a.tkL1 = static_cast<uint32_t>((p1 >> 50) & 0x3FFFu);
    a.flags = static_cast<uint32_t>(p2);
    a.sa = ExpToF32(127u + saE);
    a.sb = ExpToF32(127u + sbE);
    a.sc = ExpToF32(127u - saE - sbE);
    return a;
}

__aicore__ __attribute__((always_inline)) inline MixArgs UnpackMix(uint64_t p0, uint64_t p1, uint64_t p2)
{
    uint32_t saE = static_cast<uint32_t>((p0 >> 45) & 0xFu);
    uint32_t sbE = static_cast<uint32_t>((p0 >> 49) & 0xFu);
    MixArgs a;
    a.M = static_cast<uint32_t>(p0 & 0x1FFFu);
    a.N = static_cast<uint32_t>((p0 >> 13) & 0x1FFFu);
    a.K = static_cast<uint32_t>((p0 >> 26) & 0x1FFFu);
    a.batch = static_cast<uint32_t>((p0 >> 39) & 0x3Fu);
    a.tm = static_cast<uint32_t>(p1 & 0x1FFu);
    a.tn = static_cast<uint32_t>((p1 >> 9) & 0x1FFu);
    a.tk = static_cast<uint32_t>((p1 >> 18) & 0x1FFu);
    a.mTiles = static_cast<uint32_t>((p1 >> 27) & 0x3FFu);
    a.nTiles = static_cast<uint32_t>((p1 >> 37) & 0x3FFu);
    a.batchChunk = static_cast<uint32_t>((p1 >> 47) & 0x3Fu);
    a.splitK = static_cast<uint32_t>((p1 >> 53) & 0x3Fu);
    a.kStripe = static_cast<uint32_t>(p2 & 0xFFFFu);
    a.flags = static_cast<uint32_t>(p2 >> 16);
    a.sa = ExpToF32(127u + saE);
    a.sb = ExpToF32(127u + sbE);
    a.sc = ExpToF32(127u - saE - sbE);
    return a;
}

__aicore__ __attribute__((always_inline)) inline uint32_t Align8(uint32_t x) { return (x + 7u) & ~7u; }
__aicore__ __attribute__((always_inline)) inline uint32_t Align16(uint32_t x) { return (x + 15u) & ~15u; }
__aicore__ __attribute__((always_inline)) inline uint32_t Align64(uint32_t x) { return (x + 63u) & ~63u; }
__aicore__ __attribute__((always_inline)) inline uint64_t Align128(uint64_t x) { return (x + 127ULL) & ~127ULL; }
__aicore__ __attribute__((always_inline)) inline uint64_t Align512(uint64_t x) { return (x + 511ULL) & ~511ULL; }

static __aicore__ __attribute__((always_inline)) inline void PreloadIcache(int64_t lines)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__CCE_AICORE__) && (__CCE_AICORE__ >= 220)
    icache_preload(lines);
#else
    (void)lines;
#endif
}

__aicore__ __attribute__((always_inline)) inline void ResetMaskNormFull()
{
#ifndef ASCENDC_CPU_DEBUG
    set_mask_norm();
#endif
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

static __aicore__ __attribute__((always_inline)) inline void SyncMte3ToMte2AndV(event_t ev)
{
    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
    set_flag(PIPE_MTE3, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
}

static __aicore__ __attribute__((always_inline)) inline void SyncMte2ToV(event_t ev)
{
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
}

static __aicore__ __attribute__((always_inline)) inline void SyncVToMte3(event_t ev)
{
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
}

static __aicore__ __attribute__((always_inline)) inline void SyncMte2ToMte1(event_t ev)
{
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
    wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void SyncMte1ToM(event_t ev)
{
    set_flag(PIPE_MTE1, PIPE_M, ev);
    wait_flag(PIPE_MTE1, PIPE_M, ev);
}

static __aicore__ __attribute__((always_inline)) inline PrivTileCoord DecodePrivTile(
    uint32_t cid, const PrivFastArgs& t)
{
    PrivTileCoord c;
    uint32_t tpb = t.mStrips * t.nStrips;
    c.b = cid / tpb;
    uint32_t rem = cid - c.b * tpb;
    c.mi = rem / t.nStrips;
    c.ni = rem - c.mi * t.nStrips;
    c.mr = t.M / t.mStrips;
    c.nr = t.N / t.nStrips;
    c.m0 = c.mi * c.mr;
    c.n0 = c.ni * c.nr;
    return c;
}

__aicore__ __attribute__((always_inline)) inline void CalcStrip16(
    uint32_t dim, uint32_t numStrips, uint32_t idx, uint32_t& pos0, uint32_t& len)
{
    if (numStrips == 0u) {
        pos0 = 0u;
        len = 0u;
        return;
    }
    uint32_t totalBlks = (dim + 15u) >> 4;
    uint32_t baseBlks = totalBlks / numStrips;
    uint32_t remBlks = totalBlks - baseBlks * numStrips;
    uint32_t b0 = idx * baseBlks + ((idx < remBlks) ? idx : remBlks);
    uint32_t bCnt = baseBlks + ((idx < remBlks) ? 1u : 0u);
    pos0 = b0 << 4;
    uint32_t endPos = (b0 + bCnt) << 4;
    if (endPos > dim) {
        endPos = dim;
    }
    len = (bCnt > 0u && pos0 < dim) ? (endPos - pos0) : 0u;
}

__aicore__ __attribute__((always_inline)) inline void CalcStrip128(
    uint32_t dim, uint32_t numStrips, uint32_t idx, uint32_t& pos0, uint32_t& len)
{
    if (numStrips == 0u) {
        pos0 = 0u;
        len = 0u;
        return;
    }
    if (dim < 128u * numStrips) {
        CalcStrip16(dim, numStrips, idx, pos0, len);
        return;
    }
    uint32_t totalBlks = (dim + 127u) >> 7;
    uint32_t baseBlks = totalBlks / numStrips;
    uint32_t remBlks = totalBlks - baseBlks * numStrips;
    uint32_t b0 = idx * baseBlks + ((idx < remBlks) ? idx : remBlks);
    uint32_t bCnt = baseBlks + ((idx < remBlks) ? 1u : 0u);
    pos0 = b0 << 7;
    uint32_t endPos = (b0 + bCnt) << 7;
    if (endPos > dim) {
        endPos = dim;
    }
    len = (bCnt > 0u && pos0 < dim) ? (endPos - pos0) : 0u;
}

__aicore__ __attribute__((always_inline)) inline void CalcChunk2D(
    uint32_t flat, uint32_t rEnd, uint32_t rowsPad, uint32_t maxR,
    uint32_t& b, uint32_t& r0, uint32_t& rc)
{
    if (rowsPad == 0u) {
        b = 0u;
        r0 = 0u;
        rc = 0u;
        return;
    }
    b = flat / rowsPad;
    r0 = flat - b * rowsPad;
    rc = rowsPad - r0;
    uint32_t rem = rEnd - flat;
    if (rc > rem) {
        rc = rem;
    }
    if (rc > maxR) {
        rc = maxR;
    }
}

__aicore__ __attribute__((always_inline)) inline void DecodeTileOrder(
    uint32_t tile, uint32_t mTiles, uint32_t nTiles, bool colMajor,
    uint32_t& outB, uint32_t& outMT, uint32_t& outNT)
{
    if (mTiles == 0u || nTiles == 0u) {
        outB = 0u;
        outMT = 0u;
        outNT = 0u;
        return;
    }
    uint32_t tpb = mTiles * nTiles;
    outB = tile / tpb;
    uint32_t rem = tile - outB * tpb;
    if (colMajor) {
        outNT = rem / mTiles;
        outMT = rem - outNT * mTiles;
    } else {
        outMT = rem / nTiles;
        outNT = rem - outMT * nTiles;
    }
}

}  // namespace sgemm_v10

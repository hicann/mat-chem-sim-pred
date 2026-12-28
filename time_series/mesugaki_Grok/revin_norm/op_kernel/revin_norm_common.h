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
#include "kernel_operator.h"

namespace revin_v9 {
using namespace AscendC;

constexpr uint8_t REVIN_VSEL_SPR = 0u;
constexpr uint8_t REVIN_VSEL_TENSOR = static_cast<uint8_t>(SELMODE::VSEL_TENSOR_TENSOR_MODE);

template <typename T, uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* RvUb() {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(OFF));
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* RvUbAt(uint32_t off) {
    return reinterpret_cast<__ubuf__ T*>(reinterpret_cast<__ubuf__ uint8_t*>(0) + off);
}

static __aicore__ __attribute__((always_inline)) inline GM_ADDR RvAlterWriteNC(GM_ADDR p, uint32_t cacheMode) {
#if defined(L2_CACHE_HINT) && !defined(ASCENDC_CPU_DEBUG) && !defined(__DAV_C220_CUBE__)
    if (cacheMode >= 1u) {
        return AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
            p, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#else
    (void)cacheMode;
#endif
    return p;
}

static __aicore__ __attribute__((always_inline)) inline GM_ADDR RvAlterReadNC(GM_ADDR p, uint32_t cacheMode) {
#if defined(L2_CACHE_HINT) && !defined(ASCENDC_CPU_DEBUG) && !defined(__DAV_C220_CUBE__)
    if (cacheMode >= 2u) {
        return AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::READ>(
            p, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#else
    (void)cacheMode;
#endif
    return p;
}

static __aicore__ __attribute__((always_inline)) inline void RvResetMask() {
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

static __aicore__ __attribute__((always_inline)) inline bool RvIsPow2(uint32_t v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

static __aicore__ __attribute__((always_inline)) inline void RvLoadF32(
    uint32_t ubOff, __gm__ float* src, uint32_t elems) {
    copy_gm_to_ubuf_align_b32(RvUbAt<float>(ubOff), src, 0, 1, elems << 2, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RvStoreF32(
    __gm__ float* dst, uint32_t ubOff, uint32_t elems) {
    copy_ubuf_to_gm_align_b32(dst, RvUbAt<float>(ubOff), 0, 1, elems << 2, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RvLoadF32Fast(
    uint32_t ubOff, __gm__ float* src, uint32_t elems) {
    if (__builtin_expect(((elems & 7u) == 0u) && ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL), 1)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(ubOff)),
                        reinterpret_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        RvLoadF32(ubOff, src, elems);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvStoreF32Fast(
    __gm__ float* dst, uint32_t ubOff, uint32_t elems) {
    if (__builtin_expect(((elems & 7u) == 0u) && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL), 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(ubOff)),
                        0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        RvStoreF32(dst, ubOff, elems);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvLoadRows64(
    uint32_t ubOff, __gm__ float* src, uint32_t nr, uint32_t width, uint32_t C, uint32_t dstGap, bool contig64) {
    if (__builtin_expect(contig64, 1)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(ubOff)),
                        reinterpret_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(nr << 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(RvUbAt<float>(ubOff), src, 0, static_cast<uint16_t>(nr),
                                  width << 2, 0, 0, (C - width) << 2, static_cast<uint16_t>(dstGap));
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvStoreRows64(
    __gm__ float* dst, uint32_t ubOff, uint32_t nr, uint32_t width, uint32_t C, uint32_t srcGap, bool contig64) {
    if (__builtin_expect(contig64, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(ubOff)),
                        0, 1, static_cast<uint16_t>(nr << 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, RvUbAt<float>(ubOff), 0, static_cast<uint16_t>(nr),
                                  width << 2, 0, 0, static_cast<uint16_t>(srcGap), (C - width) << 2);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvComputeSdInv64(
    uint32_t ubSd, uint32_t ubInv, uint32_t ubVar, uint32_t ubDen, uint32_t ubOne, uint32_t ubZero, float eps) {
    vmax(RvUbAt<float>(ubVar), RvUbAt<float>(ubVar), RvUbAt<float>(ubZero), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(RvUbAt<float>(ubSd), RvUbAt<float>(ubVar), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(RvUbAt<float>(ubDen), RvUbAt<float>(ubSd), eps, 1, 1, 1, 8, 8);
    vcmp_eq(RvUbAt<float>(ubSd), RvUbAt<float>(ubZero), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUbAt<float>(ubInv), RvUbAt<float>(ubOne), RvUbAt<float>(ubDen), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(ubInv), RvUbAt<float>(ubZero), RvUbAt<float>(ubInv), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t RvFold64EO(
    uint32_t dstA, uint32_t dstB, uint32_t src, uint32_t m) {
    if (m <= 1u) {
        return src;
    }
    uint32_t cur = src, nxt = dstA, alt = dstB, cnt = m;
    while (cnt > 1u) {
        uint32_t h = cnt >> 1;
        uint32_t rem = h, off = 0u;
        while (rem > 0u) {
            uint32_t n = (rem > 255u) ? 255u : rem;
            vadd(RvUbAt<float>(nxt + (off << 8)), RvUbAt<float>(cur + (off << 9)),
                 RvUbAt<float>(cur + (off << 9) + 256u), static_cast<uint8_t>(n), 1, 1, 1, 8, 16, 16);
            off += n;
            rem -= n;
        }
        pipe_barrier(PIPE_V);
        if (cnt & 1u) {
            vadd(RvUbAt<float>(nxt), RvUbAt<float>(nxt), RvUbAt<float>(cur + ((h << 1) << 8)), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        cur = nxt;
        uint32_t t = nxt;
        nxt = alt;
        alt = t;
        cnt = h;
    }
    return cur;
}

static __aicore__ __attribute__((always_inline)) inline void RvFold64PairEOPtr(
    uint32_t& outA, uint32_t& outB, uint32_t bufA0, uint32_t bufB0, uint32_t bufA1, uint32_t bufB1, uint32_t m) {
    if (m <= 1u) {
        outA = bufA0;
        outB = bufB0;
        return;
    }
    uint32_t cA = bufA0, cB = bufB0, nA = bufA1, nB = bufB1, cnt = m;
    while (cnt > 1u) {
        uint32_t h = cnt >> 1;
        uint32_t rem = h, off = 0u;
        while (rem > 0u) {
            uint32_t n = (rem > 255u) ? 255u : rem;
            vadd(RvUbAt<float>(nA + (off << 8)), RvUbAt<float>(cA + (off << 9)),
                 RvUbAt<float>(cA + (off << 9) + 256u), static_cast<uint8_t>(n), 1, 1, 1, 8, 16, 16);
            vadd(RvUbAt<float>(nB + (off << 8)), RvUbAt<float>(cB + (off << 9)),
                 RvUbAt<float>(cB + (off << 9) + 256u), static_cast<uint8_t>(n), 1, 1, 1, 8, 16, 16);
            off += n;
            rem -= n;
        }
        pipe_barrier(PIPE_V);
        if (cnt & 1u) {
            uint32_t lastOff = (h << 1) << 8;
            vadd(RvUbAt<float>(nA), RvUbAt<float>(nA), RvUbAt<float>(cA + lastOff), 1, 1, 1, 1, 8, 8, 8);
            vadd(RvUbAt<float>(nB), RvUbAt<float>(nB), RvUbAt<float>(cB + lastOff), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        uint32_t tA = cA; cA = nA; nA = tA;
        uint32_t tB = cB; cB = nB; nB = tB;
        cnt = h;
    }
    outA = cA;
    outB = cB;
}

static __aicore__ __attribute__((always_inline)) inline void RvGatherN(
    uint32_t dstOff, uint32_t offBuf, uint32_t srcBaseOff, uint32_t n) {
    (void)n;
    vgather(RvUbAt<uint32_t>(dstOff), RvUbAt<uint32_t>(offBuf), static_cast<uint32_t>(srcBaseOff), 8, 1);
}

static __aicore__ __attribute__((always_inline)) inline void RvGather8(
    uint32_t dstOff, uint32_t offBuf, uint32_t srcBaseOff) {
    RvGatherN(dstOff, offBuf, srcBaseOff, 8u);
}

static __aicore__ __attribute__((always_inline)) inline void RvInitPow2CGath(
    uint32_t g4Off, uint32_t g2Off, uint32_t C) {
    if (C <= 4u) {
        __ubuf__ uint64_t* p4 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(g4Off));
        p4[0] = (20ULL << 32) | 16ULL;
        p4[1] = (28ULL << 32) | 24ULL;
        p4[2] = (4ULL << 32) | 0ULL;
        p4[3] = (12ULL << 32) | 8ULL;
    }
    if (C == 2u) {
        __ubuf__ uint64_t* p2 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(g2Off));
        p2[0] = (12ULL << 32) | 8ULL;
        p2[1] = (4ULL << 32) | 0ULL;
        p2[2] = (12ULL << 32) | 8ULL;
        p2[3] = (4ULL << 32) | 0ULL;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvReduceTailPow2C8Pair(
    uint32_t dstA, uint32_t dstB, uint32_t srcA, uint32_t srcB,
    uint32_t g4Off, uint32_t g2Off, uint32_t tmpA, uint32_t tmpB, uint32_t C) {
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadd(RvUbAt<float>(dstA), RvUbAt<float>(srcA), RvUbAt<float>(srcA + 128u), 1, 1, 1, 1, 8, 8, 8);
    vadd(RvUbAt<float>(dstB), RvUbAt<float>(srcB), RvUbAt<float>(srcB + 128u), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadd(RvUbAt<float>(dstA), RvUbAt<float>(dstA), RvUbAt<float>(dstA + 64u), 1, 1, 1, 1, 8, 8, 8);
    vadd(RvUbAt<float>(dstB), RvUbAt<float>(dstB), RvUbAt<float>(dstB + 64u), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    vadd(RvUbAt<float>(dstA), RvUbAt<float>(dstA), RvUbAt<float>(dstA + 32u), 1, 1, 1, 1, 8, 8, 8);
    vadd(RvUbAt<float>(dstB), RvUbAt<float>(dstB), RvUbAt<float>(dstB + 32u), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (C <= 4u) {
        RvGather8(tmpA, g4Off, dstA);
        RvGather8(tmpB, g4Off, dstB);
        pipe_barrier(PIPE_V);
        vadd(RvUbAt<float>(dstA), RvUbAt<float>(dstA), RvUbAt<float>(tmpA), 1, 1, 1, 1, 8, 8, 8);
        vadd(RvUbAt<float>(dstB), RvUbAt<float>(dstB), RvUbAt<float>(tmpB), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (C == 2u) {
        RvGather8(tmpA, g2Off, dstA);
        RvGather8(tmpB, g2Off, dstB);
        pipe_barrier(PIPE_V);
        vadd(RvUbAt<float>(dstA), RvUbAt<float>(dstA), RvUbAt<float>(tmpA), 1, 1, 1, 1, 8, 8, 8);
        vadd(RvUbAt<float>(dstB), RvUbAt<float>(dstB), RvUbAt<float>(tmpB), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    RvResetMask();
}

static __aicore__ __attribute__((always_inline)) inline void RvReduceTailPow2C(
    uint32_t dstOff, uint32_t srcOff, uint32_t C) {
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadd(RvUbAt<float>(dstOff), RvUbAt<float>(srcOff), RvUbAt<float>(srcOff + 128u), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadd(RvUbAt<float>(dstOff), RvUbAt<float>(dstOff), RvUbAt<float>(dstOff + 64u), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    vadd(RvUbAt<float>(dstOff), RvUbAt<float>(dstOff), RvUbAt<float>(dstOff + 32u), 1, 1, 1, 1, 8, 8, 8);
    if (C == 8u) {
        RvResetMask();
        pipe_barrier(PIPE_V);
        return;
    }
    if (C == 2u) {
        pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ float* p = RvUbAt<float>(dstOff);
    if (C == 4u) {
        p[0] = p[0] + p[4];
        p[1] = p[1] + p[5];
        p[2] = p[2] + p[6];
        p[3] = p[3] + p[7];
    } else {
        p[0] = (p[0] + p[4]) + (p[2] + p[6]);
        p[1] = (p[1] + p[5]) + (p[3] + p[7]);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    RvResetMask();
}

static __aicore__ __attribute__((always_inline)) inline void RvReplicatePow2C8(uint32_t ubOff, uint32_t C) {
    __ubuf__ float* p = RvUbAt<float>(ubOff);
    if (C == 2u) {
        float v0 = p[0], v1 = p[1];
        p[2] = v0; p[3] = v1; p[4] = v0; p[5] = v1; p[6] = v0; p[7] = v1;
    } else if (C == 4u) {
        p[4] = p[0]; p[5] = p[1]; p[6] = p[2]; p[7] = p[3];
    }
}

struct RvGuardAddrs {
    uint32_t sum, sqs, mu, var, den, t0, t1, one, zero, chk;
};

template <bool SPLIT_MASK, bool COMPUTE_MU, event_t EV_GUARD>
static __aicore__ __attribute__((always_inline)) inline void RvEmitFastStatsGuard(
    const RvGuardAddrs& a, uint64_t valMask, uint64_t chkMask, float invL) {
    set_vector_mask(0ULL, valMask);
    if constexpr (COMPUTE_MU) {
        vmuls(RvUbAt<float>(a.mu), RvUbAt<float>(a.sum), invL, 1, 1, 1, 8, 8);
    }
    vmuls(RvUbAt<float>(a.t1), RvUbAt<float>(a.sqs), 0.98f, 1, 1, 1, 8, 8);
    if constexpr (SPLIT_MASK) {
        set_vector_mask(0ULL, chkMask);
    }
    vcadd(RvUbAt<float>(a.chk), RvUbAt<float>(a.sqs), 1, 1, 1, 8, 0);
    vcadd(RvUbAt<float>(a.chk + 96u), RvUbAt<float>(a.sum), 1, 1, 1, 8, 0);
    vcmp_eq(RvUbAt<float>(a.sqs), RvUbAt<float>(a.zero), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (SPLIT_MASK) {
        set_vector_mask(0ULL, valMask);
    }
    vmul(RvUbAt<float>(a.t0), RvUbAt<float>(a.sum), RvUbAt<float>(a.mu), 1, 1, 1, 1, 8, 8, 8);
    if constexpr (SPLIT_MASK) {
        set_vector_mask(0ULL, chkMask);
    }
    vsel(RvUbAt<float>(a.den), RvUbAt<float>(a.one), RvUbAt<float>(a.sqs), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
    if constexpr (SPLIT_MASK) {
        set_vector_mask(0ULL, valMask);
    }
    vsub(RvUbAt<float>(a.var), RvUbAt<float>(a.sqs), RvUbAt<float>(a.t0), 1, 1, 1, 1, 8, 8, 8);
    if constexpr (SPLIT_MASK) {
        set_vector_mask(0ULL, chkMask);
    }
    vsub(RvUbAt<float>(a.t1), RvUbAt<float>(a.t0), RvUbAt<float>(a.t1), 1, 1, 1, 1, 8, 8, 8);
    vcmin(RvUbAt<float>(a.chk + 64u), RvUbAt<float>(a.den), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    pipe_barrier(PIPE_V);
    vcmax(RvUbAt<float>(a.chk + 32u), RvUbAt<float>(a.t1), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EV_GUARD);
    if constexpr (SPLIT_MASK) {
        set_vector_mask(0ULL, valMask);
    }
    vmuls(RvUbAt<float>(a.var), RvUbAt<float>(a.var), invL, 1, 1, 1, 8, 8);
}

template <bool REQ_POS_EPS>
static __aicore__ __attribute__((always_inline)) inline bool RvReadFastGuard(uint32_t chkOff, float eps) {
    uint32_t chk0B = RvUbAt<uint32_t>(chkOff)[0];
    float chk1 = RvUbAt<float>(chkOff + 32u)[0];
    float chk2 = RvUbAt<float>(chkOff + 64u)[0];
    uint32_t chkSumB = RvUbAt<uint32_t>(chkOff + 96u)[0];
    bool ok = ((chk0B & 0x7FFFFFFFu) < 0x7F800000u) &&
              ((chkSumB & 0x7FFFFFFFu) < 0x7F800000u) &&
              (chk1 <= 0.0f) && (chk2 >= 1.0e-30f);
    if constexpr (REQ_POS_EPS) {
        ok = ok && (eps > 0.0f);
    } else {
        (void)eps;
    }
    return ok;
}

static __aicore__ __attribute__((always_inline)) inline void RvZeroPadC1TailGroups(
    uint32_t ubS0, uint32_t ubS1, uint32_t gCnt) {
    if (gCnt > 64u && (gCnt & 63u) != 0u) {
        uint32_t zOff = (gCnt & ~63u) << 2;
        vector_dup(RvUbAt<float>(ubS0 + zOff), 0.0f, 1, 1, 1, 8, 8);
        vector_dup(RvUbAt<float>(ubS1 + zOff), 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvReduceC1Single(
    uint32_t ubSrc, uint32_t ubTmp, uint32_t ubOut, uint32_t gCnt) {
    if (gCnt <= 64u) {
        set_vector_mask(0ULL, (gCnt == 64u) ? static_cast<uint64_t>(-1) : ((1ULL << gCnt) - 1ULL));
        vcadd(RvUbAt<float>(ubOut), RvUbAt<float>(ubSrc), 1, 1, 1, 8, 0);
        RvResetMask();
        return;
    }
    uint32_t nR2 = (gCnt + 63u) >> 6;
    vcgadd(RvUbAt<float>(ubTmp), RvUbAt<float>(ubSrc), static_cast<uint8_t>(nR2), 1, 1, 8);
    pipe_barrier(PIPE_V);
    uint32_t g2 = nR2 << 3;
    set_vector_mask(0ULL, (g2 == 64u) ? static_cast<uint64_t>(-1) : ((1ULL << g2) - 1ULL));
    vcadd(RvUbAt<float>(ubOut), RvUbAt<float>(ubTmp), 1, 1, 1, 8, 0);
    RvResetMask();
}

static __aicore__ __attribute__((always_inline)) inline void RvReduceC1Pair(
    uint32_t ubS0, uint32_t ubS1, uint32_t ubTmp0, uint32_t ubTmp1,
    uint32_t ubOut0, uint32_t ubOut1, uint32_t gCnt) {
    if (gCnt <= 64u) {
        set_vector_mask(0ULL, (gCnt == 64u) ? static_cast<uint64_t>(-1) : ((1ULL << gCnt) - 1ULL));
        vcadd(RvUbAt<float>(ubOut0), RvUbAt<float>(ubS0), 1, 1, 1, 8, 0);
        vcadd(RvUbAt<float>(ubOut1), RvUbAt<float>(ubS1), 1, 1, 1, 8, 0);
        RvResetMask();
        return;
    }
    uint32_t nR2 = (gCnt + 63u) >> 6;
    vcgadd(RvUbAt<float>(ubTmp0), RvUbAt<float>(ubS0), static_cast<uint8_t>(nR2), 1, 1, 8);
    vcgadd(RvUbAt<float>(ubTmp1), RvUbAt<float>(ubS1), static_cast<uint8_t>(nR2), 1, 1, 8);
    pipe_barrier(PIPE_V);
    uint32_t g2 = nR2 << 3;
    set_vector_mask(0ULL, (g2 == 64u) ? static_cast<uint64_t>(-1) : ((1ULL << g2) - 1ULL));
    vcadd(RvUbAt<float>(ubOut0), RvUbAt<float>(ubTmp0), 1, 1, 1, 8, 0);
    vcadd(RvUbAt<float>(ubOut1), RvUbAt<float>(ubTmp1), 1, 1, 1, 8, 0);
    RvResetMask();
}

static __aicore__ __attribute__((always_inline)) inline void RvLoadScalarGB(
    uint32_t ubTmp, GM_ADDR gamma, GM_ADDR beta, float& gVal, float& bVal) {
    RvLoadF32(ubTmp, reinterpret_cast<__gm__ float*>(gamma), 1u);
    RvLoadF32(ubTmp + 64u, reinterpret_cast<__gm__ float*>(beta), 1u);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    gVal = RvUbAt<float>(ubTmp)[0];
    bVal = RvUbAt<float>(ubTmp + 64u)[0];
}

static __aicore__ __attribute__((always_inline)) inline bool RvSplitBatchRange(
    uint32_t B, uint32_t& bStart, uint32_t& myB) {
    uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    uint32_t blkNum = static_cast<uint32_t>(get_block_num());
    const uint32_t safeBlkNum = (blkNum > 0u) ? blkNum : 1u;
    uint32_t bPer = B / safeBlkNum;
    uint32_t bRem = B % safeBlkNum;
    bStart = blkIdx * bPer + (blkIdx < bRem ? blkIdx : bRem);
    myB = bPer + (blkIdx < bRem ? 1u : 0u);
    return myB > 0u;
}

static __aicore__ __attribute__((always_inline)) inline bool RvCheckScalarC1FastOk(
    uint32_t sb, uint32_t qb, float sq, float sm, float eps) {
    return ((sb & 0x7FFFFFFFu) < 0x7F800000u) && ((qb & 0x7FFFFFFFu) < 0x7F800000u) &&
           (sm <= 0.98f * sq) && (sq == 0.0f || sq >= 1.0e-30f) && (eps > 0.0f);
}

}  // namespace revin_v9

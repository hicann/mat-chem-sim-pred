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

#pragma STDC FP_CONTRACT OFF
#include <cstdint>
#include "kernel_operator.h"

namespace cg_exact {

static __attribute__((always_inline)) __aicore__ inline uint64_t Jam(uint64_t x, uint32_t shift) {
    return shift == 0 ? x : (shift >= 64 ? (x ? 1ULL : 0ULL) : ((x >> shift) | ((x << (64 - shift)) != 0ULL)));
}

static __attribute__((always_inline)) __aicore__ inline float BitsToFloat(uint32_t bits) {
    union { uint32_t u; float f; } v;
    v.u = bits;
    return v.f;
}

static __attribute__((always_inline)) __aicore__ inline uint32_t FloatToBits(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return v.u;
}

static __attribute__((always_inline)) __aicore__ inline float Pack(uint64_t m, int32_t e, uint32_t sign) {
    if (!m) return BitsToFloat(sign << 31);
    if (m & (1ULL << 61)) { m = Jam(m, 1); ++e; }
    while (m < (1ULL << 60)) { m <<= 1; --e; }
    if (e > 127) return BitsToFloat((sign << 31) | 0x7f800000U);
    if (e < -150) return BitsToFloat(sign << 31);
    uint32_t shift = 37U + (e < -126 ? static_cast<uint32_t>(-126 - e) : 0U);
    uint64_t q = m >> shift;
    uint64_t rem = m & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1U);
    if (rem > half || (rem == half && (q & 1ULL))) ++q;
    if (e < -126) return BitsToFloat((sign << 31) | static_cast<uint32_t>(q));
    if (q == (1ULL << 24)) { q >>= 1; ++e; }
    if (e > 127) return BitsToFloat((sign << 31) | 0x7f800000U);
    return BitsToFloat((sign << 31) | (static_cast<uint32_t>(e + 127) << 23) | (static_cast<uint32_t>(q) & 0x7fffffU));
}

static __attribute__((always_inline)) __aicore__ inline bool FmaSpecial(
    uint32_t xa, uint32_t xb, uint32_t xc, uint32_t sp, uint32_t sc, float c, float& res) {
    if (xa > 0x7f800000U || xb > 0x7f800000U || xc > 0x7f800000U) {
        res = BitsToFloat(0x7fc00000U);
        return true;
    }
    if (xa == 0x7f800000U || xb == 0x7f800000U) {
        bool invalid = (xa == 0U || xb == 0U || (xc == 0x7f800000U && sp != sc));
        res = invalid ? BitsToFloat(0x7fc00000U) : BitsToFloat((sp << 31) | 0x7f800000U);
        return true;
    }
    if (xc == 0x7f800000U) {
        res = c;
        return true;
    }
    return false;
}

static __attribute__((always_inline)) __aicore__ inline uint64_t FmaMant(uint32_t x) {
    return (x & 0x7fffffU) | ((x >> 23) ? 0x800000U : 0U);
}

static __attribute__((always_inline)) __aicore__ inline int32_t FmaExp(uint32_t x) {
    return (x >> 23) ? static_cast<int32_t>(x >> 23) - 150 : -149;
}

static __attribute__((always_inline)) __aicore__ inline float FmaCombine(
    uint64_t mp, int32_t ep, uint32_t sp, uint64_t mc, int32_t ec, uint32_t sc) {
    while (mp < (1ULL << 60)) { mp <<= 1; --ep; }
    if (!mc) return Pack(mp, ep, sp);
    while (mc < (1ULL << 60)) { mc <<= 1; --ec; }
    if (ep < ec || (ep == ec && mp < mc)) {
        uint64_t tm = mp; mp = mc; mc = tm;
        int32_t te = ep; ep = ec; ec = te;
        uint32_t ts = sp; sp = sc; sc = ts;
    }
    mc = Jam(mc, static_cast<uint32_t>(ep - ec));
    uint64_t res = (sp == sc) ? (mp + mc) : (mp - mc);
    return res ? Pack(res, ep, sp) : BitsToFloat(0U);
}

static __attribute__((always_inline)) __aicore__ inline float Fma(float a, float b, float c) {
    uint32_t au = FloatToBits(a), bu = FloatToBits(b), cu = FloatToBits(c);
    uint32_t xa = au & 0x7fffffffU, xb = bu & 0x7fffffffU, xc = cu & 0x7fffffffU;
    uint32_t sp = (au ^ bu) >> 31, sc = cu >> 31;
    float spec = 0.0f;
    if (FmaSpecial(xa, xb, xc, sp, sc, c, spec)) return spec;
    uint64_t mp = FmaMant(xa) * FmaMant(xb);
    uint64_t mc = FmaMant(xc);
    if (!mp) {
        return mc ? c : BitsToFloat(((sp == sc) ? sp : 0U) << 31);
    }
    return FmaCombine(mp, FmaExp(xa) + FmaExp(xb) + 60, sp, mc, FmaExp(xc) + 60, sc);
}

static __attribute__((always_inline)) __aicore__ inline float StrictMul(float x, float y) {
    volatile float r = x * y;
    return r;
}

static __attribute__((always_inline)) __aicore__ inline float Dot4Exact(const float* x, const float* y, uint32_t n) {
    float l0 = StrictMul(x[0], y[0]);
    float l1 = (n > 1U) ? StrictMul(x[1], y[1]) : 0.0f;
    float l2 = (n > 2U) ? StrictMul(x[2], y[2]) : 0.0f;
    float l3 = (n > 3U) ? StrictMul(x[3], y[3]) : 0.0f;
    if (n > 4U) {
        l0 = Fma(x[4], y[4], l0);
        if (n > 5U) l1 = Fma(x[5], y[5], l1);
        if (n > 6U) l2 = Fma(x[6], y[6], l2);
    }
    return (l0 + l1) + (l2 + l3);
}

}  // namespace cg_exact

namespace cg_v19 {
using namespace AscendC;

struct Params {
    uint32_t rows;
    uint32_t paths;
    uint32_t ca;
    uint32_t cb;
    uint32_t wm;
    uint32_t width;
};

static __attribute__((always_inline)) __aicore__ inline Params UnpackCubeParams(uint64_t pk, uint32_t& cacheMode) {
    Params p;
    p.rows    = static_cast<uint32_t>(pk & 0x7FFFFFFULL);
    p.paths   = static_cast<uint32_t>((pk >> 27) & 0xFFULL);
    p.ca      = static_cast<uint32_t>((pk >> 35) & 0xFULL);
    p.cb      = static_cast<uint32_t>((pk >> 39) & 0xFULL);
    p.wm      = static_cast<uint32_t>((pk >> 43) & 0xFULL);
    p.width   = static_cast<uint32_t>((pk >> 47) & 0x3FULL);
    cacheMode = static_cast<uint32_t>((pk >> 53) & 0x3ULL);
    return p;
}

static __attribute__((always_inline)) __aicore__ inline Params UnpackSmallParams(uint64_t pk) {
    Params p;
    p.rows  = static_cast<uint32_t>(pk & 0xFFFFULL);
    p.paths = static_cast<uint32_t>((pk >> 16) & 0xFFULL);
    p.ca    = static_cast<uint32_t>((pk >> 24) & 0xFULL);
    p.cb    = static_cast<uint32_t>((pk >> 28) & 0xFULL);
    p.wm    = static_cast<uint32_t>((pk >> 32) & 0xFULL);
    p.width = static_cast<uint32_t>((pk >> 36) & 0xFFULL);
    return p;
}

constexpr float FMA_WEFF_THRESH_SQ     = 1.55e-4f * 1.55e-4f;
constexpr float FMA_PATH_THRESH_SQ     = 2.45e-5f * 2.45e-5f;
constexpr float NOFMA_WEFF_THRESH_SQ   = 6.0e-4f * 6.0e-4f;
constexpr float NOFMA_PATH_THRESH_SQ   = 2.2e-4f * 2.2e-4f;
constexpr float GUARD_CANCEL_THRESH_SQ = 2.5e-2f * 2.5e-2f;
constexpr uint32_t MAX_CLUSTERS   = 28U;
constexpr uint32_t Q_PK_CAP       = 4096U;
constexpr uint32_t AIV_META_BYTES = 256U;
constexpr uint32_t AIV_ROW_BYTES  = Q_PK_CAP * 4U;

constexpr uint32_t CLUSTER_WS_BYTES = 262144U;
constexpr uint32_t WS_AB0_OFF  = 0x00000U;
constexpr uint32_t WS_AB1_OFF  = 0x10000U;
constexpr uint32_t WS_AB2_OFF  = 0x20000U;
constexpr uint32_t WS_AB3_OFF  = 0x30000U;
constexpr uint32_t WS_P0_GLOB_BYTES = 25088U;

static __attribute__((always_inline)) __aicore__ inline uint32_t Align8(uint32_t x)  { return (x + 7U) & ~7U; }
static __attribute__((always_inline)) __aicore__ inline uint32_t Align16(uint32_t x) { return (x + 15U) & ~15U; }

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

template <typename T>
static __attribute__((always_inline)) __aicore__ inline __ubuf__ T* UbAt(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(byteOff));
}

static __attribute__((always_inline)) __aicore__ inline void VecMask64() {
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
}

static __attribute__((always_inline)) __aicore__ inline void VecMaskN(uint32_t n) {
    set_mask_norm();
    set_vector_mask(0ULL, (n >= 64U) ? ~0ULL : ((1ULL << n) - 1ULL));
}

static __attribute__((always_inline)) __aicore__ inline void LoadBytesB32(
    __ubuf__ void* dst, const __gm__ void* src, uint32_t bytes) {
    copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ void*>(src), 0, 1, bytes, 0, 0, 0, 0);
}

static __attribute__((always_inline)) __aicore__ inline void Load32B(
    __ubuf__ void* dst, const __gm__ void* src, uint32_t bytes) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>((bytes + 31U) >> 5), 0, 0);
}

static __attribute__((always_inline)) __aicore__ inline void StoreBytesB32(
    __gm__ void* dst, __ubuf__ void* src, uint32_t bytes) {
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0);
}

static __attribute__((always_inline)) __aicore__ inline bool ValidateSinglePathUb(
    const __ubuf__ int32_t* paths, const Params& p, int32_t limit, uint32_t offsets[5], uint32_t& seenMask) {
    int32_t lo = paths[0], oa = paths[1], ob = paths[2], oo = paths[3];
    if (lo < 0 || lo > limit || oa != 0 || ob != 0 || oo != 0) return false;
    uint32_t w = static_cast<uint32_t>(2 * lo + 1);
    if (w != p.width || w > p.wm) return false;
    seenMask = (1U << static_cast<uint32_t>(lo));
    offsets[lo] = 0U;
    return true;
}

static __attribute__((always_inline)) __aicore__ inline bool ValidatePathsUb(
    const __ubuf__ int32_t* paths, const Params& p, uint32_t offsets[5], uint32_t& seenMask) {
    int32_t limit = (static_cast<int32_t>(p.ca + p.cb) - 2) / 2;
    if (limit > 4) limit = 4;
    if (p.paths == 1U) return ValidateSinglePathUb(paths, p, limit, offsets, seenMask);
    seenMask = 0U;
    int32_t maxlo = -1;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        int32_t lo = paths[j * 4U], oa = paths[j * 4U + 1U], ob = paths[j * 4U + 2U];
        if (lo < 0 || lo > limit || oa != 0 || ob != 0) return false;
        seenMask |= (1U << static_cast<uint32_t>(lo));
        if (lo > maxlo) maxlo = lo;
    }
    uint32_t w = 0U;
    for (uint32_t lo = 0U; lo < 5U; ++lo) {
        offsets[lo] = w;
        if (seenMask & (1U << lo)) w += 2U * lo + 1U;
    }
    if (w != p.width || static_cast<uint32_t>(2 * maxlo + 1) > p.wm) return false;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint32_t lo = static_cast<uint32_t>(paths[j * 4U]);
        if (paths[j * 4U + 3U] != static_cast<int32_t>(offsets[lo])) return false;
    }
    return true;
}

static __attribute__((always_inline)) __aicore__ inline void SetupVnchw16x8(
    __ubuf__ float* dst, __ubuf__ float* src, uint32_t r0, uint32_t srcStride, uint32_t dstColStride) {
    uint64_t va[8];
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        va[i] = reinterpret_cast<uint64_t>(src + (r0 + i) * srcStride);
    }
    set_va_reg_sb(VA2, va);
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        va[i] = reinterpret_cast<uint64_t>(src + (r0 + 8U + i) * srcStride);
    }
    set_va_reg_sb(VA3, va);
    #pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        va[2U * c]      = reinterpret_cast<uint64_t>(dst + c * dstColStride + r0);
        va[2U * c + 1U] = reinterpret_cast<uint64_t>(dst + c * dstColStride + r0 + 8U);
    }
    set_va_reg_sb(VA0, va);
    #pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        va[2U * c]      = reinterpret_cast<uint64_t>(dst + (c + 4U) * dstColStride + r0);
        va[2U * c + 1U] = reinterpret_cast<uint64_t>(dst + (c + 4U) * dstColStride + r0 + 8U);
    }
    set_va_reg_sb(VA1, va);
}

static __attribute__((always_inline)) __aicore__ inline void TransposeToStrideUb(
    __ubuf__ float* dst, __ubuf__ float* src, uint32_t rows, uint32_t cols, uint32_t dstRowStride) {
    uint32_t rowGroups = (rows + 15U) >> 4;
    uint8_t colReps = static_cast<uint8_t>((cols + 7U) >> 3);
    for (uint32_t rg = 0U; rg < rowGroups; ++rg) {
        SetupVnchw16x8(dst, src, rg << 4, 64U, dstRowStride);
        if (colReps == 1U) {
            scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        } else {
            scatter_vnchwconv_b32(VA0, VA2, colReps, static_cast<uint16_t>(dstRowStride), 1);
        }
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Transpose64x8To8x64(
    __ubuf__ float* dst, __ubuf__ float* src) {
    #pragma unroll
    for (uint32_t rg = 0U; rg < 4U; ++rg) {
        SetupVnchw16x8(dst, src, rg << 4, 8U, 64U);
        scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void WriteDeint3Masks(
    __ubuf__ uint64_t* m0, __ubuf__ uint64_t* m1, __ubuf__ uint64_t* m2) {
    constexpr uint64_t P0 = 0x9249249249249249ULL;
    constexpr uint64_t P1 = 0x2492492492492492ULL;
    constexpr uint64_t P2 = 0x4924924924924924ULL;
    m0[0] = P0; m0[1] = P2; m0[2] = P1;
    m1[0] = P1; m1[1] = P0; m1[2] = P2;
    m2[0] = P2; m2[1] = P1; m2[2] = P0;
}

static __attribute__((always_inline)) __aicore__ inline void Deint3OneUb(
    __ubuf__ float* d0, __ubuf__ float* d1, __ubuf__ float* d2, __ubuf__ float* src,
    __ubuf__ uint64_t* m0, __ubuf__ uint64_t* m1, __ubuf__ uint64_t* m2) {
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(d0), reinterpret_cast<__ubuf__ uint32_t*>(src),
              reinterpret_cast<__ubuf__ uint32_t*>(m0), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(d1), reinterpret_cast<__ubuf__ uint32_t*>(src),
              reinterpret_cast<__ubuf__ uint32_t*>(m1), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(d2), reinterpret_cast<__ubuf__ uint32_t*>(src),
              reinterpret_cast<__ubuf__ uint32_t*>(m2), 1, 1, 0, 8, 0);
}

static __attribute__((always_inline)) __aicore__ inline void Deint3PairUb(
    __ubuf__ float* a0, __ubuf__ float* a1, __ubuf__ float* a2,
    __ubuf__ float* b0, __ubuf__ float* b1, __ubuf__ float* b2,
    __ubuf__ float* ain, __ubuf__ float* bin, uint32_t nr,
    __ubuf__ uint64_t* m0, __ubuf__ uint64_t* m1, __ubuf__ uint64_t* m2) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nr * 3U));
    Deint3OneUb(a0, a1, a2, ain, m0, m1, m2);
    Deint3OneUb(b0, b1, b2, bin, m0, m1, m2);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19

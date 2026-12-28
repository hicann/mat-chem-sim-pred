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

#ifdef __DAV_C220_VEC__

namespace ylm_v14 {
using namespace AscendC;

constexpr float R2_MIN_FAST = 1e-16f;
constexpr float R2_MAX_FAST = 1e16f;

template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ float* UbF32()
{
    return reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(OFF));
}

template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint32_t* UbU32()
{
    return reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(OFF));
}

template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint16_t* UbU16()
{
    return reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(OFF));
}

template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint64_t* UbU64()
{
    return reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(OFF));
}

template <uint32_t OFF>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint8_t* UbU8()
{
    return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(OFF));
}

static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint32_t* UbU32At(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(0) + byteOff);
}

static __aicore__ __attribute__((always_inline)) inline void ResetMask()
{
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

struct DfPair {
    float hi;
    float lo;
};

__aicore__ constexpr DfPair DfSplit(float a)
{
    float c = 4097.0f * a;
    float hi = c - (c - a);
    return DfPair{hi, a - hi};
}

__aicore__ constexpr DfPair DfTwoSum(float a, float b)
{
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return DfPair{s, e};
}

__aicore__ constexpr DfPair DfTwoProd(float a, float b)
{
    float p = a * b;
    DfPair as = DfSplit(a);
    DfPair bs = DfSplit(b);
    float e = (((as.hi * bs.hi - p) + as.hi * bs.lo) + as.lo * bs.hi) + as.lo * bs.lo;
    return DfPair{p, e};
}

__aicore__ constexpr DfPair DfAdd(DfPair a, DfPair b)
{
    DfPair s = DfTwoSum(a.hi, b.hi);
    return DfTwoSum(s.hi, s.lo + (a.lo + b.lo));
}

__aicore__ constexpr DfPair DfSub(DfPair a, DfPair b)
{
    return DfAdd(a, DfPair{-b.hi, -b.lo});
}

__aicore__ constexpr DfPair DfMul(DfPair a, DfPair b)
{
    DfPair p = DfTwoProd(a.hi, b.hi);
    return DfTwoSum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

__aicore__ constexpr DfPair DfDiv(DfPair a, DfPair b)
{
    float q1 = a.hi / b.hi;
    DfPair r1 = DfSub(a, DfMul(DfPair{q1, 0.0f}, b));
    float q2 = r1.hi / b.hi;
    DfPair r2 = DfSub(r1, DfMul(DfPair{q2, 0.0f}, b));
    float q3 = r2.hi / b.hi;
    return DfAdd(DfTwoSum(q1, q2), DfPair{q3, 0.0f});
}

__aicore__ constexpr float DfSqrtRatio(int32_t numI, int32_t denI)
{
    constexpr DfPair FOUR_PI_DF{12.56637096405029296875f, -3.4969111983955372e-7f};
    DfPair den = DfMul(FOUR_PI_DF, DfPair{static_cast<float>(denI), 0.0f});
    DfPair x = DfDiv(DfPair{static_cast<float>(numI), 0.0f}, den);
    DfPair g = (x.hi >= 1.0f) ? x : DfPair{1.0f, 0.0f};
    for (int32_t i = 0; i < 28; ++i) {
        DfPair q = DfDiv(x, g);
        DfPair s = DfAdd(g, q);
        g = DfPair{0.5f * s.hi, 0.5f * s.lo};
    }
    return g.hi + g.lo;
}

template <uint32_t LMAX>
struct NormTable {
    static constexpr uint32_t K = ((LMAX + 1u) * (LMAX + 2u)) >> 1;
    static constexpr uint32_t CAP = (K > 15u) ? K : 15u;
    float v[CAP];
};

template <uint32_t LMAX>
__aicore__ constexpr NormTable<LMAX> MakeNormTable()
{
    NormTable<LMAX> t{};
    int32_t idx = 0;
    int32_t lmaxI = static_cast<int32_t>(LMAX);
    for (int32_t l = 0; l <= lmaxI; ++l) {
        int32_t fr = 1;
        for (int32_t m = 0; m <= l; ++m) {
            if (m > 0) {
                fr *= (l + m) * (l - m + 1);
            }
            int32_t num = (2 * l + 1) * (m == 0 ? 1 : 2);
            t.v[idx] = DfSqrtRatio(num, fr);
            ++idx;
        }
    }
    if constexpr (LMAX >= 1u) {
        t.v[2] = t.v[1];
    }
    return t;
}

template <uint32_t LMAX>
__aicore__ constexpr float NormAt(uint32_t idx)
{
    constexpr NormTable<LMAX> T = MakeNormTable<LMAX>();
    return T.v[idx];
}

static __aicore__ __attribute__((always_inline)) inline float FastRsqrt3S(float x)
{
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    float xh = 0.5f * x;
    v.u = 0x5f375a86u - (v.u >> 1);
    float y = v.f;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}

template <ub_addr8_t REG, uint32_t BASE, uint32_t STEP>
static __aicore__ __attribute__((always_inline)) inline void SetVaStrided8()
{
    uint64_t va[8] = {
        static_cast<uint64_t>(BASE + 0u * STEP), static_cast<uint64_t>(BASE + 1u * STEP),
        static_cast<uint64_t>(BASE + 2u * STEP), static_cast<uint64_t>(BASE + 3u * STEP),
        static_cast<uint64_t>(BASE + 4u * STEP), static_cast<uint64_t>(BASE + 5u * STEP),
        static_cast<uint64_t>(BASE + 6u * STEP), static_cast<uint64_t>(BASE + 7u * STEP)
    };
    set_va_reg_sb(REG, va);
}

template <ub_addr8_t REG>
static __aicore__ __attribute__((always_inline)) inline void SetVaPair4(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3)
{
    uint64_t va[8] = {
        static_cast<uint64_t>(b0), static_cast<uint64_t>(b0 + 256u),
        static_cast<uint64_t>(b1), static_cast<uint64_t>(b1 + 256u),
        static_cast<uint64_t>(b2), static_cast<uint64_t>(b2 + 256u),
        static_cast<uint64_t>(b3), static_cast<uint64_t>(b3 + 256u)
    };
    set_va_reg_sb(REG, va);
}

template <uint32_t UB_IN, uint32_t TX, uint32_t TY, uint32_t TZ>
static __aicore__ __attribute__((always_inline)) inline void DeinterleavePass1(
    uint8_t reps128, uint16_t s16, uint16_t sSrc1, bool signalMte2)
{
    SetVaStrided8<VA2, UB_IN + 0u, 96u>();
    SetVaStrided8<VA3, UB_IN + 768u, 96u>();
    SetVaPair4<VA0>(TX + 0u, TY + 0u, TZ + 0u, TX + 32u);
    SetVaPair4<VA1>(TY + 32u, TZ + 32u, TX + 64u, TY + 64u);
    scatter_vnchwconv_b32(VA0, VA2, reps128, s16, sSrc1);

    SetVaStrided8<VA6, UB_IN + 32u, 96u>();
    SetVaStrided8<VA7, UB_IN + 800u, 96u>();
    SetVaPair4<VA4>(TZ + 64u, TX + 96u, TY + 96u, TZ + 96u);
    SetVaPair4<VA5>(TX + 128u, TY + 128u, TZ + 128u, TX + 160u);
    scatter_vnchwconv_b32(VA4, VA6, reps128, s16, sSrc1);

    SetVaStrided8<VA2, UB_IN + 64u, 96u>();
    SetVaStrided8<VA3, UB_IN + 832u, 96u>();
    SetVaPair4<VA0>(TY + 160u, TZ + 160u, TX + 192u, TY + 192u);
    SetVaPair4<VA1>(TZ + 192u, TX + 224u, TY + 224u, TZ + 224u);
    scatter_vnchwconv_b32(VA0, VA2, reps128, s16, sSrc1);
    if (signalMte2) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
}

template <uint32_t SRC, uint32_t DST, bool USE_HIGH_VA, bool BARRIER_BEFORE>
static __aicore__ __attribute__((always_inline)) inline void DeinterleavePass2Chan(
    uint8_t reps128, uint16_t s16)
{
    constexpr ub_addr8_t D0 = USE_HIGH_VA ? VA4 : VA0;
    constexpr ub_addr8_t D1 = USE_HIGH_VA ? VA5 : VA1;
    constexpr ub_addr8_t S0 = USE_HIGH_VA ? VA6 : VA2;
    constexpr ub_addr8_t S1 = USE_HIGH_VA ? VA7 : VA3;
    SetVaStrided8<S0, SRC + 0u, 32u>();
    SetVaStrided8<S1, SRC + 256u, 32u>();
    SetVaPair4<D0>(DST + 0u, DST + 32u, DST + 64u, DST + 96u);
    SetVaPair4<D1>(DST + 128u, DST + 160u, DST + 192u, DST + 224u);
    if constexpr (BARRIER_BEFORE) {
        pipe_barrier(PIPE_V);
    }
    if constexpr (USE_HIGH_VA) {
        scatter_vnchwconv_b32(VA4, VA6, reps128, s16, s16);
    } else {
        scatter_vnchwconv_b32(VA0, VA2, reps128, s16, s16);
    }
}

template <uint32_t UB_IN, uint32_t TX, uint32_t TY, uint32_t TZ, uint32_t W0, uint32_t W1, uint32_t W2>
static __aicore__ __attribute__((always_inline)) inline void Deinterleave2Pass(uint32_t curRows, bool signalMte2)
{
    uint8_t reps128 = static_cast<uint8_t>((curRows + 127u) >> 7);
    uint16_t sSrc1 = (reps128 == 1u) ? 0u : 48u;
    uint16_t s16 = (reps128 == 1u) ? 0u : 16u;
    DeinterleavePass1<UB_IN, TX, TY, TZ>(reps128, s16, sSrc1, signalMte2);
    DeinterleavePass2Chan<TX, W0, true, true>(reps128, s16);
    DeinterleavePass2Chan<TY, W1, false, false>(reps128, s16);
    DeinterleavePass2Chan<TZ, W2, true, false>(reps128, s16);
    pipe_barrier(PIPE_V);
}

template <uint32_t UB_M0>
static __aicore__ __attribute__((always_inline)) inline void BuildDeinterleaveMask21()
{
    uint64_t p0 = 0x9249249249249249ULL;
    __ubuf__ uint64_t* p = UbU64<UB_M0>();
    p[0] = p0;
    p[4] = p0 >> 1;
    p[8] = p0 >> 2;
}

template <uint32_t UB_M0>
static __aicore__ __attribute__((always_inline)) inline void BuildDeinterleaveMask64()
{
    uint64_t p0 = 0x9249249249249249ULL;
    uint64_t p2 = p0 >> 1;
    uint64_t p1 = p0 >> 2;
    __ubuf__ uint64_t* p = UbU64<UB_M0>();
    p[0] = p0;
    p[1] = p2;
    p[2] = p1;
    p[4] = p2;
    p[5] = p1;
    p[6] = p0;
    p[8] = p1;
    p[9] = p0;
    p[10] = p2;
}

template <uint32_t UB_M0, uint32_t MAX_ROWS>
static __aicore__ __attribute__((always_inline)) inline void BuildDeinterleaveMaskMed()
{
    uint64_t p0 = 0x9249249249249249ULL;
    uint64_t p2 = p0 >> 1;
    uint64_t p1 = p0 >> 2;
    constexpr uint32_t WORDS = (MAX_ROWS * 3u + 63u) >> 6;
    constexpr uint32_t TOTAL_U64 = (WORDS + 8u + 3u) & ~3u;
    constexpr uint32_t TRIPLETS = TOTAL_U64 / 3u;
    constexpr uint32_t REM = TOTAL_U64 - TRIPLETS * 3u;
    __ubuf__ uint64_t* p = UbU64<UB_M0>();
    for (uint32_t i = 0u; i < TRIPLETS; ++i) {
        uint32_t d = i * 3u;
        p[d + 0u] = p0;
        p[d + 1u] = p2;
        p[d + 2u] = p1;
    }
    if constexpr (REM >= 1u) {
        p[TRIPLETS * 3u + 0u] = p0;
    }
    if constexpr (REM >= 2u) {
        p[TRIPLETS * 3u + 1u] = p2;
    }
}

template <typename P, uint32_t BASE, ub_addr8_t REG>
static __aicore__ __attribute__((always_inline)) inline void LoadSrcVaSlot(uint32_t byteOff)
{
    uint64_t va[8] = {
        static_cast<uint64_t>(P::SRC_VA[BASE + 0u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 1u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 2u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 3u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 4u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 5u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 6u] + byteOff),
        static_cast<uint64_t>(P::SRC_VA[BASE + 7u] + byteOff)
    };
    set_va_reg_sb(REG, va);
}

template <typename P, uint32_t BASE, ub_addr8_t REG>
static __aicore__ __attribute__((always_inline)) inline void LoadDstVaSlot()
{
    uint64_t va[8] = {
        static_cast<uint64_t>(P::DST_VA[BASE + 0u]), static_cast<uint64_t>(P::DST_VA[BASE + 1u]),
        static_cast<uint64_t>(P::DST_VA[BASE + 2u]), static_cast<uint64_t>(P::DST_VA[BASE + 3u]),
        static_cast<uint64_t>(P::DST_VA[BASE + 4u]), static_cast<uint64_t>(P::DST_VA[BASE + 5u]),
        static_cast<uint64_t>(P::DST_VA[BASE + 6u]), static_cast<uint64_t>(P::DST_VA[BASE + 7u])
    };
    set_va_reg_sb(REG, va);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void LoadSrcVA(uint32_t byteOff = 0u)
{
    LoadSrcVaSlot<P, 0u, VA2>(byteOff);
    LoadSrcVaSlot<P, 8u, VA3>(byteOff);
    if constexpr (P::LMAX == 4u) {
        LoadSrcVaSlot<P, 16u, VA6>(byteOff);
        LoadSrcVaSlot<P, 24u, VA7>(byteOff);
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void LoadDstVA()
{
    LoadDstVaSlot<P, 0u, VA0>();
    LoadDstVaSlot<P, 8u, VA1>();
    if constexpr (P::LMAX == 4u) {
        LoadDstVaSlot<P, 16u, VA4>();
        LoadDstVaSlot<P, 24u, VA5>();
    }
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void TransposeOnly(uint32_t rows)
{
    uint8_t n8 = static_cast<uint8_t>((rows + 7u) >> 3);
    uint16_t sSrc = (n8 == 1u) ? 0u : 1u;
    if constexpr (LMAX == 4u) {
        uint16_t sDst = (n8 == 1u) ? 0u : 32u;
        scatter_vnchwconv_b32(VA0, VA2, n8, sDst, sSrc);
        scatter_vnchwconv_b32(VA4, VA6, n8, sDst, sSrc);
    } else {
        uint16_t sDst = (n8 == 1u) ? 0u : 16u;
        scatter_vnchwconv_b32(VA0, VA2, n8, sDst, sSrc);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t LMAX, uint32_t PAD_OUT, uint32_t UB_PMASK>
static __aicore__ __attribute__((always_inline)) inline void PackOnly(uint32_t outOff, uint32_t rows)
{
    set_mask_count();
    if constexpr (LMAX == 4u) {
        set_vector_mask(0ULL, static_cast<uint64_t>(rows << 5));
    } else {
        set_vector_mask(0ULL, static_cast<uint64_t>(rows << 4));
    }
    vreducev2(UbU32At(outOff), UbU32<PAD_OUT>(), UbU32<UB_PMASK>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMask();
    pipe_barrier(PIPE_V);
}

}  // namespace ylm_v14

#endif  // __DAV_C220_VEC__

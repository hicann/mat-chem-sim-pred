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

#if defined(__NPU_DEVICE__) && !defined(__DAV_C220_CUBE__) && !defined(L2_CACHE_HINT)
#define L2_CACHE_HINT 1
#endif
#include "kernel_operator.h"
#include "quant_scale_calib_tiling.h"

namespace QuantV4 {
using namespace AscendC;

#define QUANT_NOINLINE __attribute__((noinline)) __aicore__ inline
#define QSC_INLINE static __aicore__ __attribute__((always_inline)) inline

using ::QuantArgs;
using ::QuantPctArgs;

struct QuantPctFastArgs {
    uint16_t rows;
    uint16_t channels;
    int16_t qmin;
    int16_t qmax;
    uint16_t k0Full;
    uint16_t k1Full;
    uint32_t lerpFlags;
    uint32_t alignFlags;
    float invDenomHi;
    float denomF;
    float qminF;
    float qmaxF;
    float qmaxM1F;
    float qLoF;
    float oneMinusQHiF;
    float w0FullF;
    float w1RemFullF;
    float w0mF;
    float w1mF;
    float qHiF;
    float qLoDivF;
};

struct QuantTinySymArgs {
    uint16_t rows;
    uint16_t channels;
    int16_t qmin;
    int16_t qmax;
    uint32_t alignFlags;
    float invDenomHi;
    float denomF;
    float qminF;
    float qmaxF;
    float qHiF;
    float qLoDivF;
};

QSC_INLINE uint32_t FloatToBits(float x)
{
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    return v.u;
}

QSC_INLINE float BitsToFloat(uint32_t u)
{
    union {
        float f;
        uint32_t u;
    } v;
    v.u = u;
    return v.f;
}

QSC_INLINE uint32_t Clz64Fast(uint64_t x)
{
    return static_cast<uint32_t>(clz(x));
}

struct F64 {
    uint64_t bits;
    __aicore__ inline F64() : bits(0ULL) {}
    __aicore__ explicit inline F64(uint64_t rawBits, int) : bits(rawBits) {}

    __aicore__ inline F64(float x)
    {
        uint32_t u = FloatToBits(x);
        uint64_t sign = static_cast<uint64_t>(u >> 31) << 63;
        uint32_t m = u & 0x7FFFFFU;
        int32_t e = static_cast<int32_t>((u >> 23) & 255U);
        if (e == 0) {
            if (m == 0U) {
                bits = sign;
                return;
            }
            uint32_t sh = Clz64Fast(static_cast<uint64_t>(m)) - 40U;
            m <<= sh;
            e = -126 - static_cast<int32_t>(sh);
        } else {
            m |= 0x800000U;
            e -= 127;
        }
        bits = sign | (static_cast<uint64_t>(e + 1023) << 52) | (static_cast<uint64_t>(m & 0x7FFFFFU) << 29);
    }

    __aicore__ static inline F64 FromI32(int32_t v)
    {
        if (v == 0) {
            return F64();
        }
        uint64_t sign = (v < 0) ? (1ULL << 63) : 0ULL;
        uint64_t a = (v < 0) ? static_cast<uint64_t>(-static_cast<int64_t>(v)) : static_cast<uint64_t>(v);
        uint32_t lz = Clz64Fast(a);
        int32_t e = 63 - static_cast<int32_t>(lz);
        uint64_t m = (e <= 52) ? (a << (52 - e)) : (a >> (e - 52));
        return F64(sign | (static_cast<uint64_t>(e + 1023) << 52) | (m & ((1ULL << 52) - 1ULL)), 0);
    }

    __aicore__ static inline F64 FromU32(uint32_t a)
    {
        if (a == 0U) {
            return F64();
        }
        uint64_t v = static_cast<uint64_t>(a);
        uint32_t lz = Clz64Fast(v);
        int32_t e = 63 - static_cast<int32_t>(lz);
        uint64_t m = v << (52 - e);
        return F64((static_cast<uint64_t>(e + 1023) << 52) | (m & ((1ULL << 52) - 1ULL)), 0);
    }

    __aicore__ inline uint64_t Mant() const { return (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52); }
    __aicore__ inline int32_t Exp() const { return static_cast<int32_t>((bits >> 52) & 2047ULL) - 1023; }
    __aicore__ inline bool IsZero() const { return (bits << 1) == 0ULL; }
    __aicore__ inline bool IsNeg() const { return (bits >> 63) != 0ULL; }

    __aicore__ static inline uint64_t ShrSticky(uint64_t x, uint32_t n)
    {
        if (n == 0U) {
            return x;
        }
        if (n >= 64U) {
            return (x != 0ULL) ? 1ULL : 0ULL;
        }
        return (x >> n) | (((x << (64U - n)) != 0ULL) ? 1ULL : 0ULL);
    }

    __aicore__ static inline F64 Pack(uint64_t m, int32_t e, uint64_t sign)
    {
        if (m == 0ULL) {
            return F64();
        }
        uint32_t lz = Clz64Fast(m);
        if (lz < 8U) {
            uint32_t sh = 8U - lz;
            m = ShrSticky(m, sh);
            e += static_cast<int32_t>(sh);
        } else if (lz > 8U) {
            uint32_t sh = lz - 8U;
            m <<= sh;
            e -= static_cast<int32_t>(sh);
        }
        uint64_t tail = m & 7ULL;
        m >>= 3;
        if (tail > 4ULL || (tail == 4ULL && ((m & 1ULL) != 0ULL))) {
            ++m;
        }
        if (m == (1ULL << 53)) {
            m >>= 1;
            ++e;
        }
        return F64(sign | (static_cast<uint64_t>(e + 1023) << 52) | (m & ((1ULL << 52) - 1ULL)), 0);
    }

    __aicore__ inline F64 Neg() const { return F64(bits ^ (1ULL << 63), 0); }
    __aicore__ inline F64 Abs() const { return F64(bits & ~(1ULL << 63), 0); }
    __aicore__ inline F64 operator-() const { return Neg(); }

    __aicore__ inline F64 operator+(F64 b) const
    {
        if (IsZero()) {
            return b;
        }
        if (b.IsZero()) {
            return *this;
        }
        F64 a = *this;
        if ((a.bits & ~(1ULL << 63)) < (b.bits & ~(1ULL << 63))) {
            F64 t = a;
            a = b;
            b = t;
        }
        uint64_t am = a.Mant() << 3;
        uint64_t bm = ShrSticky(b.Mant() << 3, static_cast<uint32_t>(a.Exp() - b.Exp()));
        uint64_t m = (((a.bits ^ b.bits) >> 63) != 0ULL) ? (am - bm) : (am + bm);
        return Pack(m, a.Exp(), a.bits & (1ULL << 63));
    }

    __aicore__ inline F64 operator-(F64 b) const { return *this + b.Neg(); }

    __aicore__ inline F64 operator*(F64 b) const
    {
        if (IsZero() || b.IsZero()) {
            return F64();
        }
        uint64_t am = Mant();
        uint64_t bm = b.Mant();
        uint64_t a0 = static_cast<uint32_t>(am);
        uint64_t a1 = am >> 32;
        uint64_t b0 = static_cast<uint32_t>(bm);
        uint64_t b1 = bm >> 32;
        uint64_t p = a0 * b0;
        uint64_t u = a0 * b1;
        uint64_t v = a1 * b0;
        uint64_t lo = p + (u << 32);
        uint64_t hi = a1 * b1 + (u >> 32) + (v >> 32) + (lo < p ? 1ULL : 0ULL);
        uint64_t nxt = lo + (v << 32);
        hi += (nxt < lo ? 1ULL : 0ULL);
        lo = nxt;
        uint32_t shift = ((hi & (1ULL << 41)) != 0ULL) ? 50U : 49U;
        uint64_t m = (hi << (64U - shift)) | (lo >> shift);
        if ((lo << (64U - shift)) != 0ULL) {
            m |= 1ULL;
        }
        return Pack(m, Exp() + b.Exp() + static_cast<int32_t>(shift) - 49, (bits ^ b.bits) & (1ULL << 63));
    }

    __aicore__ inline F64 Div(F64 b) const
    {
        if (IsZero() || b.IsZero()) {
            return F64();
        }
        uint64_t n = Mant();
        uint64_t d = b.Mant();
        int32_t e = Exp() - b.Exp();
        if (n < d) {
            n <<= 1;
            --e;
        }
        uint64_t rem = n - d;
        uint64_t m = 1ULL << 55;
        for (int32_t i = 54; i >= 0; --i) {
            rem <<= 1;
            if (rem >= d) {
                rem -= d;
                m |= (1ULL << i);
            }
        }
        if (rem != 0ULL) {
            m |= 1ULL;
        }
        return Pack(m, e, (bits ^ b.bits) & (1ULL << 63));
    }

    __aicore__ inline F64 operator/(F64 b) const { return Div(b); }
    __aicore__ inline bool operator==(F64 b) const { return bits == b.bits || (IsZero() && b.IsZero()); }

    __aicore__ inline bool operator<(F64 b) const
    {
        if (*this == b) {
            return false;
        }
        if (((bits ^ b.bits) >> 63) != 0ULL) {
            return IsNeg();
        }
        return IsNeg() ? (bits > b.bits) : (bits < b.bits);
    }

    __aicore__ inline bool operator>(F64 b) const { return b < *this; }
    __aicore__ inline bool operator<=(F64 b) const { return !(b < *this); }
    __aicore__ inline bool operator>=(F64 b) const { return !(*this < b); }

    __aicore__ inline uint32_t ToU32() const
    {
        if (IsZero() || Exp() < 0) {
            return 0U;
        }
        int32_t e = Exp();
        return (e >= 52) ? static_cast<uint32_t>(Mant() << (e - 52)) : static_cast<uint32_t>(Mant() >> (52 - e));
    }

    __aicore__ inline int32_t ToI32() const
    {
        uint32_t n = ToU32();
        return IsNeg() ? -static_cast<int32_t>(n) : static_cast<int32_t>(n);
    }

    __aicore__ inline float ToFloat() const
    {
        uint32_t sign = static_cast<uint32_t>(bits >> 32) & 0x80000000U;
        if (IsZero()) {
            return BitsToFloat(sign);
        }
        int32_t e = Exp();
        uint32_t shift = (e < -126) ? static_cast<uint32_t>(-126 - e + 29) : 29U;
        uint64_t m = Mant();
        uint64_t out = (shift >= 64U) ? 0ULL : (m >> shift);
        uint64_t lost = (shift >= 64U) ? m : (m & ((1ULL << shift) - 1ULL));
        uint64_t halfway = (shift >= 64U) ? ~0ULL : (1ULL << (shift - 1U));
        if (lost > halfway || (lost == halfway && ((out & 1ULL) != 0ULL))) {
            ++out;
        }
        if (e >= -126 && out >= (1ULL << 24)) {
            out >>= 1;
            ++e;
        }
        uint32_t exponent = (e < -126) ? 0U : static_cast<uint32_t>(e + 127);
        if (exponent == 0U && out >= (1ULL << 23)) {
            exponent = 1U;
        }
        return BitsToFloat(sign | (exponent << 23) | (static_cast<uint32_t>(out) & 0x7FFFFFU));
    }
};

QSC_INLINE uint32_t FloatToOrdered(float x)
{
    uint32_t u = FloatToBits(x);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

QSC_INLINE float OrderedToFloat(uint32_t k)
{
    uint32_t u = (k & 0x80000000U) ? (k ^ 0x80000000U) : ~k;
    return BitsToFloat(u);
}

QSC_INLINE int32_t RoundEvenF64(F64 x)
{
    int32_t k = x.ToI32();
    F64 f = x - F64::FromI32(k);
    F64 half(0.5f);
    F64 negHalf(-0.5f);
    if (f > half || (f == half && ((k & 1) != 0))) {
        ++k;
    } else if (f < negHalf || (f == negHalf && ((k & 1) != 0))) {
        --k;
    }
    return k;
}

}  // namespace QuantV4

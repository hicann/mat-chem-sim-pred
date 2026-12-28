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

namespace neighbor_v5 {

struct Real {
    uint64_t bits;
    __aicore__ inline Real() : bits(0ULL) {}
    __aicore__ inline uint64_t Mant() const { return (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52); }
    __aicore__ inline int32_t Exp() const { return static_cast<int32_t>((bits >> 52) & 2047ULL) - 1023; }
    __aicore__ inline bool IsZero() const { return (bits << 1) == 0ULL; }
    __aicore__ inline Real operator-() const { Real r; r.bits = bits ^ (1ULL << 63); return r; }
    __aicore__ inline bool operator==(Real b) const { return bits == b.bits || (IsZero() && b.IsZero()); }
    __aicore__ inline bool operator<(Real b) const
    {
        if (*this == b) return false;
        if ((bits ^ b.bits) >> 63) return (bits >> 63) != 0ULL;
        return (bits >> 63) ? (bits > b.bits) : (bits < b.bits);
    }
    __aicore__ inline bool operator>(Real b) const { return b < *this; }
};

struct RealU128 {
    uint64_t hi;
    uint64_t lo;
};

__aicore__ __attribute__((always_inline)) inline uint64_t RealShr(uint64_t x, uint32_t n)
{
    if (n == 0u) return x;
    if (n >= 64u) return x ? 1ULL : 0ULL;
    return (x >> n) | ((x << (64u - n)) != 0ULL ? 1ULL : 0ULL);
}

__attribute__((noinline)) __aicore__ inline Real RealPack(uint64_t m, int32_t e, uint64_t sign)
{
    Real r;
    if (m == 0ULL) return r;
    int32_t lz = __builtin_clzll(m);
    if (lz < 8) {
        uint32_t sh = static_cast<uint32_t>(8 - lz);
        m = RealShr(m, sh);
        e += static_cast<int32_t>(sh);
    } else if (lz > 8) {
        uint32_t sh = static_cast<uint32_t>(lz - 8);
        m <<= sh;
        e -= static_cast<int32_t>(sh);
    }
    uint64_t tail = m & 7ULL;
    m >>= 3;
    if (tail > 4ULL || (tail == 4ULL && (m & 1ULL))) ++m;
    if (m == (1ULL << 53)) { m >>= 1; ++e; }
    r.bits = sign | (static_cast<uint64_t>(e + 1023) << 52) | (m & ((1ULL << 52) - 1ULL));
    return r;
}

__aicore__ __attribute__((always_inline)) inline Real RealFromF32Bits(uint32_t bits)
{
    uint64_t sign = static_cast<uint64_t>(bits >> 31) << 63;
    uint32_t m = bits & 0x7FFFFFu;
    int32_t e = static_cast<int32_t>((bits >> 23) & 255u);
    Real r;
    if (e == 0) {
        if (m == 0u) { r.bits = sign; return r; }
        e = -126;
        while (m < 0x800000u) { m <<= 1; --e; }
    } else {
        m |= 0x800000u;
        e -= 127;
    }
    r.bits = sign | (static_cast<uint64_t>(e + 1023) << 52) |
             (static_cast<uint64_t>(m & 0x7FFFFFu) << 29);
    return r;
}

__attribute__((noinline)) __aicore__ inline Real RealFromF(float x)
{
    union { float f; uint32_t u; } a;
    a.f = x;
    return RealFromF32Bits(a.u);
}

__attribute__((noinline)) __aicore__ inline Real RealAdd(Real a, Real b)
{
    if (a.IsZero()) return b;
    if (b.IsZero()) return a;
    if ((a.bits & ~(1ULL << 63)) < (b.bits & ~(1ULL << 63))) { Real t = a; a = b; b = t; }
    uint64_t am = a.Mant() << 3;
    uint64_t bm = RealShr(b.Mant() << 3, static_cast<uint32_t>(a.Exp() - b.Exp()));
    return RealPack(((a.bits ^ b.bits) >> 63) ? (am - bm) : (am + bm), a.Exp(), a.bits & (1ULL << 63));
}

static __aicore__ __attribute__((always_inline)) inline RealU128 RealMulMant128(Real a, Real b)
{
    uint64_t a0 = static_cast<uint32_t>(a.Mant());
    uint64_t a1 = a.Mant() >> 32;
    uint64_t b0 = static_cast<uint32_t>(b.Mant());
    uint64_t b1 = b.Mant() >> 32;
    uint64_t p = a0 * b0;
    uint64_t u = a0 * b1;
    uint64_t v = a1 * b0;
    uint64_t lo = p + (u << 32);
    uint64_t hi = a1 * b1 + (u >> 32) + (v >> 32) + (lo < p ? 1ULL : 0ULL);
    uint64_t next = lo + (v << 32);
    hi += (next < lo ? 1ULL : 0ULL);
    return {hi, next};
}

__attribute__((noinline)) __aicore__ inline Real RealMul(Real a, Real b)
{
    if (a.IsZero() || b.IsZero()) return Real();
    RealU128 prod = RealMulMant128(a, b);
    uint32_t shift = (prod.hi & (1ULL << 41)) ? 50u : 49u;
    uint64_t m = (prod.hi << (64u - shift)) | (prod.lo >> shift);
    if ((prod.lo << (64u - shift)) != 0ULL) m |= 1ULL;
    return RealPack(m, a.Exp() + b.Exp() + static_cast<int32_t>(shift) - 49,
                    (a.bits ^ b.bits) & (1ULL << 63));
}

__aicore__ __attribute__((always_inline)) inline RealU128 RealShrJam128(RealU128 v, uint32_t n)
{
    if (n == 0u) return v;
    if (n < 64u) {
        return {v.hi >> n, (v.hi << (64u - n)) | (v.lo >> n) | ((v.lo << (64u - n)) != 0ULL ? 1ULL : 0ULL)};
    }
    if (n == 64u) return {0ULL, v.hi | (v.lo != 0ULL ? 1ULL : 0ULL)};
    if (n < 128u) {
        return {0ULL, (v.hi >> (n - 64u)) | (v.lo != 0ULL || (v.hi << (128u - n)) != 0ULL ? 1ULL : 0ULL)};
    }
    return {0ULL, (v.hi != 0ULL || v.lo != 0ULL) ? 1ULL : 0ULL};
}

static __aicore__ __attribute__((always_inline)) inline RealU128 RealCombineSigned128(
    RealU128 pm, RealU128 cm, uint64_t ps, uint64_t cs, uint64_t& sign)
{
    RealU128 sum;
    sign = ps;
    if (ps == cs) {
        sum.lo = pm.lo + cm.lo;
        sum.hi = pm.hi + cm.hi + (sum.lo < pm.lo ? 1ULL : 0ULL);
        return sum;
    }
    if (pm.hi < cm.hi || (pm.hi == cm.hi && pm.lo < cm.lo)) {
        RealU128 tmp = pm;
        pm = cm;
        cm = tmp;
        sign = cs;
    }
    sum.lo = pm.lo - cm.lo;
    sum.hi = pm.hi - cm.hi - (pm.lo < cm.lo ? 1ULL : 0ULL);
    return sum;
}

__attribute__((noinline)) __aicore__ inline Real RealFma(Real a, Real b, Real c)
{
    if (a.IsZero() || b.IsZero()) return c;
    if (c.IsZero()) return RealMul(a, b);
    RealU128 prod = RealMulMant128(a, b);
    bool upper = (prod.hi & (1ULL << 41)) != 0ULL;
    uint32_t sh = upper ? 21u : 22u;
    RealU128 pm = {(prod.hi << sh) | (prod.lo >> (64u - sh)), prod.lo << sh};
    RealU128 cm = {c.Mant() << 10, 0ULL};
    int32_t pe = a.Exp() + b.Exp() + (upper ? 1 : 0);
    int32_t ce = c.Exp();
    int32_t e = pe > ce ? pe : ce;
    if (pe < e) pm = RealShrJam128(pm, static_cast<uint32_t>(e - pe));
    if (ce < e) cm = RealShrJam128(cm, static_cast<uint32_t>(e - ce));
    uint64_t sign = 0ULL;
    RealU128 sum = RealCombineSigned128(pm, cm, (a.bits ^ b.bits) & (1ULL << 63), c.bits & (1ULL << 63), sign);
    if (sum.hi == 0ULL && sum.lo == 0ULL) return Real();
    int32_t lead = sum.hi != 0ULL ? (127 - __builtin_clzll(sum.hi)) : (63 - __builtin_clzll(sum.lo));
    uint64_t m = lead > 55 ? RealShrJam128(sum, static_cast<uint32_t>(lead - 55)).lo : (sum.lo << (55 - lead));
    return RealPack(m, e + lead - 126, sign);
}

__attribute__((noinline)) __aicore__ inline Real RealDiv(Real a, Real b)
{
    if (a.IsZero()) return Real();
    uint64_t n = a.Mant(), d = b.Mant();
    int32_t e = a.Exp() - b.Exp();
    if (n < d) { n <<= 1; --e; }
    uint64_t rem = n - d, m = 1ULL << 55;
    for (int32_t i = 54; i >= 0; --i) {
        rem <<= 1;
        if (rem >= d) { rem -= d; m |= (1ULL << i); }
    }
    if (rem) m |= 1ULL;
    return RealPack(m, e, (a.bits ^ b.bits) & (1ULL << 63));
}

__aicore__ __attribute__((always_inline)) inline int32_t RealToI32(Real a)
{
    if (a.IsZero() || a.Exp() < 0) return 0;
    int32_t e = a.Exp();
    uint64_t m = e >= 52 ? (a.Mant() << (e - 52)) : (a.Mant() >> (52 - e));
    return (a.bits >> 63) ? -static_cast<int32_t>(m) : static_cast<int32_t>(m);
}

__aicore__ __attribute__((always_inline)) inline int32_t RoundReal(Real x)
{
    int32_t k = RealToI32(x);
    Real f = RealAdd(x, -RealFromF(static_cast<float>(k)));
    Real half = RealFromF(0.5f);
    Real nhalf = RealFromF(-0.5f);
    if (f > half || (f == half && (k & 1))) ++k;
    if (f < nhalf || (f == nhalf && (k & 1))) --k;
    return k;
}

__attribute__((noinline)) __aicore__ inline float RootReal(Real sq, float seed)
{
    if (sq.IsZero()) return 0.0f;
    union { uint32_t u; float f; } a, b;
    a.f = seed;
    uint32_t lo = a.u > 2u ? (a.u - 2u) : 0u;
    uint32_t hi = a.u + 2u;
    a.u = lo;
    b.u = hi;
    Real fa = RealFromF(a.f), fb = RealFromF(b.f);
    if (sq < RealMul(fa, fa) || RealMul(fb, fb) < sq) {
        lo = 0u;
        hi = 0x46000000u;
    }
    while (hi - lo > 1u) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        a.u = mid;
        Real fm = RealFromF(a.f);
        Real q = RealMul(fm, fm);
        if (q < sq || q == sq) lo = mid;
        else hi = mid;
    }
    a.u = lo;
    b.u = hi;
    Real mid = RealMul(RealAdd(RealFromF(a.f), RealFromF(b.f)), RealFromF(0.5f));
    Real q = RealMul(mid, mid);
    if (q < sq || (q == sq && (lo & 1u))) return b.f;
    return a.f;
}

__attribute__((noinline)) __aicore__ inline Real TinyRootReal(Real sq)
{
    if (sq.IsZero()) return Real();
    int32_t e = sq.Exp();
    int32_t rootE = e >= 0 ? (e >> 1) : -((-e + 1) >> 1);
    uint32_t shift = static_cast<uint32_t>(52 + e - rootE * 2);
    uint64_t m = sq.Mant();
    uint64_t hi = m >> (64u - shift), lo = m << shift;
    uint64_t q = 0ULL, rem = 0ULL;
    for (int32_t i = 52; i >= 0; --i) {
        uint32_t bit = static_cast<uint32_t>(i * 2);
        uint64_t pair = bit >= 64u ? ((hi >> (bit - 64u)) & 3ULL) : ((lo >> bit) & 3ULL);
        rem = (rem << 2) | pair;
        uint64_t trial = (q << 2) | 1ULL;
        q <<= 1;
        if (rem >= trial) { rem -= trial; ++q; }
    }
    if (rem > q) ++q;
    if (q == (1ULL << 53)) { q >>= 1; ++rootE; }
    Real r;
    r.bits = (static_cast<uint64_t>(rootE + 1023) << 52) | (q & ((1ULL << 52) - 1ULL));
    return r;
}

__aicore__ __attribute__((always_inline)) inline uint32_t TinyRootToF32Bits(Real root)
{
    if (root.IsZero()) return 0u;
    int32_t e = root.Exp();
    uint32_t shift = e >= -126 ? 29u : static_cast<uint32_t>(-e - 97);
    if (shift >= 64u) return 0u;
    uint64_t m = root.Mant();
    uint64_t q = m >> shift;
    uint64_t tail = m & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1u);
    if (tail > half || (tail == half && (q & 1ULL))) ++q;
    if (e < -126) return static_cast<uint32_t>(q);
    if (q == (1ULL << 24)) { q >>= 1; ++e; }
    return (static_cast<uint32_t>(e + 127) << 23) | static_cast<uint32_t>(q & 0x7FFFFFULL);
}

}  // namespace neighbor_v5

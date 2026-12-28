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

#include "qsc_f64.h"

namespace QuantV4 {

QSC_INLINE void QscCalibAsymScalar(
    float lo, float hi, int32_t qmin, int32_t qmax, float& outScale, int32_t& outZp)
{
    F64 zero;
    F64 dlo(lo);
    F64 dhi(hi);
    F64 span = F64::FromI32(qmax - qmin);
    if (!(span > zero)) {
        outScale = 1.0f;
        outZp = qmin;
        return;
    }
    F64 s(1.0f);
    int32_t z = 0;
    if (dlo > zero) {
        s = dhi.Div(span);
        z = qmin;
    } else if (dhi < zero) {
        s = dlo.Neg().Div(span);
        z = qmax;
    } else {
        s = (dhi - dlo).Div(span);
        z = (s > zero) ? RoundEvenF64(F64::FromI32(qmin) - dlo.Div(s)) : qmin;
    }
    if (s <= zero) {
        s = F64(1.0f);
    }
    z = (z < qmin) ? qmin : ((z > qmax) ? qmax : z);
    outScale = s.ToFloat();
    outZp = z;
}

QSC_INLINE void CalibChannelScalarCold(
    bool empty, float lo, float hi, uint64_t pctRadBits,
    uint32_t mode, int32_t qmin, int32_t qmax, float& outScale, int32_t& outZp)
{
    if (empty) {
        outScale = 1.0f;
        outZp = 0;
        return;
    }
    if (mode == 1U) {
        QscCalibAsymScalar(lo, hi, qmin, qmax, outScale, outZp);
        return;
    }
    F64 zero;
    F64 r(pctRadBits, 0);
    if (mode != 2U) {
        F64 alo = F64(lo).Abs();
        F64 ahi = F64(hi).Abs();
        r = (alo > ahi) ? alo : ahi;
    }
    F64 s = (r > zero) ? (r / F64::FromI32(qmax)) : F64(1.0f);
    if (mode == 3U && r > zero) {
        int32_t exp = s.Exp();
        F64 p(static_cast<uint64_t>(exp + 1023) << 52, 0);
        if ((p * F64::FromI32(qmax)) < r) {
            p = F64(static_cast<uint64_t>(exp + 1024) << 52, 0);
        }
        s = p;
    }
    outScale = s.ToFloat();
    outZp = 0;
}

QUANT_NOINLINE float LerpPctRadiusF64Cold(
    float a0, float b0, float a1, float b1,
    uint64_t pos0Bits, uint64_t pos1Bits, uint32_t k0, uint32_t k1)
{
    F64 pos0(pos0Bits, 0);
    F64 pos1(pos1Bits, 0);
    F64 half(0.5f);
    F64 one(1.0f);
    F64 w0 = pos0 - F64::FromU32(k0);
    F64 w1 = pos1 - F64::FromU32(k1);
    F64 da0(a0);
    F64 db0(b0);
    F64 d0 = db0 - da0;
    F64 v0 = ((w0 < half) ? (da0 + d0 * w0) : (db0 - d0 * (one - w0))).Abs();
    F64 da1(a1);
    F64 db1(b1);
    F64 d1 = db1 - da1;
    F64 v1 = ((w1 < half) ? (da1 + d1 * w1) : (db1 - d1 * (one - w1))).Abs();
    F64 r = (v0 > v1) ? v0 : v1;
    return r.ToFloat();
}

QUANT_NOINLINE void ComputePctPosF64Cold(
    uint32_t cnt, uint64_t qLoBits, uint64_t qHiBits,
    uint64_t& pos0Bits, uint64_t& pos1Bits, uint32_t& k0, uint32_t& k1)
{
    F64 nm = F64::FromU32(cnt - 1U);
    F64 p0 = nm * F64(qLoBits, 0);
    F64 p1 = nm * F64(qHiBits, 0);
    pos0Bits = p0.bits;
    pos1Bits = p1.bits;
    k0 = p0.ToU32();
    k1 = p1.ToU32();
    if (k0 >= cnt - 1U) {
        k0 = cnt - 1U;
    }
    if (k1 >= cnt - 1U) {
        k1 = cnt - 1U;
    }
}

QSC_INLINE void QscUnpackF32Parts(uint32_t uAbs, uint32_t& mant, int32_t& exp)
{
    uint32_t e = uAbs >> 23;
    if (e != 0U) {
        exp = static_cast<int32_t>(e) - 150;
        mant = (uAbs & 0x7FFFFFU) | 0x800000U;
    } else {
        uint32_t sh = Clz64Fast(static_cast<uint64_t>(uAbs)) - 40U;
        mant = uAbs << sh;
        exp = -149 - static_cast<int32_t>(sh);
    }
}

QSC_INLINE uint32_t QscBinSearchQuot(uint32_t lo, uint32_t hi, uint64_t num, uint64_t ms64)
{
    while (lo + 1U < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (static_cast<uint64_t>(mid) * ms64 <= num) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

QSC_INLINE uint32_t QscFindFloorQuotient(uint64_t num, uint64_t ms64, int32_t qEstHint)
{
    uint32_t est = static_cast<uint32_t>(qEstHint < 0 ? -qEstHint : qEstHint);
    if (est > 260U) {
        est = 260U;
    }
    uint64_t p = static_cast<uint64_t>(est) * ms64;
    if (p > num) {
        if (est > 0U && (p - ms64) <= num) {
            return est - 1U;
        }
        if (est > 1U && (p - (ms64 << 1)) <= num) {
            return est - 2U;
        }
        return QscBinSearchQuot(0U, est, num, ms64);
    }
    if (p + ms64 > num) {
        return est;
    }
    if (p + (ms64 << 1) > num) {
        return est + 1U;
    }
    return QscBinSearchQuot(est, 261U, num, ms64);
}

QSC_INLINE int32_t QscRoundExactHalfway(uint32_t lower, uint32_t mx, uint32_t ms, int32_t ex, int32_t es, bool neg)
{
    uint32_t m2 = (lower << 1) | 1U;
    uint32_t topBit = 63U - Clz64Fast(static_cast<uint64_t>(m2));
    int32_t eh = static_cast<int32_t>(topBit) - 24;
    uint32_t mh = m2 << (23U - topBit);
    bool even = (lower & 1U) == 0U;
    uint64_t prod = static_cast<uint64_t>(ms) * ((static_cast<uint64_t>(mh) << 1) + (even ? 1ULL : ~0ULL));
    int32_t sh = ex - (es + eh - 1);
    bool upper = (sh > 30);
    if (sh >= 15 && sh <= 30) {
        uint64_t lhs = static_cast<uint64_t>(mx) << static_cast<uint32_t>(sh);
        upper = even ? (lhs > prod) : (lhs >= prod);
    }
    int32_t rounded = static_cast<int32_t>(lower) + (upper ? 1 : 0);
    return neg ? -rounded : rounded;
}

QSC_INLINE int32_t ExactBoundaryCodeInt(uint32_t xuRaw, uint32_t suRaw, int32_t qEstHint = 0)
{
    bool neg = (xuRaw >> 31) != 0U;
    uint32_t xu = xuRaw & 0x7FFFFFFFU;
    if (xu == 0U) {
        return 0;
    }
    if (xu >= 0x7F800000U) {
        return (xu == 0x7F800000U) ? (neg ? -260 : 260) : 0;
    }
    uint32_t su = suRaw & 0x7FFFFFFFU;
    if (su == 0U) {
        return neg ? -260 : 260;
    }
    uint32_t mx = 0U;
    uint32_t ms = 0U;
    int32_t ex = 0;
    int32_t es = 0;
    QscUnpackF32Parts(xu, mx, ex);
    QscUnpackF32Parts(su, ms, es);
    int32_t d = ex - es;
    if (d >= 10) {
        return neg ? -260 : 260;
    }
    if (d <= -26) {
        return 0;
    }
    uint32_t lower = 0U;
    if (d >= 0) {
        uint64_t num = static_cast<uint64_t>(mx) << static_cast<uint32_t>(d);
        uint64_t ms64 = static_cast<uint64_t>(ms);
        if (num > 260ULL * ms64) {
            return neg ? -260 : 260;
        }
        lower = QscFindFloorQuotient(num, ms64, qEstHint);
    }
    if (lower > 260U) {
        return neg ? -260 : 260;
    }
    return QscRoundExactHalfway(lower, mx, ms, ex, es, neg);
}

QSC_INLINE uint32_t RowAlignUnit(uint32_t c)
{
    uint32_t g = c & 7U;
    if (g == 0U) {
        return 1U;
    }
    if ((g & 3U) == 0U) {
        return 2U;
    }
    if ((g & 1U) == 0U) {
        return 4U;
    }
    return 8U;
}

}  // namespace QuantV4

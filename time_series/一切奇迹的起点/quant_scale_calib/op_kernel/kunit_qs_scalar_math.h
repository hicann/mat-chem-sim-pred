/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_SCALAR_MATH_H
#define QIJI_QS_SCALAR_MATH_H

#include <cstdint>
#include "kernel_operator.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

union QsFloatBits {
    float f;
    uint32_t u;
};

struct QsDf2 {
    float hi;
    float lo;
};

struct QsPctPos {
    int32_t lo0;
    int32_t lo1;
    int32_t hi0;
    int32_t hi1;
    float fLo;
    float omfLo;
    float fHi;
    float omfHi;
};

static __aicore__ inline float QsAbsF(float v)
{
    return (v < 0.0f) ? -v : v;
}

static __aicore__ inline int32_t QsRoundEvenF(float v)
{
    float t = static_cast<float>(static_cast<int32_t>(v));
    float d = v - t;
    int32_t qi = static_cast<int32_t>(t);
    if (d > 0.5f || (d == 0.5f && (qi & 1) != 0)) {
        ++qi;
    } else if (d < -0.5f || (d == -0.5f && (qi & 1) != 0)) {
        --qi;
    }
    return qi;
}

static __aicore__ inline QsDf2 QsSum2F(float a, float b)
{
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    QsDf2 res = {s, e};
    return res;
}

static __aicore__ inline float QsHi12F(float x)
{
    QsFloatBits uv;
    uv.f = x;
    uv.u &= 0xFFFFF000u;
    return uv.f;
}

static __aicore__ inline QsDf2 QsMul2F(float a, float b)
{
    float p = a * b;
    float aHi = QsHi12F(a);
    float aLo = a - aHi;
    float bHi = QsHi12F(b);
    float bLo = b - bHi;
    float e = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
    QsDf2 res = {p, e};
    return res;
}

static __aicore__ inline QsDf2 QsSubDf(QsDf2 a, QsDf2 b)
{
    QsDf2 s = QsSum2F(a.hi, -b.hi);
    QsDf2 t = QsSum2F(a.lo, -b.lo);
    float c = s.lo + t.hi;
    QsDf2 v = QsSum2F(s.hi, c);
    return QsSum2F(v.hi, v.lo + t.lo);
}

static __aicore__ inline float QsDivDfByF(QsDf2 num, float den)
{
    if (den == 0.0f) {
        return 0.0f;
    }
    float q1 = num.hi / den;
    QsDf2 r1 = QsSubDf(num, QsMul2F(q1, den));
    float q2 = r1.hi / den;
    QsDf2 r2 = QsSubDf(r1, QsMul2F(q2, den));
    float q3 = r2.hi / den;
    QsDf2 s1 = QsSum2F(q1, q2);
    return s1.hi + (s1.lo + q3);
}

static __aicore__ inline float QsCeilPow2F(float s)
{
    if (s <= 0.0f) {
        return 1.0f;
    }
    QsFloatBits uv;
    uv.f = s;
    uv.u = (uv.u + 0x007FFFFFu) & 0xFF800000u;
    return uv.f;
}

static __aicore__ inline uint32_t QsFloatToKey(float v)
{
    QsFloatBits uv;
    uv.f = v;
    return (uv.u & 0x80000000u) ? (~uv.u) : (uv.u | 0x80000000u);
}

static __aicore__ inline float QsKeyToFloat(uint32_t k)
{
    QsFloatBits uv;
    uv.u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : (~k);
    return uv.f;
}

static __aicore__ inline int32_t QsClampInt(int32_t val, int32_t lo, int32_t hi)
{
    if (val < lo) {
        return lo;
    }
    if (val > hi) {
        return hi;
    }
    return val;
}

static __aicore__ __attribute__((noinline)) int8_t QsExactQuantF32InvScalar(
    float x, float s, float invS, int32_t qmin, int32_t qmax)
{
    float q1 = x * invS;
    QsDf2 xDf = {x, 0.0f};
    QsDf2 r1 = QsSubDf(xDf, QsMul2F(q1, s));
    float q2 = r1.hi * invS;
    QsDf2 r2 = QsSubDf(r1, QsMul2F(q2, s));
    float q3 = r2.hi * invS;
    QsDf2 s1 = QsSum2F(q1, q2);
    float qf = s1.hi + (s1.lo + q3);
    int32_t qi = 0;
    if (qf >= static_cast<float>(qmax)) {
        qi = qmax;
    } else if (qf <= static_cast<float>(qmin)) {
        qi = qmin;
    } else {
        qi = QsClampInt(QsRoundEvenF(qf), qmin, qmax);
    }
    return static_cast<int8_t>(qi);
}

static __aicore__ inline int8_t QsQuantScalar(
    float v, float sc, int32_t zp, int32_t qmin, int32_t qmax)
{
    if (v != v) {
        return 0;
    }
    QsDf2 vDf = {v, 0.0f};
    float qf = QsDivDfByF(vDf, sc);
    int32_t qi = 0;
    if (qf >= 100000.0f) {
        qi = qmax;
    } else if (qf <= -100000.0f) {
        qi = qmin;
    } else {
        qi = QsRoundEvenF(qf) + zp;
    }
    return static_cast<int8_t>(QsClampInt(qi, qmin, qmax));
}

static __aicore__ inline void QsDeriveParamsScalar(
    float lo, float hi, int32_t mode, int32_t qmin, int32_t qmax, float& outS, int32_t& outZ)
{
    if (mode == 1) {
        float a = (hi > 0.0f) ? hi : 0.0f;
        float b = (lo < 0.0f) ? -lo : 0.0f;
        QsDf2 span = QsSum2F(a, b);
        if (span.hi > 0.0f) {
            float sc = QsDivDfByF(span, static_cast<float>(qmax - qmin));
            outS = sc;
            QsDf2 bDf = {b, 0.0f};
            float zf = static_cast<float>(qmin) + QsDivDfByF(bDf, sc);
            if (zf < static_cast<float>(qmin)) {
                zf = static_cast<float>(qmin);
            }
            if (zf > static_cast<float>(qmax)) {
                zf = static_cast<float>(qmax);
            }
            outZ = QsClampInt(QsRoundEvenF(zf), qmin, qmax);
        } else {
            outS = 1.0f;
            outZ = qmin;
        }
        return;
    }
    float a0 = QsAbsF(lo);
    float a1 = QsAbsF(hi);
    float am = (a0 > a1) ? a0 : a1;
    outZ = 0;
    if (am > 0.0f) {
        QsDf2 amDf = {am, 0.0f};
        float sc = QsDivDfByF(amDf, static_cast<float>(qmax));
        outS = (mode == 3) ? QsCeilPow2F(sc) : sc;
    } else {
        outS = 1.0f;
    }
}

static __aicore__ inline void QsComputePctRatio(
    int64_t nm1, float pct, int64_t& numHi, int64_t& numLo, int64_t& den)
{
    float p100 = static_cast<float>(static_cast<int32_t>(pct * 100.0f + ((pct >= 0.0f) ? 0.5f : -0.5f)));
    float d100 = QsAbsF(pct * 100.0f - p100);
    if (d100 < 0.05f) {
        int64_t p1e4 = static_cast<int64_t>(static_cast<int32_t>(p100));
        numHi = nm1 * p1e4;
        numLo = nm1 * (10000LL - p1e4);
        den = 10000LL;
    } else if (pct > 99.0f && pct < 100.0f) {
        float rem = 100.0f - pct;
        int64_t r1e4 = static_cast<int64_t>(static_cast<int32_t>(rem * 10000.0f + 0.5f));
        numHi = nm1 * (1000000LL - r1e4);
        numLo = nm1 * r1e4;
        den = 1000000LL;
    } else {
        int64_t p1e6 = static_cast<int64_t>(pct * 10000.0f + 0.5f);
        numHi = nm1 * p1e6;
        numLo = nm1 * (1000000LL - p1e6);
        den = 1000000LL;
    }
}

static __aicore__ inline QsPctPos QsComputePctPos(int32_t n, float pct)
{
    int64_t nm1 = static_cast<int64_t>(n - 1);
    int64_t numHi = 0;
    int64_t numLo = 0;
    int64_t den = 10000LL;
    QsComputePctRatio(nm1, pct, numHi, numLo, den);
    if (den <= 0) {
        den = 1;
    }
    int64_t qH = numHi / den;
    int64_t rH = numHi - qH * den;
    int64_t qL = numLo / den;
    int64_t rL = numLo - qL * den;
    if (qH < 0) {
        qH = 0;
        rH = 0;
    } else if (qH > nm1) {
        qH = nm1;
        rH = 0;
    }
    if (qL < 0) {
        qL = 0;
        rL = 0;
    } else if (qL > nm1) {
        qL = nm1;
        rL = 0;
    }
    float denF = static_cast<float>(den);
    QsPctPos o;
    o.hi0 = static_cast<int32_t>(qH);
    o.hi1 = (o.hi0 + 1 < n) ? (o.hi0 + 1) : (n - 1);
    o.lo0 = static_cast<int32_t>(qL);
    o.lo1 = (o.lo0 + 1 < n) ? (o.lo0 + 1) : (n - 1);
    o.fHi = static_cast<float>(rH) / denF;
    o.omfHi = static_cast<float>(den - rH) / denF;
    o.fLo = static_cast<float>(rL) / denF;
    o.omfLo = static_cast<float>(den - rL) / denF;
    return o;
}

#endif

}

#endif

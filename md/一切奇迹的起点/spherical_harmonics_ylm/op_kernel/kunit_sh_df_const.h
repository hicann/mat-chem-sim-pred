/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_DF_CONST_H
#define QIJI_SH_DF_CONST_H

#include <cstdint>
#include "kernel_operator.h"

namespace qiji_sh_ylm {

enum ShKernelPath : int32_t {
    SH_KPATH_L0_ONE = 0,
    SH_KPATH_L0_VEC = 1,
    SH_KPATH_L1_ONE = 2,
    SH_KPATH_L1_TINY21 = 3,
    SH_KPATH_L1_VG64 = 4,
    SH_KPATH_L1_MC_UB = 5,
    SH_KPATH_L2_SMALL1B = 6,
    SH_KPATH_L2_TINY21 = 7,
    SH_KPATH_L2_MC_UB = 8,
    SH_KPATH_L3_SMALL1B = 9,
    SH_KPATH_L3_TINY21 = 10,
    SH_KPATH_L3_VG64 = 11,
    SH_KPATH_L3_VN_LIN_PP = 12,
    SH_KPATH_L4_SMALL1B = 13,
    SH_KPATH_L4_VG64 = 14,
    SH_KPATH_L4_OVL768 = 15
};

struct ShDf {
    float hi;
    float lo;
};

__aicore__ constexpr ShDf DfQuickTwoSum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return {s, e};
}

__aicore__ constexpr ShDf DfTwoSum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return {s, e};
}

__aicore__ constexpr ShDf DfSplit(float a) {
    float t = 4097.0f * a;
    float hi = t - (t - a);
    float lo = a - hi;
    return {hi, lo};
}

__aicore__ constexpr ShDf DfTwoProd(float a, float b) {
    float p = a * b;
    ShDf sa = DfSplit(a);
    ShDf sb = DfSplit(b);
    float e = ((sa.hi * sb.hi - p) + sa.hi * sb.lo + sa.lo * sb.hi) + sa.lo * sb.lo;
    return {p, e};
}

__aicore__ constexpr ShDf DfAdd(ShDf a, ShDf b) {
    ShDf s = DfTwoSum(a.hi, b.hi);
    ShDf t = DfTwoSum(a.lo, b.lo);
    s.lo += t.hi;
    s = DfQuickTwoSum(s.hi, s.lo);
    s.lo += t.lo;
    return DfQuickTwoSum(s.hi, s.lo);
}

__aicore__ constexpr ShDf DfSub(ShDf a, ShDf b) {
    return DfAdd(a, {-b.hi, -b.lo});
}

__aicore__ constexpr ShDf DfMul(ShDf a, ShDf b) {
    ShDf p = DfTwoProd(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return DfQuickTwoSum(p.hi, p.lo);
}

__aicore__ constexpr ShDf DfDiv(ShDf a, ShDf b) {
    if (b.hi == 0.0f) {
        return {0.0f, 0.0f};
    }
    float q1 = a.hi / b.hi;
    ShDf r = DfSub(a, DfMul(b, {q1, 0.0f}));
    float q2 = r.hi / b.hi;
    r = DfSub(r, DfMul(b, {q2, 0.0f}));
    float q3 = r.hi / b.hi;
    ShDf s = DfQuickTwoSum(q1, q2);
    return DfAdd(s, {q3, 0.0f});
}

__aicore__ constexpr ShDf DfSqrt(ShDf a) {
    if (a.hi <= 0.0f) {
        return {0.0f, 0.0f};
    }
    float x = (a.hi > 1.0f) ? (a.hi * 0.5f) : 1.0f;
    for (int i = 0; i < 16; ++i) {
        if (x == 0.0f) {
            return {0.0f, 0.0f};
        }
        x = 0.5f * (x + a.hi / x);
    }
    ShDf r = {x, 0.0f};
    for (int i = 0; i < 4; ++i) {
        ShDf q = DfDiv(a, r);
        ShDf sum = DfAdd(r, q);
        r = {sum.hi * 0.5f, sum.lo * 0.5f};
    }
    return r;
}

__aicore__ constexpr ShDf ShNormDf(int l, int m) {
    constexpr ShDf piDf = {3.14159274101257324219f, -8.74227801261895366944e-8f};
    constexpr ShDf fourPi = {piDf.hi * 4.0f, piDf.lo * 4.0f};
    ShDf num = {static_cast<float>((m > 0 ? 2 : 1) * (2 * l + 1)), 0.0f};
    ShDf den = fourPi;
    for (int i = l - m + 1; i <= l + m; ++i) {
        den = DfMul(den, {static_cast<float>(i), 0.0f});
    }
    return DfSqrt(DfDiv(num, den));
}

__aicore__ constexpr float DfToF(ShDf a) {
    return a.hi + a.lo;
}

template <int L, int M>
struct ShNorm {
    static constexpr ShDf df = ShNormDf(L, M);
    static constexpr float f = DfToF(df);
};

struct ShScalarCoeff {
    static constexpr float k0 = ShNorm<0, 0>::f;
    static constexpr float k1 = ShNorm<1, 0>::f;
    static constexpr float k21 = DfToF(DfMul({3.0f, 0.0f}, ShNorm<2, 1>::df));
    static constexpr float k22 = DfToF(DfMul({3.0f, 0.0f}, ShNorm<2, 2>::df));
    static constexpr float k20a = DfToF(DfMul({1.5f, 0.0f}, ShNorm<2, 0>::df));
    static constexpr float k20b = DfToF(DfMul({-0.5f, 0.0f}, ShNorm<2, 0>::df));
    static constexpr float k32 = DfToF(DfMul({15.0f, 0.0f}, ShNorm<3, 2>::df));
    static constexpr float k33 = DfToF(DfMul({15.0f, 0.0f}, ShNorm<3, 3>::df));
    static constexpr float k31a = DfToF(DfMul({7.5f, 0.0f}, ShNorm<3, 1>::df));
    static constexpr float k31b = DfToF(DfMul({-1.5f, 0.0f}, ShNorm<3, 1>::df));
    static constexpr float k30a = DfToF(DfMul({2.5f, 0.0f}, ShNorm<3, 0>::df));
    static constexpr float k30b = DfToF(DfMul({-1.5f, 0.0f}, ShNorm<3, 0>::df));
    static constexpr float k43 = DfToF(DfMul({105.0f, 0.0f}, ShNorm<4, 3>::df));
    static constexpr float k44 = DfToF(DfMul({105.0f, 0.0f}, ShNorm<4, 4>::df));
    static constexpr float k44s = DfToF(DfMul({210.0f, 0.0f}, ShNorm<4, 4>::df));
    static constexpr float k42a = DfToF(DfMul({52.5f, 0.0f}, ShNorm<4, 2>::df));
    static constexpr float k42b = DfToF(DfMul({-7.5f, 0.0f}, ShNorm<4, 2>::df));
    static constexpr float k41a = DfToF(DfMul({17.5f, 0.0f}, ShNorm<4, 1>::df));
    static constexpr float k41b = DfToF(DfMul({-7.5f, 0.0f}, ShNorm<4, 1>::df));
    static constexpr float k40a = DfToF(DfMul({4.375f, 0.0f}, ShNorm<4, 0>::df));
    static constexpr float k40b = DfToF(DfMul({-3.75f, 0.0f}, ShNorm<4, 0>::df));
    static constexpr float k40c = DfToF(DfMul({0.375f, 0.0f}, ShNorm<4, 0>::df));
};

struct ShVecCoeff {
    static constexpr ShDf dK1 = ShNorm<1, 0>::df;
    static constexpr ShDf dK12 = DfMul(dK1, dK1);
    static constexpr ShDf dK13 = DfMul(dK12, dK1);
    static constexpr ShDf dK14 = DfMul(dK12, dK12);
    static constexpr ShDf dK22 = DfMul({3.0f, 0.0f}, ShNorm<2, 2>::df);
    static constexpr ShDf dK32 = DfMul({15.0f, 0.0f}, ShNorm<3, 2>::df);
    static constexpr ShDf dK33 = DfMul({15.0f, 0.0f}, ShNorm<3, 3>::df);
    static constexpr ShDf dK43 = DfMul({105.0f, 0.0f}, ShNorm<4, 3>::df);
    static constexpr ShDf dK44 = DfMul({105.0f, 0.0f}, ShNorm<4, 4>::df);

    static constexpr float ck21 = DfToF(DfDiv(DfMul({3.0f, 0.0f}, ShNorm<2, 1>::df), dK12));
    static constexpr float ck22 = DfToF(DfDiv(dK22, dK12));
    static constexpr float ck22x2 = DfToF(DfDiv(DfMul({2.0f, 0.0f}, dK22), dK12));
    static constexpr float ck20a = DfToF(DfDiv(DfMul({1.5f, 0.0f}, ShNorm<2, 0>::df), dK12));
    static constexpr float ck20b = DfToF(DfMul({-0.5f, 0.0f}, ShNorm<2, 0>::df));
    static constexpr float ck33 = DfToF(DfDiv(dK33, dK13));
    static constexpr float ck33x3 = DfToF(DfDiv(DfMul({3.0f, 0.0f}, dK33), dK13));
    static constexpr float ck33n = DfToF(DfDiv(DfMul({-1.0f, 0.0f}, dK33), dK13));
    static constexpr float ck33n3 = DfToF(DfDiv(DfMul({-3.0f, 0.0f}, dK33), dK13));
    static constexpr float ck32s = DfToF(DfDiv(DfDiv(dK32, dK22), dK1));
    static constexpr float ck31a = DfToF(DfDiv(DfMul({7.5f, 0.0f}, ShNorm<3, 1>::df), dK13));
    static constexpr float ck31b = DfToF(DfDiv(DfMul({-1.5f, 0.0f}, ShNorm<3, 1>::df), dK1));
    static constexpr float ck30a = DfToF(DfDiv(DfMul({2.5f, 0.0f}, ShNorm<3, 0>::df), dK13));
    static constexpr float ck30b = DfToF(DfDiv(DfMul({-1.5f, 0.0f}, ShNorm<3, 0>::df), dK1));
    static constexpr float ck44 = DfToF(DfDiv(dK44, dK14));
    static constexpr float ck44s = DfToF(DfDiv(DfMul({2.0f, 0.0f}, dK44), dK14));
    static constexpr float ck43s = DfToF(DfDiv(DfDiv(dK43, dK33), dK1));
    static constexpr float ck42a = DfToF(DfDiv(DfDiv(DfMul({52.5f, 0.0f}, ShNorm<4, 2>::df), dK22), dK12));
    static constexpr float ck42b = DfToF(DfDiv(DfMul({-7.5f, 0.0f}, ShNorm<4, 2>::df), dK22));
    static constexpr float ck41a = DfToF(DfDiv(DfMul({17.5f, 0.0f}, ShNorm<4, 1>::df), dK14));
    static constexpr float ck41b = DfToF(DfDiv(DfMul({-7.5f, 0.0f}, ShNorm<4, 1>::df), dK12));
    static constexpr float ck40a = DfToF(DfDiv(DfMul({4.375f, 0.0f}, ShNorm<4, 0>::df), dK14));
    static constexpr float ck40b = DfToF(DfDiv(DfMul({-3.75f, 0.0f}, ShNorm<4, 0>::df), dK12));
    static constexpr float ck40c = DfToF(DfMul({0.375f, 0.0f}, ShNorm<4, 0>::df));
};

}

#endif

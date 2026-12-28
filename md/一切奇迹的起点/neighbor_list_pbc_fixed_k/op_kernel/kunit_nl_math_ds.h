/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_MATH_DS_H
#define QIJI_NL_KUNIT_MATH_DS_H

#include "kunit_nl_types.h"

namespace qiji_nl_pbc {

class PeriodicMath {
public:
    __aicore__ __attribute__((always_inline)) static inline float rsqrt_newton(float x) {
        if (x <= 0.0f) {
            return 0.0f;
        }
        union {
            float f;
            uint32_t u;
        } bits;
        bits.f = x;
        bits.u = (0xBE6EB50Cu - bits.u) >> 1;
        float r = bits.f;
        float half_x = 0.5f * x;
        for (int iter = 0; iter < 4; ++iter) {
            r = r * (1.5f - half_x * r * r);
        }
        return r;
    }

    __aicore__ __attribute__((always_inline)) static inline void two_sum(
        float a, float b, float& sum, float& err) {
        float s = a + b;
        float v = s - a;
        sum = s;
        err = (a - (s - v)) + (b - v);
    }

    __aicore__ __attribute__((always_inline)) static inline void dekker_split(
        float x, float& hi, float& lo) {
        union {
            float f;
            uint32_t u;
        } conv;
        conv.f = x;
        conv.u &= 0xFFFFF000u;
        hi = conv.f;
        lo = x - hi;
    }

    __aicore__ __attribute__((always_inline)) static inline void two_prod(
        float a, float b, float& prod, float& err) {
        float p = a * b;
        float ah = 0.0f;
        float al = 0.0f;
        float bh = 0.0f;
        float bl = 0.0f;
        dekker_split(a, ah, al);
        dekker_split(b, bh, bl);
        prod = p;
        err = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
    }

    __aicore__ __attribute__((always_inline)) static inline void two_sqr(
        float a, float& hi, float& lo) {
        float p = a * a;
        float ah = 0.0f;
        float al = 0.0f;
        dekker_split(a, ah, al);
        hi = p;
        lo = ((ah * ah - p) + (ah * al + ah * al)) + al * al;
    }

    __aicore__ __attribute__((always_inline)) static inline void ds_add(
        float ah, float al, float bh, float bl, float& oh, float& ol) {
        float s0 = 0.0f;
        float e0 = 0.0f;
        two_sum(ah, bh, s0, e0);
        two_sum(s0, e0 + (al + bl), oh, ol);
    }

    __aicore__ __attribute__((always_inline)) static inline void ds_mul(
        float ah, float al, float bh, float bl, float& oh, float& ol) {
        float p = 0.0f;
        float e = 0.0f;
        two_prod(ah, bh, p, e);
        two_sum(p, e + (ah * bl + al * bh), oh, ol);
    }

    __aicore__ __attribute__((always_inline)) static inline void ds_div(
        float ah, float al, float bh, float bl, float& oh, float& ol) {
        if (bh == 0.0f) {
            oh = 0.0f;
            ol = 0.0f;
            return;
        }
        float q1 = ah / bh;
        float ph = 0.0f;
        float pl = 0.0f;
        float rh = 0.0f;
        float rl = 0.0f;
        ds_mul(q1, 0.0f, bh, bl, ph, pl);
        ds_add(ah, al, -ph, -pl, rh, rl);
        two_sum(q1, rh / bh, oh, ol);
    }

    template <typename PL, typename PI>
    __aicore__ __attribute__((always_inline)) static inline void cofactor_ds(
        PL L, PI inv_h, PI inv_l, int dst_idx, int a0, int a1, int b0, int b1) {
        float p1h = 0.0f;
        float p1l = 0.0f;
        float p2h = 0.0f;
        float p2l = 0.0f;
        float oh = 0.0f;
        float ol = 0.0f;
        two_prod(L[a0], L[a1], p1h, p1l);
        two_prod(L[b0], L[b1], p2h, p2l);
        ds_add(p1h, p1l, -p2h, -p2l, oh, ol);
        inv_h[dst_idx] = oh;
        inv_l[dst_idx] = ol;
    }

    template <typename PL>
    __aicore__ __attribute__((always_inline)) static inline bool is_box_ortho(PL L) {
        bool upper_zero = (L[1] == 0.0f) && (L[2] == 0.0f) && (L[5] == 0.0f);
        bool lower_zero = (L[3] == 0.0f) && (L[6] == 0.0f) && (L[7] == 0.0f);
        return upper_zero && lower_zero;
    }

    template <typename PL>
    __aicore__ __attribute__((always_inline)) static inline bool is_box_lower_tri(PL L) {
        bool upper_zero = (L[1] == 0.0f) && (L[2] == 0.0f) && (L[5] == 0.0f);
        bool diag_nz = (L[0] != 0.0f) && (L[4] != 0.0f) && (L[8] != 0.0f);
        return upper_zero && diag_nz;
    }

    template <typename PL, typename PI>
    __aicore__ static inline void invert_ortho_ds(PL L, PI inv_h, PI inv_l) {
        for (int t = 0; t < 9; ++t) {
            inv_h[t] = 0.0f;
            inv_l[t] = 0.0f;
        }
        float r0h = 0.0f;
        float r0l = 0.0f;
        float r4h = 0.0f;
        float r4l = 0.0f;
        float r8h = 0.0f;
        float r8l = 0.0f;
        ds_div(1.0f, 0.0f, L[0], 0.0f, r0h, r0l);
        ds_div(1.0f, 0.0f, L[4], 0.0f, r4h, r4l);
        ds_div(1.0f, 0.0f, L[8], 0.0f, r8h, r8l);
        inv_h[0] = r0h;
        inv_l[0] = r0l;
        inv_h[4] = r4h;
        inv_l[4] = r4l;
        inv_h[8] = r8h;
        inv_l[8] = r8l;
    }

    template <typename PL, typename PI>
    __aicore__ static inline void invert_ltri_ds(PL L, PI inv_h, PI inv_l) {
        invert_ortho_ds(L, inv_h, inv_l);
        float t3h = 0.0f;
        float t3l = 0.0f;
        float i3h = 0.0f;
        float i3l = 0.0f;
        float t7h = 0.0f;
        float t7l = 0.0f;
        float i7h = 0.0f;
        float i7l = 0.0f;
        ds_mul(-L[3], 0.0f, inv_h[0], inv_l[0], t3h, t3l);
        ds_mul(t3h, t3l, inv_h[4], inv_l[4], i3h, i3l);
        inv_h[3] = i3h;
        inv_l[3] = i3l;
        ds_mul(-L[7], 0.0f, inv_h[4], inv_l[4], t7h, t7l);
        ds_mul(t7h, t7l, inv_h[8], inv_l[8], i7h, i7l);
        inv_h[7] = i7h;
        inv_l[7] = i7l;
        float p0h = 0.0f;
        float p0l = 0.0f;
        float p1h = 0.0f;
        float p1l = 0.0f;
        float sh = 0.0f;
        float sl = 0.0f;
        float i6h = 0.0f;
        float i6l = 0.0f;
        ds_mul(L[6], 0.0f, inv_h[0], inv_l[0], p0h, p0l);
        ds_mul(L[7], 0.0f, i3h, i3l, p1h, p1l);
        ds_add(p0h, p0l, p1h, p1l, sh, sl);
        ds_mul(-sh, -sl, inv_h[8], inv_l[8], i6h, i6l);
        inv_h[6] = i6h;
        inv_l[6] = i6l;
    }

    template <typename PL, typename PI>
    __aicore__ static inline void invert_general_ds(PL L, PI inv_h, PI inv_l) {
        cofactor_ds(L, inv_h, inv_l, 0, 4, 8, 5, 7);
        cofactor_ds(L, inv_h, inv_l, 1, 2, 7, 1, 8);
        cofactor_ds(L, inv_h, inv_l, 2, 1, 5, 2, 4);
        cofactor_ds(L, inv_h, inv_l, 3, 5, 6, 3, 8);
        cofactor_ds(L, inv_h, inv_l, 4, 0, 8, 2, 6);
        cofactor_ds(L, inv_h, inv_l, 5, 2, 3, 0, 5);
        cofactor_ds(L, inv_h, inv_l, 6, 3, 7, 4, 6);
        cofactor_ds(L, inv_h, inv_l, 7, 1, 6, 0, 7);
        cofactor_ds(L, inv_h, inv_l, 8, 0, 4, 1, 3);
        float d0h = 0.0f;
        float d0l = 0.0f;
        float d1h = 0.0f;
        float d1l = 0.0f;
        float d2h = 0.0f;
        float d2l = 0.0f;
        float dh = 0.0f;
        float dl = 0.0f;
        ds_mul(L[0], 0.0f, inv_h[0], inv_l[0], d0h, d0l);
        ds_mul(L[1], 0.0f, inv_h[3], inv_l[3], d1h, d1l);
        ds_mul(L[2], 0.0f, inv_h[6], inv_l[6], d2h, d2l);
        ds_add(d0h, d0l, d1h, d1l, dh, dl);
        ds_add(dh, dl, d2h, d2l, dh, dl);
        float rh = 0.0f;
        float rl = 0.0f;
        ds_div(1.0f, 0.0f, dh, dl, rh, rl);
        for (int c = 0; c < 9; ++c) {
            float oh = 0.0f;
            float ol = 0.0f;
            ds_mul(inv_h[c], inv_l[c], rh, rl, oh, ol);
            inv_h[c] = oh;
            inv_l[c] = ol;
        }
    }

    template <typename PL, typename PI>
    __aicore__ NL_SEC_COLD static bool invert_box_ds(PL L, PI inv_h, PI inv_l) {
        if (is_box_ortho(L)) {
            invert_ortho_ds(L, inv_h, inv_l);
            return true;
        }
        if (is_box_lower_tri(L)) {
            invert_ltri_ds(L, inv_h, inv_l);
            return false;
        }
        invert_general_ds(L, inv_h, inv_l);
        return false;
    }
};

__aicore__ inline float round_nearest_f32(float x) {
    float ax = nl_abs_f32(x);
    if (ax >= 8388608.0f) {
        return x;
    }
    float magic = 8388608.0f;
    if (x >= 0.0f) {
        float t = x + magic;
        return t - magic;
    }
    float t = x - magic;
    return t + magic;
}

__aicore__ inline int collect_periodic_band(int32_t ci, int32_t n, int32_t* out) {
    int32_t a = ci - 1;
    if (a < 0) {
        a += n;
    }
    int32_t b = ci;
    int32_t c = ci + 1;
    if (c >= n) {
        c -= n;
    }
    int cnt = 0;
    out[cnt++] = a;
    if (b != a) {
        out[cnt++] = b;
    }
    if (c != a && c != b) {
        out[cnt++] = c;
    }
    return cnt;
}

__aicore__ inline bool invert_lattice_3x3(const float* L, float* inv) {
    if (PeriodicMath::is_box_ortho(L)) {
        for (int t = 0; t < 9; ++t) {
            inv[t] = 0.0f;
        }
        inv[0] = (L[0] != 0.0f) ? (1.0f / L[0]) : 0.0f;
        inv[4] = (L[4] != 0.0f) ? (1.0f / L[4]) : 0.0f;
        inv[8] = (L[8] != 0.0f) ? (1.0f / L[8]) : 0.0f;
        return true;
    }
    float c00 = L[4] * L[8] - L[5] * L[7];
    float c01 = L[2] * L[7] - L[1] * L[8];
    float c02 = L[1] * L[5] - L[2] * L[4];
    float c10 = L[5] * L[6] - L[3] * L[8];
    float c11 = L[0] * L[8] - L[2] * L[6];
    float c12 = L[2] * L[3] - L[0] * L[5];
    float c20 = L[3] * L[7] - L[4] * L[6];
    float c21 = L[1] * L[6] - L[0] * L[7];
    float c22 = L[0] * L[4] - L[1] * L[3];
    float det = L[0] * c00 + L[1] * c10 + L[2] * c20;
    float rdet = (det != 0.0f) ? (1.0f / det) : 0.0f;
    inv[0] = c00 * rdet;
    inv[1] = c01 * rdet;
    inv[2] = c02 * rdet;
    inv[3] = c10 * rdet;
    inv[4] = c11 * rdet;
    inv[5] = c12 * rdet;
    inv[6] = c20 * rdet;
    inv[7] = c21 * rdet;
    inv[8] = c22 * rdet;
    return false;
}

}

#endif

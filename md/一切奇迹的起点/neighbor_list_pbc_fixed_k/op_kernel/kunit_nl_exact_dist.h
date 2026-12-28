/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_EXACT_DIST_H
#define QIJI_NL_KUNIT_EXACT_DIST_H

#include "kunit_nl_math_ds.h"

namespace qiji_nl_pbc {

__aicore__ inline int scale_lo_term_64(
    int64_t mL, int shL, int64_t& l_int, int64_t& l_frac_sign) {
    if (mL == 0) {
        return 0;
    }
    if (shL >= 0) {
        if (shL > 38) {
            return (mL > 0) ? 1 : -1;
        }
        l_int = mL << shL;
        return 0;
    }
    int rsh = -shL;
    if (rsh >= 63) {
        l_frac_sign = (mL > 0) ? 1 : -1;
        return 0;
    }
    uint64_t amL = nl_u64((mL > 0) ? mL : (-mL));
    uint64_t q = amL >> rsh;
    uint64_t r = amL & ((1ULL << rsh) - 1ULL);
    l_int = (mL > 0) ? nl_i64(q) : (-nl_i64(q));
    if (r != 0ULL) {
        l_frac_sign = (mL > 0) ? 1 : -1;
    }
    return 0;
}

__aicore__ inline int compare_sq_exact64(
    uint64_t mH, int eH, int64_t mL, int eL, uint64_t odd_m, int eM) {
    uint64_t sq = odd_m * odd_m;
    int eSq = 2 * eM;
    int shH = eH - eSq;
    if (shH > 38) {
        return 1;
    }
    if (shH < -24) {
        return -1;
    }
    uint64_t h_scaled = (shH >= 0) ? (mH << shH) : (mH >> (-shH));
    uint64_t h_rem = (shH >= 0) ? 0ULL : (mH & ((1ULL << (-shH)) - 1ULL));
    int64_t l_int = 0;
    int64_t l_frac_sign = 0;
    int early = scale_lo_term_64(mL, eL - eSq, l_int, l_frac_sign);
    if (early != 0) {
        return early;
    }
    int64_t diff = nl_i64(h_scaled) + l_int - nl_i64(sq);
    if (diff > 0) {
        return 1;
    }
    if (diff < 0) {
        return -1;
    }
    if (h_rem != 0ULL) {
        return 1;
    }
    return static_cast<int>(l_frac_sign);
}

__aicore__ inline float refine_sqrt_half(float H, float Lo, float y) {
    if (H <= 0.0f) {
        return 0.0f;
    }
    union {
        float f;
        uint32_t u;
    } hu, lu, yu;
    hu.f = H;
    lu.f = Lo;
    yu.f = y;
    if (hu.u < 0x08000000u || yu.u < 0x04000000u) {
        return y;
    }
    int eH = static_cast<int>((hu.u >> 23) & 0xFFu) - 150;
    uint64_t mH = nl_u64(hu.u & 0x007FFFFFu) | 0x00800000ULL;
    bool lo_nz = ((lu.u & 0x7FFFFFFFu) != 0u);
    int eL = lo_nz ? (static_cast<int>((lu.u >> 23) & 0xFFu) - 150) : -1000;
    int64_t mL = lo_nz ? nl_i64((lu.u & 0x007FFFFFu) | 0x00800000u) : 0LL;
    if ((lu.u & 0x80000000u) != 0u) {
        mL = -mL;
    }
    for (int it = 0; it < 4; ++it) {
        if (yu.u <= 0x0C800000u) {
            break;
        }
        int eY = static_cast<int>((yu.u >> 23) & 0xFFu) - 150;
        uint64_t mY = nl_u64(yu.u & 0x007FFFFFu) | 0x00800000ULL;
        int c_hi = compare_sq_exact64(mH, eH, mL, eL, 2ULL * mY + 1ULL, eY - 1);
        if (c_hi > 0 || (c_hi == 0 && (yu.u & 1u) != 0u)) {
            yu.u += 1u;
            continue;
        }
        bool pow2 = ((yu.u & 0x007FFFFFu) == 0u);
        uint64_t lo_m = pow2 ? (4ULL * mY - 1ULL) : (2ULL * mY - 1ULL);
        int lo_e = pow2 ? (eY - 2) : (eY - 1);
        int c_lo = compare_sq_exact64(mH, eH, mL, eL, lo_m, lo_e);
        if (c_lo < 0 || (c_lo == 0 && (yu.u & 1u) != 0u)) {
            yu.u -= 1u;
            continue;
        }
        break;
    }
    return yu.f;
}

template <typename PL>
__aicore__ inline void accum_axis_ds_shift(
    int ax, const float* s, PL L, bool is_diag, float& shh, float& shl) {
    shh = 0.0f;
    shl = 0.0f;
    if (is_diag) {
        if (s[ax] != 0.0f) {
            PeriodicMath::two_prod(s[ax], -L[ax * 3 + ax], shh, shl);
        }
        return;
    }
    for (int r = 0; r < 3; ++r) {
        float lv = L[r * 3 + ax];
        if (s[r] != 0.0f && lv != 0.0f) {
            float ph = 0.0f;
            float pl = 0.0f;
            PeriodicMath::two_prod(s[r], -lv, ph, pl);
            PeriodicMath::ds_add(shh, shl, ph, pl, shh, shl);
        }
    }
}

__aicore__ inline float finalize_ds_sqrt(float H, float Lo) {
    if (H <= 0.0f) {
        return 0.0f;
    }
    float y = H * PeriodicMath::rsqrt_newton(H);
    for (int it = 0; it < 2; ++it) {
        float y2h = 0.0f;
        float y2l = 0.0f;
        PeriodicMath::two_sqr(y, y2h, y2l);
        float rem = (H - y2h) - y2l + Lo;
        float den = 2.0f * y + 1e-30f;
        if (den != 0.0f) {
            y = y + rem / den;
        }
    }
    return refine_sqrt_half(H, Lo, y);
}

template <typename PL, typename PI>
__aicore__ NL_SEC_COLD bool eval_exact_pair_dist(
    float pix, float piy, float piz, float pjx, float pjy, float pjz,
    PL L, PI inv, bool is_diag, float rc2_h, float rc2_l, float& out_d) {
    float dph[3];
    float dpl[3];
    PeriodicMath::two_sum(pix, -pjx, dph[0], dpl[0]);
    PeriodicMath::two_sum(piy, -pjy, dph[1], dpl[1]);
    PeriodicMath::two_sum(piz, -pjz, dph[2], dpl[2]);
    float s[3];
    if (is_diag) {
        s[0] = round_nearest_f32(dph[0] * inv[0]);
        s[1] = round_nearest_f32(dph[1] * inv[4]);
        s[2] = round_nearest_f32(dph[2] * inv[8]);
    } else {
        s[0] = round_nearest_f32(dph[0] * inv[0] + dph[1] * inv[3] + dph[2] * inv[6]);
        s[1] = round_nearest_f32(dph[0] * inv[1] + dph[1] * inv[4] + dph[2] * inv[7]);
        s[2] = round_nearest_f32(dph[0] * inv[2] + dph[1] * inv[5] + dph[2] * inv[8]);
    }
    float H = 0.0f;
    float Lo = 0.0f;
    for (int ax = 0; ax < 3; ++ax) {
        float shh = 0.0f;
        float shl = 0.0f;
        accum_axis_ds_shift(ax, s, L, is_diag, shh, shl);
        float dvh = 0.0f;
        float dvl = 0.0f;
        PeriodicMath::ds_add(dph[ax], dpl[ax], shh, shl, dvh, dvl);
        float qh = 0.0f;
        float ql = 0.0f;
        PeriodicMath::two_sqr(dvh, qh, ql);
        ql += 2.0f * dvh * dvl + dvl * dvl;
        if (ax == 0) {
            PeriodicMath::two_sum(qh, ql, H, Lo);
        } else {
            PeriodicMath::ds_add(H, Lo, qh, ql, H, Lo);
        }
    }
    float dh = 0.0f;
    float dl = 0.0f;
    PeriodicMath::ds_add(H, Lo, -rc2_h, -rc2_l, dh, dl);
    if ((dh + dl) >= 0.0f) {
        return false;
    }
    out_d = finalize_ds_sqrt(H, Lo);
    return true;
}

__aicore__ inline bool check_orth_ds_box(
    float pix, float piy, float piz, float pjx, float pjy, float pjz,
    const float* L, const float* inv, float rc2_h, float rc2_l, float& out_d) {
    return eval_exact_pair_dist(pix, piy, piz, pjx, pjy, pjz, L, inv, true, rc2_h, rc2_l, out_d);
}

__aicore__ inline void insert_candidate_topk(
    float d, int32_t j, int32_t K, float* bestD, int32_t* bestJ, int32_t& cnt) {
    if (cnt < K) {
        int32_t s = cnt;
        while (s > 0 && (bestD[s - 1] > d || (bestD[s - 1] == d && bestJ[s - 1] > j))) {
            bestD[s] = bestD[s - 1];
            bestJ[s] = bestJ[s - 1];
            --s;
        }
        bestD[s] = d;
        bestJ[s] = j;
        ++cnt;
        return;
    }
    if (d < bestD[K - 1] || (d == bestD[K - 1] && j < bestJ[K - 1])) {
        int32_t s = K - 1;
        while (s > 0 && (bestD[s - 1] > d || (bestD[s - 1] == d && bestJ[s - 1] > j))) {
            bestD[s] = bestD[s - 1];
            bestJ[s] = bestJ[s - 1];
            --s;
        }
        bestD[s] = d;
        bestJ[s] = j;
    }
}

template <typename PD>
__aicore__ inline bool detect_near_tie(PD bestD, int32_t n, float tie_tol) {
    for (int32_t t = 1; t < n; ++t) {
        if ((bestD[t] - bestD[t - 1]) <= tie_tol) {
            return true;
        }
    }
    return false;
}

}

#endif

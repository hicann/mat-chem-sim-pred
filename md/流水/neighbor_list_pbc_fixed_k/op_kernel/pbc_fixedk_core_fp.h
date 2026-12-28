/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_FP_H_
#define PBC_FIXEDK_CORE_FP_H_

#include "pbc_fixedk_core_v3.h"

namespace pbc_fusion_v62 {

struct F64Pair {
  float h;
  float l;
};

__aicore__ __attribute__((always_inline)) inline float fp_rsqrt(float val) {
  union {
    float f;
    uint32_t u;
  } cv;
  cv.f = val;
  cv.u = (0xBE6EB50Cu - cv.u) >> 1;
  float y = cv.f;
  float hx = 0.5f * val;
  for (int step = 0; step < 4; ++step) {
    y = y * (1.5f - hx * y * y);
  }
  return y;
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_two_sum(float a, float b) {
  float s = a + b;
  float bv = s - a;
  float av = s - bv;
  return {s, (a - av) + (b - bv)};
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_split(float x) {
  union {
    float f;
    uint32_t u;
  } u;
  u.f = x;
  u.u &= 0xFFFFF000u;
  return {u.f, x - u.f};
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_two_prod(float a, float b) {
  float p = a * b;
  F64Pair sa = fp_split(a);
  F64Pair sb = fp_split(b);
  float err = (((sa.h * sb.h - p) + sa.h * sb.l) + sa.l * sb.h) + sa.l * sb.l;
  return {p, err};
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_two_sqr(float a) {
  float p = a * a;
  F64Pair sa = fp_split(a);
  float err = ((sa.h * sa.h - p) + (sa.h * sa.l + sa.h * sa.l)) + sa.l * sa.l;
  return {p, err};
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_add(F64Pair a, F64Pair b) {
  F64Pair s = fp_two_sum(a.h, b.h);
  return fp_two_sum(s.h, s.l + (a.l + b.l));
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_mul(F64Pair a, F64Pair b) {
  F64Pair p = fp_two_prod(a.h, b.h);
  return fp_two_sum(p.h, p.l + (a.h * b.l + a.l * b.h));
}

__aicore__ __attribute__((always_inline)) inline F64Pair fp_div(F64Pair a, F64Pair b) {
  float q0 = safe_div_f32(a.h, b.h);
  F64Pair qb = fp_mul({q0, 0.0f}, b);
  F64Pair rem = fp_add(a, {-qb.h, -qb.l});
  return fp_two_sum(q0, safe_div_f32(rem.h, b.h));
}

__aicore__ __attribute__((always_inline)) inline float fp_rint(float x) {
  float mag = (0.0f > x) ? -x : x;
  if (8388608.0f <= mag) { return x; }
  float k = 8388608.0f;
  float shifted = (0.0f > x) ? (x - k) : (x + k);
  return (0.0f > x) ? (shifted + k) : (shifted - k);
}

__aicore__ __attribute__((always_inline)) inline int fp_cmp_low_term(int64_t ml, int dsl, int64_t& l_int, int& l_sgn) {
  if (dsl >= 0) {
    if (38 < dsl) { return (ml < 0) ? -1 : 1; }
    l_int = ml << dsl;
    return 0;
  }
  int rs = -dsl;
  if (63 <= rs) {
    l_sgn = (ml > 0) ? 1 : -1;
    return 0;
  }
  uint64_t mag = uint64_t((ml < 0) ? -ml : ml);
  uint64_t q = mag >> rs;
  uint64_t r = mag & ((1ULL << rs) - 1ULL);
  l_int = (ml < 0) ? -int64_t(q) : int64_t(q);
  if (r != 0ULL) { l_sgn = (ml < 0) ? -1 : 1; }
  return 0;
}

__aicore__ inline int fp_cmp_sq64(uint64_t mh, int eh, int64_t ml, int el, uint64_t odd_m, int em) {
  uint64_t sq = odd_m * odd_m;
  int esq = em + em;
  int dsh = eh - esq;
  if (38 < dsh) { return 1; }
  if (-24 > dsh) { return -1; }
  uint64_t h_int = (dsh < 0) ? (mh >> (-dsh)) : (mh << dsh);
  uint64_t h_rem = (dsh < 0) ? (mh & ((1ULL << (-dsh)) - 1ULL)) : 0ULL;
  int64_t l_int = 0;
  int l_sgn = 0;
  if (ml != 0) {
    int ov = fp_cmp_low_term(ml, el - esq, l_int, l_sgn);
    if (ov != 0) { return ov; }
  }
  int64_t delta = int64_t(h_int) + l_int - int64_t(sq);
  if (delta != 0) { return (delta > 0) ? 1 : -1; }
  return (h_rem != 0ULL) ? 1 : l_sgn;
}

__aicore__ __attribute__((always_inline)) inline bool fp_refine_sqrt_step(uint64_t mh, int eh, int64_t ml, int el,
                                                                          uint32_t& yu_bits) {
  if (0x0C800000u >= yu_bits) { return false; }
  int ey = int((yu_bits >> 23) & 0xFFu) - 150;
  uint64_t my = uint64_t(yu_bits & 0x007FFFFFu) | 0x00800000ULL;
  uint32_t odd_bit = yu_bits & 1u;
  int up = fp_cmp_sq64(mh, eh, ml, el, my + my + 1ULL, ey - 1);
  if (up > 0 || (up == 0 && odd_bit != 0u)) {
    yu_bits += 1u;
    return true;
  }
  bool pow2 = ((yu_bits & 0x007FFFFFu) == 0u);
  int dn = pow2 ? fp_cmp_sq64(mh, eh, ml, el, (my << 2) - 1ULL, ey - 2)
                : fp_cmp_sq64(mh, eh, ml, el, my + my - 1ULL, ey - 1);
  if (dn < 0 || (dn == 0 && odd_bit != 0u)) {
    yu_bits -= 1u;
    return true;
  }
  return false;
}

__aicore__ inline float fp_refine_sqrt(float h_val, float l_val, float y_est) {
  if (0.0f >= h_val) { return 0.0f; }
  union {
    float f;
    uint32_t u;
  } hu, lu, yu;
  hu.f = h_val;
  lu.f = l_val;
  yu.f = y_est;
  if (0x08000000u > hu.u || 0x04000000u > yu.u) { return y_est; }
  int eh = int((hu.u >> 23) & 0xFFu) - 150;
  uint64_t mh = uint64_t(hu.u & 0x007FFFFFu) | 0x00800000ULL;
  uint32_t l_abs = lu.u & 0x7FFFFFFFu;
  int el = l_abs ? (int((lu.u >> 23) & 0xFFu) - 150) : -1000;
  int64_t ml = l_abs ? int64_t((lu.u & 0x007FFFFFu) | 0x00800000u) : 0LL;
  if (lu.u & 0x80000000u) { ml = -ml; }
  for (int it = 0; it < 4; ++it) {
    if (!fp_refine_sqrt_step(mh, eh, ml, el, yu.u)) { break; }
  }
  return yu.f;
}

struct LatticeOps {
  template <typename PL, typename PI>
  __aicore__ __attribute__((always_inline)) static inline void store_cof_ds(PL mat, PI ih, PI il, int dst, int a0,
                                                                            int a1, int b0, int b1) {
    F64Pair p0 = fp_two_prod(mat[a0], mat[a1]);
    F64Pair p1 = fp_two_prod(mat[b0], mat[b1]);
    F64Pair diff = fp_add(p0, {-p1.h, -p1.l});
    ih[dst] = diff.h;
    il[dst] = diff.l;
  }

  template <typename PL, typename PI>
  __aicore__ __attribute__((always_inline)) static inline void init_diag_ds(PL mat, PI ih, PI il, F64Pair& r0,
                                                                            F64Pair& r4, F64Pair& r8) {
    for (int k = 0; k < 9; ++k) {
      ih[k] = 0.0f;
      il[k] = 0.0f;
    }
    r0 = fp_div({1.0f, 0.0f}, {mat[0], 0.0f});
    r4 = fp_div({1.0f, 0.0f}, {mat[4], 0.0f});
    r8 = fp_div({1.0f, 0.0f}, {mat[8], 0.0f});
    ih[0] = r0.h;
    il[0] = r0.l;
    ih[4] = r4.h;
    il[4] = r4.l;
    ih[8] = r8.h;
    il[8] = r8.l;
  }

  template <typename PL, typename PI>
  __aicore__ __attribute__((always_inline)) static inline void fill_ltri_ds(PL mat, PI ih, PI il, F64Pair r0,
                                                                            F64Pair r4, F64Pair r8) {
    F64Pair v3 = fp_mul(fp_mul({-mat[3], 0.0f}, r0), r4);
    F64Pair v7 = fp_mul(fp_mul({-mat[7], 0.0f}, r4), r8);
    ih[3] = v3.h;
    il[3] = v3.l;
    ih[7] = v7.h;
    il[7] = v7.l;
    F64Pair sum6 = fp_add(fp_mul({mat[6], 0.0f}, r0), fp_mul({mat[7], 0.0f}, v3));
    F64Pair v6 = fp_mul({-sum6.h, -sum6.l}, r8);
    ih[6] = v6.h;
    il[6] = v6.l;
  }

  template <typename PL, typename PI> __aicore__ static bool invert_ds(PL mat, PI ih, PI il) {
    bool upper_z = (mat[1] == 0.0f && mat[2] == 0.0f && mat[5] == 0.0f);
    if (upper_z && mat[3] == 0.0f && mat[6] == 0.0f && mat[7] == 0.0f) {
      F64Pair r0, r4, r8;
      init_diag_ds(mat, ih, il, r0, r4, r8);
      return true;
    }
    if (upper_z && mat[0] != 0.0f && mat[4] != 0.0f && mat[8] != 0.0f) {
      F64Pair r0, r4, r8;
      init_diag_ds(mat, ih, il, r0, r4, r8);
      fill_ltri_ds(mat, ih, il, r0, r4, r8);
      return false;
    }
    store_cof_ds(mat, ih, il, 0, 4, 8, 5, 7);
    store_cof_ds(mat, ih, il, 1, 2, 7, 1, 8);
    store_cof_ds(mat, ih, il, 2, 1, 5, 2, 4);
    store_cof_ds(mat, ih, il, 3, 5, 6, 3, 8);
    store_cof_ds(mat, ih, il, 4, 0, 8, 2, 6);
    store_cof_ds(mat, ih, il, 5, 2, 3, 0, 5);
    store_cof_ds(mat, ih, il, 6, 3, 7, 4, 6);
    store_cof_ds(mat, ih, il, 7, 1, 6, 0, 7);
    store_cof_ds(mat, ih, il, 8, 0, 4, 1, 3);
    F64Pair det = fp_add(fp_add(fp_mul({mat[0], 0.0f}, {ih[0], il[0]}), fp_mul({mat[1], 0.0f}, {ih[3], il[3]})),
                         fp_mul({mat[2], 0.0f}, {ih[6], il[6]}));
    F64Pair invd = fp_div({1.0f, 0.0f}, det);
    for (int idx = 0; idx < 9; ++idx) {
      F64Pair q = fp_mul({ih[idx], il[idx]}, invd);
      ih[idx] = q.h;
      il[idx] = q.l;
    }
    return false;
  }

  __aicore__ inline static bool invert_f32(const float* mat, float* inv) {
    bool diag =
        (mat[1] == 0.0f && mat[2] == 0.0f && mat[3] == 0.0f && mat[5] == 0.0f && mat[6] == 0.0f && mat[7] == 0.0f);
    if (!diag) {
      float adj00 = mat[4] * mat[8] - mat[5] * mat[7];
      float adj01 = mat[2] * mat[7] - mat[1] * mat[8];
      float adj02 = mat[1] * mat[5] - mat[2] * mat[4];
      float adj10 = mat[5] * mat[6] - mat[3] * mat[8];
      float adj11 = mat[0] * mat[8] - mat[2] * mat[6];
      float adj12 = mat[2] * mat[3] - mat[0] * mat[5];
      float adj20 = mat[3] * mat[7] - mat[4] * mat[6];
      float adj21 = mat[1] * mat[6] - mat[0] * mat[7];
      float adj22 = mat[0] * mat[4] - mat[1] * mat[3];
      float rd = safe_rcp_f32(mat[0] * adj00 + mat[1] * adj10 + mat[2] * adj20);
      inv[0] = adj00 * rd;
      inv[1] = adj01 * rd;
      inv[2] = adj02 * rd;
      inv[3] = adj10 * rd;
      inv[4] = adj11 * rd;
      inv[5] = adj12 * rd;
      inv[6] = adj20 * rd;
      inv[7] = adj21 * rd;
      inv[8] = adj22 * rd;
      return false;
    }
    for (int z = 0; z < 9; ++z) { inv[z] = 0.0f; }
    inv[0] = safe_rcp_f32(mat[0]);
    inv[4] = safe_rcp_f32(mat[4]);
    inv[8] = safe_rcp_f32(mat[8]);
    return true;
  }

  __aicore__ inline static int periodic_band(int32_t cell, int32_t ncells, int32_t* dst) {
    int32_t prev = (cell == 0) ? (ncells - 1) : (cell - 1);
    int32_t next = (cell + 1 == ncells) ? 0 : (cell + 1);
    dst[0] = prev;
    if (ncells <= 1) { return 1; }
    dst[1] = cell;
    if (ncells == 2) { return 2; }
    dst[2] = next;
    return 3;
  }

  template <typename PL>
  __aicore__ __attribute__((always_inline)) static inline F64Pair axis_shift_corr(PL mat, const float* sh, int ax,
                                                                                  bool is_diag) {
    F64Pair corr = {0.0f, 0.0f};
    if (is_diag) {
      if (sh[ax] != 0.0f) { corr = fp_two_prod(sh[ax], -mat[ax * 3 + ax]); }
      return corr;
    }
    for (int r = 0; r < 3; ++r) {
      float lv = mat[r * 3 + ax];
      if (sh[r] != 0.0f && lv != 0.0f) {
        F64Pair pr = fp_two_prod(sh[r], -lv);
        corr = (r == 0) ? pr : fp_add(corr, pr);
      }
    }
    return corr;
  }

  __aicore__ __attribute__((always_inline)) static inline float finalize_ds_sqrt(F64Pair acc, int iters) {
    if (acc.h <= 0.0f) { return 0.0f; }
    float y = acc.h * fp_rsqrt(acc.h);
    for (int k = 0; k < iters; ++k) {
      F64Pair y2 = fp_two_sqr(y);
      y += safe_div_f32(((acc.h - y2.h) - y2.l) + acc.l, 2.0f * y + 1e-30f);
    }
    return fp_refine_sqrt(acc.h, acc.l, y);
  }

  template <typename PL, typename PI>
  __aicore__ static bool exact_general_dist(float pix, float piy, float piz, float pjx, float pjy, float pjz, PL mat,
                                            PI inv, bool is_diag, float rc2_h, float rc2_l, float& out_d) {
    F64Pair dp[3] = {fp_two_sum(pix, -pjx), fp_two_sum(piy, -pjy), fp_two_sum(piz, -pjz)};
    float sh[3];
    if (is_diag) {
      sh[0] = fp_rint(dp[0].h * inv[0]);
      sh[1] = fp_rint(dp[1].h * inv[4]);
      sh[2] = fp_rint(dp[2].h * inv[8]);
    } else {
      sh[0] = fp_rint(dp[0].h * inv[0] + dp[1].h * inv[3] + dp[2].h * inv[6]);
      sh[1] = fp_rint(dp[0].h * inv[1] + dp[1].h * inv[4] + dp[2].h * inv[7]);
      sh[2] = fp_rint(dp[0].h * inv[2] + dp[1].h * inv[5] + dp[2].h * inv[8]);
    }
    F64Pair acc = {0.0f, 0.0f};
    for (int ax = 0; ax < 3; ++ax) {
      F64Pair corr = axis_shift_corr(mat, sh, ax, is_diag);
      F64Pair dv = fp_add(dp[ax], corr);
      F64Pair sq = fp_two_sqr(dv.h);
      sq.l += 2.0f * dv.h * dv.l + dv.l * dv.l;
      acc = (ax == 0) ? fp_two_sum(sq.h, sq.l) : fp_add(acc, sq);
    }
    F64Pair margin = fp_add(acc, {-rc2_h, -rc2_l});
    if ((margin.h + margin.l) >= 0.0f) { return false; }
    out_d = finalize_ds_sqrt(acc, 2);
    return true;
  }

  __aicore__ inline static bool exact_orth_dist(float pix, float piy, float piz, float pjx, float pjy, float pjz,
                                                float l0, float l4, float l8, float i0, float i4, float i8,
                                                float rc2_h, float rc2_l, float& out_d) {
    float p_i[3] = {pix, piy, piz};
    float p_j[3] = {pjx, pjy, pjz};
    float lv[3] = {l0, l4, l8};
    float iv[3] = {i0, i4, i8};
    F64Pair acc = {0.0f, 0.0f};
    for (int ax = 0; ax < 3; ++ax) {
      F64Pair d = fp_two_sum(p_i[ax], -p_j[ax]);
      float sv = fp_rint(d.h * iv[ax]);
      if (sv != 0.0f) { d = fp_add(d, fp_two_prod(-sv, lv[ax])); }
      F64Pair sq = fp_two_sqr(d.h);
      sq.l += 2.0f * d.h * d.l + d.l * d.l;
      acc = (ax == 0) ? sq : fp_add(acc, sq);
    }
    if ((acc.h - rc2_h) + (acc.l - rc2_l) >= 0.0f) { return false; }
    out_d = finalize_ds_sqrt(acc, 1);
    return true;
  }

  template <typename PI>
  __aicore__ inline static void exact_shift3(float pix, float piy, float piz, float pjx, float pjy, float pjz, PI ih,
                                             PI il, float& sx, float& sy, float& sz) {
    F64Pair d0 = fp_two_sum(pix, -pjx);
    F64Pair d1 = fp_two_sum(piy, -pjy);
    F64Pair d2 = fp_two_sum(piz, -pjz);
    float res[3];
    for (int col = 0; col < 3; ++col) {
      F64Pair t0 = fp_mul(d0, {ih[col], il[col]});
      F64Pair t1 = fp_mul(d1, {ih[3 + col], il[3 + col]});
      F64Pair t2 = fp_mul(d2, {ih[6 + col], il[6 + col]});
      F64Pair sum = fp_add(fp_add(t0, t1), t2);
      res[col] = fp_rint(sum.h + sum.l);
    }
    sx = res[0];
    sy = res[1];
    sz = res[2];
  }
};

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_FP_H_

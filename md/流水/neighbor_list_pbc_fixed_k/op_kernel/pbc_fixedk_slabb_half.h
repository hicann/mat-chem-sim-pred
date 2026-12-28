/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_HALF_H_
#define PBC_FIXEDK_SLABB_HALF_H_

#include "pbc_fixedk_grid_decls.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slabb_ds_frac_shift(float fxh_i, float fyh_i, float fzh_i,
                                                                          float fxl_i, float fyl_i, float fzl_i,
                                                                          int32_t j, float& sxv, float& syv,
                                                                          float& szv) {
  F64Pair p0 = fp_two_sum(fxh_i, -UBF(5248)[j]);
  sxv = fp_rint(p0.h + (p0.l + (fxl_i - UBF(193728)[j])));
  F64Pair p1 = fp_two_sum(fyh_i, -UBF(5824)[j]);
  syv = fp_rint(p1.h + (p1.l + (fyl_i - UBF(194240)[j])));
  F64Pair p2 = fp_two_sum(fzh_i, -UBF(6400)[j]);
  szv = fp_rint(p2.h + (p2.l + (fzl_i - UBF(194752)[j])));
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_update_pair(int32_t t, int32_t j, float pix_i,
                                                                             float piy_i, float piz_i, float sxv,
                                                                             float syv, float szv, const float* L,
                                                                             float rc_hi_f32, uint64_t& m0,
                                                                             uint64_t& m1) {
  UBF(9280)[t * 128 + j] = sxv;
  UBF(21632)[t * 128 + j] = syv;
  UBF(33984)[t * 128 + j] = szv;
  float dxv = (pix_i - UBF(1792)[j]) - (sxv * L[0] + syv * L[3] + szv * L[6]);
  float dyv = (piy_i - UBF(2368)[j]) - (sxv * L[1] + syv * L[4] + szv * L[7]);
  float dzv = (piz_i - UBF(2944)[j]) - (sxv * L[2] + syv * L[5] + szv * L[8]);
  float d2v = dxv * dxv + dyv * dyv + dzv * dzv;
  UBF(46336)[t * 128 + j] = d2v;
  if (!(d2v < rc_hi_f32)) {
    if (j < 64) { m0 &= ~(1ULL << j); } else { m1 &= ~(1ULL << (j - 64)); }
  } else {
    if (j < 64) { m0 |= (1ULL << j); } else { m1 |= (1ULL << (j - 64)); }
  }
}

__aicore__ __attribute__((always_inline)) inline bool slabb_half_submask_keep(int32_t m_fl, float dx0, float dy0,
                                                                              float dz0, float ds0, float ds1,
                                                                              float ds2, const float* L,
                                                                              float rc_guard2) {
  for (int32_t sub = m_fl; sub > 0; sub = (sub - 1) & m_fl) {
    float ddx = dx0;
    float ddy = dy0;
    float ddz = dz0;
    if (sub & 1) {
      ddx -= ds0 * L[0];
      ddy -= ds0 * L[1];
      ddz -= ds0 * L[2];
    }
    if (sub & 2) {
      ddx -= ds1 * L[3];
      ddy -= ds1 * L[4];
      ddz -= ds1 * L[5];
    }
    if (sub & 4) {
      ddx -= ds2 * L[6];
      ddy -= ds2 * L[7];
      ddz -= ds2 * L[8];
    }
    if (ddx * ddx + ddy * ddy + ddz * ddz < rc_guard2) { return true; }
  }
  return false;
}

__aicore__ __attribute__((always_inline)) inline bool slabb_half_nondiag_pair(int32_t t, int32_t ii, int32_t j,
                                                                              uint32_t need_hmask, float hg_thresh,
                                                                              const float* L, float rc_guard2) {
  float s0 = UBF(9280)[t * 128 + j];
  float s1 = UBF(21632)[t * 128 + j];
  float s2 = UBF(33984)[t * 128 + j];
  float r0 = (UBF(5248)[ii] - UBF(5248)[j]) - s0;
  float r1 = (UBF(5824)[ii] - UBF(5824)[j]) - s1;
  float r2 = (UBF(6400)[ii] - UBF(6400)[j]) - s2;
  float a0 = (r0 < 0.0f) ? -r0 : r0;
  float a1 = (r1 < 0.0f) ? -r1 : r1;
  float a2 = (r2 < 0.0f) ? -r2 : r2;
  int32_t f0 = ((need_hmask & 1u) != 0u && a0 > hg_thresh) ? 1 : 0;
  int32_t f1 = ((need_hmask & 2u) != 0u && a1 > hg_thresh) ? 2 : 0;
  int32_t f2 = ((need_hmask & 4u) != 0u && a2 > hg_thresh) ? 4 : 0;
  int32_t m_fl = f0 | f1 | f2;
  if (m_fl == 0) { return true; }
  float ds0 = (r0 >= 0.0f) ? 1.0f : -1.0f;
  float ds1 = (r1 >= 0.0f) ? 1.0f : -1.0f;
  float ds2 = (r2 >= 0.0f) ? 1.0f : -1.0f;
  float dx0 = (UBF(1792)[ii] - UBF(1792)[j]) - (s0 * L[0] + s1 * L[3] + s2 * L[6]);
  float dy0 = (UBF(2368)[ii] - UBF(2368)[j]) - (s0 * L[1] + s1 * L[4] + s2 * L[7]);
  float dz0 = (UBF(2944)[ii] - UBF(2944)[j]) - (s0 * L[2] + s1 * L[5] + s2 * L[8]);
  return slabb_half_submask_keep(m_fl, dx0, dy0, dz0, ds0, ds1, ds2, L, rc_guard2);
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_filter_nondiag(int32_t t, int32_t ii, uint64_t m0,
                                                                                uint64_t m1, uint32_t need_hmask,
                                                                                float hg_thresh, const float* L,
                                                                                float rc_guard2, uint64_t& hm0,
                                                                                uint64_t& hm1) {
  uint64_t nhm[2] = {hm0 & ~m0, hm1 & ~m1};
  if ((nhm[0] | nhm[1]) == 0ULL) { return; }
  for (int32_t hw = 0; hw < 2; ++hw) {
    uint64_t cm = nhm[hw];
    int32_t jb = hw * 64;
    while (cm != 0ULL) {
      int32_t bit = ctz64(cm);
      cm &= (cm - 1ULL);
      if (!slabb_half_nondiag_pair(t, ii, jb + bit, need_hmask, hg_thresh, L, rc_guard2)) {
        if (hw == 0) { hm0 &= ~(1ULL << bit); } else { hm1 &= ~(1ULL << bit); }
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_compute_shift(int32_t ii, int32_t j, float pix_i,
                                                                               float piy_i, float piz_i, bool has_ds_f,
                                                                               bool did_wrap, bool is_diag,
                                                                               const float* L, const float* inv_h,
                                                                               const float* inv_l, float& sxv,
                                                                               float& syv, float& szv) {
  if (has_ds_f) {
    slabb_ds_frac_shift(UBF(5248)[ii], UBF(5824)[ii], UBF(6400)[ii], UBF(193728)[ii], UBF(194240)[ii], UBF(194752)[ii],
                        j, sxv, syv, szv);
    return;
  }
  if (is_diag && !did_wrap) {
    sxv = fp_rint(safe_div_f32(pix_i - UBF(1792)[j], L[0]));
    syv = fp_rint(safe_div_f32(piy_i - UBF(2368)[j], L[4]));
    szv = fp_rint(safe_div_f32(piz_i - UBF(2944)[j], L[8]));
    return;
  }
  float plx_i = did_wrap ? UBF(192192)[ii] : 0.0f;
  float ply_i = did_wrap ? UBF(192704)[ii] : 0.0f;
  float plz_i = did_wrap ? UBF(193216)[ii] : 0.0f;
  float plx_j = did_wrap ? UBF(192192)[j] : 0.0f;
  float ply_j = did_wrap ? UBF(192704)[j] : 0.0f;
  float plz_j = did_wrap ? UBF(193216)[j] : 0.0f;
  slab_shift3_ds(pix_i, piy_i, piz_i, plx_i, ply_i, plz_i, UBF(1792)[j], UBF(2368)[j], UBF(2944)[j], plx_j, ply_j,
                 plz_j, did_wrap, inv_h, inv_l, sxv, syv, szv);
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_scalar_row(int32_t t, int32_t ii, uint64_t hm0,
                                                                            uint64_t hm1, bool has_ds_f, bool did_wrap,
                                                                            bool is_diag, const float* L,
                                                                            const float* inv_h, const float* inv_l,
                                                                            float rc_hi_f32, int32_t* sp_cnt) {
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  uint64_t m0 = ub_am[t * 4 + 0];
  uint64_t m1 = ub_am[t * 4 + 1];
  float pix_i = UBF(1792)[ii];
  float piy_i = UBF(2368)[ii];
  float piz_i = UBF(2944)[ii];
  uint64_t hms[2] = {hm0, hm1};
  for (int32_t hw = 0; hw < 2; ++hw) {
    uint64_t hm = hms[hw];
    while (hm != 0ULL) {
      int32_t j = hw * 64 + ctz64(hm);
      hm &= (hm - 1ULL);
      float sxv = 0.0f;
      float syv = 0.0f;
      float szv = 0.0f;
      slabb_half_compute_shift(ii, j, pix_i, piy_i, piz_i, has_ds_f, did_wrap, is_diag, L, inv_h, inv_l, sxv, syv, szv);
      if (sxv == UBF(9280)[t * 128 + j] && syv == UBF(21632)[t * 128 + j] && szv == UBF(33984)[t * 128 + j]) {
        continue;
      }
      slabb_half_update_pair(t, j, pix_i, piy_i, piz_i, sxv, syv, szv, L, rc_hi_f32, m0, m1);
    }
  }
  ub_am[t * 4 + 0] = m0;
  ub_am[t * 4 + 1] = m1;
  sp_cnt[t] = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_collect_rows(int32_t row_lo, int32_t n_rows,
                                                                              uint64_t vm1, bool is_diag,
                                                                              uint32_t need_hmask, float hg_thresh,
                                                                              const float* L, float rc_hi_f32,
                                                                              int32_t* hrows, uint64_t* h_m0,
                                                                              uint64_t* h_m1, int32_t& nh,
                                                                              int32_t& tot_half) {
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(uint64_t(176512));
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  const float rc_guard2 = rc_hi_f32 * 1.02f + 1.0e-3f;
  nh = 0;
  tot_half = 0;
  for (int32_t t = 0; t < n_rows; ++t) {
    const int32_t ii = row_lo + t;
    uint64_t hm0 = ub_half[2 * t];
    uint64_t hm1 = ub_half[2 * t + 1] & vm1;
    if (ii < 64) { hm0 &= ~(1ULL << ii); } else { hm1 &= ~(1ULL << (ii - 64)); }
    const uint64_t m0 = ub_am[t * 4 + 0];
    const uint64_t m1 = ub_am[t * 4 + 1];
    if (is_diag) {
      hm0 &= m0;
      hm1 &= m1;
    }
    if ((hm0 | hm1) == 0ULL) { continue; }
    if (!is_diag) { slabb_half_filter_nondiag(t, ii, m0, m1, need_hmask, hg_thresh, L, rc_guard2, hm0, hm1); }
    if ((hm0 | hm1) != 0ULL) {
      hrows[nh] = t;
      h_m0[nh] = hm0;
      h_m1[nh] = hm1;
      ++nh;
      tot_half += int32_t(popcnt64(hm0)) + int32_t(popcnt64(hm1));
    }
  }
}

__aicore__ static bool slab24_half_scalar(int32_t row_lo, int32_t n_rows, uint64_t vm1, bool has_ds_f, bool did_wrap,
                                          bool is_diag, uint32_t need_hmask, float hg_thresh, const float* L,
                                          float rc_hi_f32, int32_t* sp_cnt) {
  int32_t hrows[24];
  uint64_t h_m0[24];
  uint64_t h_m1[24];
  int32_t nh = 0;
  int32_t tot_half = 0;
  slabb_half_collect_rows(row_lo, n_rows, vm1, is_diag, need_hmask, hg_thresh, L, rc_hi_f32, hrows, h_m0, h_m1, nh,
                          tot_half);
  if (nh == 0) { return has_ds_f; }
  if (tot_half > 8 && (has_ds_f || !is_diag || did_wrap)) {
    slab24_half_vec(row_lo, nh, hrows, h_m0, h_m1, has_ds_f, did_wrap, L, rc_hi_f32, sp_cnt);
    return true;
  }
  float inv_h[9];
  float inv_l[9];
  if (!has_ds_f && (!is_diag || did_wrap)) { LatticeOps::invert_ds(L, inv_h, inv_l); }
  for (int32_t q = 0; q < nh; ++q) {
    int32_t t = hrows[q];
    slabb_half_scalar_row(t, row_lo + t, h_m0[q], h_m1[q], has_ds_f, did_wrap, is_diag, L, inv_h, inv_l, rc_hi_f32,
                          sp_cnt);
  }
  return has_ds_f;
}

__aicore__ static void slab24_filter_clean(__ubuf__ float* v_dx, __ubuf__ float* v_dy, __ubuf__ float* v_dz,
                                           __ubuf__ uint64_t* ub_half, __ubuf__ uint64_t* ub_mask, uint8_t repT,
                                           uint32_t need_hmask, float rc_hi_f32, float c0n2, float c1n2, float c2n2) {
  const uint8_t m_rep = uint8_t((int32_t(repT) * 8 + 255) >> 8);
  if ((need_hmask & 1u) == 0u) {
    float b2_0 = rc_hi_f32 * c0n2 * 1.02f + 0.005f;
    va_lt_b(ub_as<uint8_t>(ub_mask), v_dx, b2_0, repT);
    va_and_b(ub_as<uint16_t>(ub_half), ub_as<uint16_t>(ub_half), ub_as<uint16_t>(ub_mask), m_rep);
  }
  if ((need_hmask & 2u) == 0u) {
    float b2_1 = rc_hi_f32 * c1n2 * 1.02f + 0.005f;
    va_lt_b(ub_as<uint8_t>(ub_mask), v_dy, b2_1, repT);
    va_and_b(ub_as<uint16_t>(ub_half), ub_as<uint16_t>(ub_half), ub_as<uint16_t>(ub_mask), m_rep);
  }
  if ((need_hmask & 4u) == 0u) {
    float b2_2 = rc_hi_f32 * c2n2 * 1.02f + 0.005f;
    va_lt_b(ub_as<uint8_t>(ub_mask), v_dz, b2_2, repT);
    va_and_b(ub_as<uint16_t>(ub_half), ub_as<uint16_t>(ub_half), ub_as<uint16_t>(ub_mask), m_rep);
  }
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slabb_half_vec_small(int32_t row_lo, int32_t nh,
                                                                           const int32_t* hrows, const uint64_t* h_m0,
                                                                           const uint64_t* h_m1, const float* L,
                                                                           float rc_hi_f32, int32_t* sp_cnt) {
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  for (int32_t q = 0; q < nh; ++q) {
    const int32_t t = hrows[q];
    const int32_t ii = row_lo + t;
    uint64_t m0 = ub_am[t * 4 + 0];
    uint64_t m1 = ub_am[t * 4 + 1];
    float pix_i = UBF(1792)[ii];
    float piy_i = UBF(2368)[ii];
    float piz_i = UBF(2944)[ii];
    bool changed = false;
    uint64_t hms[2] = {h_m0[q], h_m1[q]};
    for (int32_t hw = 0; hw < 2; ++hw) {
      uint64_t hm = hms[hw];
      while (hm != 0ULL) {
        int32_t j = hw * 64 + ctz64(hm);
        hm &= (hm - 1ULL);
        float sxv = 0.0f;
        float syv = 0.0f;
        float szv = 0.0f;
        slabb_ds_frac_shift(UBF(5248)[ii], UBF(5824)[ii], UBF(6400)[ii], UBF(193728)[ii], UBF(194240)[ii],
                            UBF(194752)[ii], j, sxv, syv, szv);
        if (sxv == UBF(9280)[t * 128 + j] && syv == UBF(21632)[t * 128 + j] && szv == UBF(33984)[t * 128 + j]) {
          continue;
        }
        changed = true;
        slabb_half_update_pair(t, j, pix_i, piy_i, piz_i, sxv, syv, szv, L, rc_hi_f32, m0, m1);
      }
    }
    if (changed) {
      ub_am[t * 4 + 0] = m0;
      ub_am[t * 4 + 1] = m1;
      sp_cnt[t] = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_vec_chunk_init(int32_t row_lo, int32_t c0, int32_t cn,
                                                                                const int32_t* hrows, float* fxh_v,
                                                                                float* fyh_v, float* fzh_v) {
  for (int32_t q = 0; q < cn; ++q) {
    const int32_t ii = row_lo + hrows[c0 + q];
    fxh_v[q] = UBF(5248)[ii];
    fyh_v[q] = UBF(5824)[ii];
    fzh_v[q] = UBF(6400)[ii];
    v3_bias(UBF(58688 + 0 * 8192) + q * 128, UBF(6976), fxh_v[q], UBF(58688 + 1 * 8192) + q * 128, UBF(172032),
            UBF(193728)[ii], UBF(58688 + 4 * 8192) + q * 128, UBF(7552), fyh_v[q], 2);
    v3_bias(UBF(58688 + 5 * 8192) + q * 128, UBF(172544), UBF(194240)[ii], UBF(58688 + 8 * 8192) + q * 128, UBF(8128),
            fzh_v[q], UBF(58688 + 9 * 8192) + q * 128, UBF(173056), UBF(194752)[ii], 2);
  }
  Alu62::sync_v();
  for (int32_t q = 0; q < cn; ++q) {
    v3_bias(UBF(58688 + 2 * 8192) + q * 128, UBF(58688 + 0 * 8192) + q * 128, -fxh_v[q],
            UBF(58688 + 6 * 8192) + q * 128, UBF(58688 + 4 * 8192) + q * 128, -fyh_v[q],
            UBF(58688 + 10 * 8192) + q * 128, UBF(58688 + 8 * 8192) + q * 128, -fzh_v[q], 2);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_vec_chunk_ds(int32_t row_lo, int32_t c0, int32_t cn,
                                                                              const int32_t* hrows) {
  __ubuf__ float* w0x = UBF(58688 + 0 * 8192);
  __ubuf__ float* w1x = UBF(58688 + 1 * 8192);
  __ubuf__ float* w2x = UBF(58688 + 2 * 8192);
  __ubuf__ float* w3x = UBF(58688 + 3 * 8192);
  __ubuf__ float* w0y = UBF(58688 + 4 * 8192);
  __ubuf__ float* w1y = UBF(58688 + 5 * 8192);
  __ubuf__ float* w2y = UBF(58688 + 6 * 8192);
  __ubuf__ float* w3y = UBF(58688 + 7 * 8192);
  __ubuf__ float* w0z = UBF(58688 + 8 * 8192);
  __ubuf__ float* w1z = UBF(58688 + 9 * 8192);
  __ubuf__ float* w2z = UBF(58688 + 10 * 8192);
  __ubuf__ float* w3z = UBF(58688 + 11 * 8192);
  const uint8_t rep_c = uint8_t(cn * 2);
  float fxh_v[16];
  float fyh_v[16];
  float fzh_v[16];
  slabb_half_vec_chunk_init(row_lo, c0, cn, hrows, fxh_v, fyh_v, fzh_v);
  v3_sub_b(w3x, w0x, w2x, w3y, w0y, w2y, w3z, w0z, w2z, rep_c);
  for (int32_t q = 0; q < cn; ++q) {
    Alu62::s3(2, UBF(6976), w2x + q * 128, w2x + q * 128);
    va_bias(w3x + q * 128, w3x + q * 128, -fxh_v[q], 2);
    Alu62::s3(2, UBF(7552), w2y + q * 128, w2y + q * 128);
    va_bias(w3y + q * 128, w3y + q * 128, -fyh_v[q], 2);
    Alu62::s3(2, UBF(8128), w2z + q * 128, w2z + q * 128);
    va_bias(w3z + q * 128, w3z + q * 128, -fzh_v[q], 2);
  }
  Alu62::sync_v();
  v3_sub_b(w2x, w2x, w3x, w2y, w2y, w3y, w2z, w2z, w3z, rep_c);
  v3_add_b(w2x, w2x, w1x, w2y, w2y, w1y, w2z, w2z, w1z, rep_c);
  v3_add_b(w0x, w0x, w2x, w0y, w0y, w2y, w0z, w0z, w2z, rep_c);
  v3_rintf_b(w0x, w0x, w0y, w0y, w0z, w0z, rep_c);
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_vec_detect_chg(int32_t c0, int32_t cn,
                                                                                const int32_t* hrows) {
  __ubuf__ float* w0x = UBF(58688 + 0 * 8192);
  __ubuf__ float* w1x = UBF(58688 + 1 * 8192);
  __ubuf__ float* w0y = UBF(58688 + 4 * 8192);
  __ubuf__ float* w1y = UBF(58688 + 5 * 8192);
  __ubuf__ float* w0z = UBF(58688 + 8 * 8192);
  __ubuf__ float* w1z = UBF(58688 + 9 * 8192);
  const uint8_t rep_c = uint8_t(cn * 2);
  for (int32_t q = 0; q < cn; ++q) {
    const int32_t t = hrows[c0 + q];
    v3_sub(w1x + q * 128, w0x + q * 128, UBF(9280) + t * 128, w1y + q * 128, w0y + q * 128, UBF(21632) + t * 128,
           w1z + q * 128, w0z + q * 128, UBF(33984) + t * 128, 2);
  }
  Alu62::sync_v();
  v3_abs_b(w1x, w1x, w1y, w1y, w1z, w1z, rep_c);
  va_max_b(w1x, w1x, w1y, rep_c);
  va_max_b(w1x, w1x, w1z, rep_c);
  va_gt(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(173568))), w1x, 0.25f, rep_c);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slabb_half_vec_chunk_apply(int32_t row_lo, int32_t c0, int32_t cn,
                                                                                 const int32_t* hrows,
                                                                                 const uint64_t* h_m0,
                                                                                 const uint64_t* h_m1, const float* L,
                                                                                 float rc_hi_f32, int32_t* sp_cnt) {
  slabb_half_vec_detect_chg(c0, cn, hrows);
  __ubuf__ float* w0x = UBF(58688 + 0 * 8192);
  __ubuf__ float* w0y = UBF(58688 + 4 * 8192);
  __ubuf__ float* w0z = UBF(58688 + 8 * 8192);
  __ubuf__ uint64_t* ub_chg = ub_at<uint64_t>(uint64_t(173568));
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  for (int32_t q = 0; q < cn; ++q) {
    uint64_t ch[2] = {ub_chg[2 * q] & h_m0[c0 + q], ub_chg[2 * q + 1] & h_m1[c0 + q]};
    if ((ch[0] | ch[1]) == 0ULL) { continue; }
    const int32_t t = hrows[c0 + q];
    const int32_t ii = row_lo + t;
    uint64_t m0 = ub_am[t * 4 + 0];
    uint64_t m1 = ub_am[t * 4 + 1];
    float pix_i = UBF(1792)[ii];
    float piy_i = UBF(2368)[ii];
    float piz_i = UBF(2944)[ii];
    for (int32_t hw = 0; hw < 2; ++hw) {
      uint64_t cm = ch[hw];
      while (cm != 0ULL) {
        int32_t j = hw * 64 + ctz64(cm);
        cm &= (cm - 1ULL);
        slabb_half_update_pair(t, j, pix_i, piy_i, piz_i, w0x[q * 128 + j], w0y[q * 128 + j], w0z[q * 128 + j], L,
                               rc_hi_f32, m0, m1);
      }
    }
    ub_am[t * 4 + 0] = m0;
    ub_am[t * 4 + 1] = m1;
    sp_cnt[t] = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
  }
}

__aicore__ static void slab24_half_vec(int32_t row_lo, int32_t nh, const int32_t* hrows, const uint64_t* h_m0,
                                       const uint64_t* h_m1, bool has_ds_f, bool did_wrap, const float* L,
                                       float rc_hi_f32, int32_t* sp_cnt) {
  if (!has_ds_f) {
    float inv_h[9];
    float inv_l[9];
    LatticeOps::invert_ds(L, inv_h, inv_l);
    ds_matmul3_v(UBF(5248), UBF(193728), UBF(5824), UBF(194240), UBF(6400), UBF(194752), UBF(1792), UBF(2368),
                 UBF(2944), inv_h, inv_l, false, UBF(58688), 2, did_wrap ? UBF(192192) : nullptr,
                 did_wrap ? UBF(192704) : nullptr, did_wrap ? UBF(193216) : nullptr);
    knuth_twosum3_v(UBF(5248), UBF(193728), UBF(5824), UBF(194240), UBF(6400), UBF(194752), UBF(74176), UBF(76224),
                    UBF(78272), 2);
    xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  }
  int32_t th_cnt = 0;
  for (int32_t q = 0; q < nh; ++q) {
    th_cnt += int32_t(popcnt64(h_m0[q])) + int32_t(popcnt64(h_m1[q]));
  }
  if (th_cnt <= 48) {
    slabb_half_vec_small(row_lo, nh, hrows, h_m0, h_m1, L, rc_hi_f32, sp_cnt);
    return;
  }
  Alu62::mf();
  v3_scale(UBF(6976), UBF(5248), -1.0f, UBF(7552), UBF(5824), -1.0f, UBF(8128), UBF(6400), -1.0f, 2);
  Alu62::mf();
  v3_scale_b(UBF(172032), UBF(193728), -1.0f, UBF(172544), UBF(194240), -1.0f, UBF(173056), UBF(194752), -1.0f, 2);
  for (int32_t c0 = 0; c0 < nh; c0 += 16) {
    int32_t cn = (nh - c0 > 16) ? 16 : (nh - c0);
    slabb_half_vec_chunk_ds(row_lo, c0, cn, hrows);
    slabb_half_vec_chunk_apply(row_lo, c0, cn, hrows, h_m0, h_m1, L, rc_hi_f32, sp_cnt);
  }
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_SLABB_HALF_H_

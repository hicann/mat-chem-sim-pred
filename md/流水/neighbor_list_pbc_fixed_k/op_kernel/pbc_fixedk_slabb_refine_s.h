/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_REFINE_S_H_
#define PBC_FIXEDK_SLABB_REFINE_S_H_

#include "pbc_fixedk_slabb_half.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline F64Pair slabb_eft_axis_sqr(float dph_a, float dpl_a, const float* sv,
                                                                            const float* L, int ax) {
  float dvh = dph_a;
  float dvl = dpl_a;
  for (int r = 0; r < 3; ++r) {
    float sr = sv[r];
    float cr = -L[r * 3 + ax];
    if (sr == 0.0f || cr == 0.0f) { continue; }
    float asr = (sr < 0.0f) ? -sr : sr;
    float ph = 0.0f;
    float pl = 0.0f;
    if (asr <= 2.0f) {
      ph = sr * cr;
    } else {
      F64Pair prod = fp_two_prod(sr, cr);
      ph = prod.h;
      pl = prod.l;
    }
    F64Pair sum = fp_two_sum(dvh, ph);
    dvh = sum.h;
    dvl = dvl + (sum.l + pl);
  }
  F64Pair sq = fp_two_sqr(dvh);
  return {sq.h, sq.l + (2.0f * dvh * dvl + dvl * dvl)};
}

__aicore__ __attribute__((always_inline)) inline float slabb_eft_scalar_dist(int32_t ii, int32_t jj, float pix_i,
                                                                             float piy_i, float piz_i,
                                                                             __ubuf__ float* rsx, __ubuf__ float* rsy,
                                                                             __ubuf__ float* rsz, bool did_wrap,
                                                                             const float* L, float rc2_h, float rc2_l,
                                                                             float inf_val, bool& within_rc) {
  F64Pair p0 = fp_two_sum(pix_i, -UBF(1792)[jj]);
  F64Pair p1 = fp_two_sum(piy_i, -UBF(2368)[jj]);
  F64Pair p2 = fp_two_sum(piz_i, -UBF(2944)[jj]);
  float dph[3] = {p0.h, p1.h, p2.h};
  float dpl[3] = {p0.l, p1.l, p2.l};
  if (did_wrap) {
    dpl[0] += UBF(192192)[ii] - UBF(192192)[jj];
    dpl[1] += UBF(192704)[ii] - UBF(192704)[jj];
    dpl[2] += UBF(193216)[ii] - UBF(193216)[jj];
  }
  float sv[3] = {rsx[jj], rsy[jj], rsz[jj]};
  F64Pair q0 = slabb_eft_axis_sqr(dph[0], dpl[0], sv, L, 0);
  float hi = q0.h;
  float lo = q0.l;
#pragma nounroll
  for (int ax = 1; ax < 3; ++ax) {
    F64Pair qa = slabb_eft_axis_sqr(dph[ax], dpl[ax], sv, L, ax);
    F64Pair sum = fp_two_sum(hi, qa.h);
    hi = sum.h;
    lo = lo + (sum.l + qa.l);
  }
  within_rc = ((hi - rc2_h) + (lo - rc2_l) < 0.0f);
  if (!within_rc) { return inf_val; }
  if (!(hi > 0.0f)) { return 0.0f; }
  float r = fp_rsqrt(hi);
  float y = hi * r;
  F64Pair sy = fp_two_sqr(y);
  return y + 0.5f * r * (((hi - sy.h) - sy.l) + lo);
}

__aicore__ __attribute__((always_inline)) inline void slabb_dense_sparse_pass(int32_t Ni, int32_t n_rows,
                                                                              const int32_t* sp_cnt, uint8_t rep_s) {
  __ubuf__ float* s_sc = UBF(58688);
  __ubuf__ uint32_t* s_ji = UBU(64896);
  __ubuf__ float* s_buf_a = UBF(71104);
  __ubuf__ float* s_buf_b = UBF(83456);
  __ubuf__ uint32_t* s_out_j = UBU(102016);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  bool any_sparse = false;
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] > 0 && sp_cnt[t] <= 64) { any_sparse = true; }
  }
  if (!any_sparse) {
    Alu62::dp(rep_s, -1e38f, s_sc);
    va_dup_b(ub_as<int32_t>(s_out_j), int32_t(-1), rep_s);
    return;
  }
  Alu62::dp(rep_s, 1e38f, s_sc);
  va_dup_b(ub_as<int32_t>(s_ji), int32_t(-1), rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(Ni));
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t c = sp_cnt[t];
    if (c > 0 && c <= 64) {
      __ubuf__ uint32_t* mk = ub_as<uint32_t>(ub_am + t * 4);
      va_red(ub_as<uint32_t>(s_sc + t * 64), ub_as<uint32_t>(UBF(46336) + t * 128), mk, 1, 1, 0, 8, 8);
      va_red(s_ji + t * 64, UBU(8704), mk, 1, 1, 0, 8, 8);
    }
  }
  Alu62::sync_v();
  Alu62::mf();
  va_scale_b(s_sc, s_sc, -1.0f, rep_s);
  va_sort(s_buf_a, s_sc, s_ji, uint8_t(n_rows * 2));
  Alu62::sync_v();
  for (int32_t t = 0; t < n_rows; ++t) {
    __ubuf__ float* a1[4] = {s_buf_a + t * 128, s_buf_a + t * 128 + 64, s_buf_a + t * 128, s_buf_a + t * 128};
    va_mrg4(s_buf_b + t * 128, a1, pack_mrg_lens(32, 32, 0, 0), pack_mrg_cfg(1, 0x3));
  }
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, uint8_t(n_rows * 2), 1, 1, 8, 0);
  va_red(s_out_j, p32, p32, uint8_t(n_rows * 2), 1, 2, 8, 0);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_dense_full_pass(int32_t n_rows, const int32_t* sp_cnt) {
  __ubuf__ uint32_t* c_idx = UBU(8704);
  __ubuf__ float* v_d2 = UBF(46336);
  __ubuf__ float* s_sc = UBF(58688);
  __ubuf__ float* b_prop_a = UBF(71104);
  __ubuf__ float* b_prop_b = UBF(133120);
  __ubuf__ uint32_t* s_out_j = UBU(102016);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  Alu62::mf();
  va_scale_b(v_d2, v_d2, -1.0f, uint8_t(n_rows * 2));
  m_cmp(UBF(179328));
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] > 64) {
      va_sel_s(v_d2 + t * 128, v_d2 + t * 128, ub_as<uint8_t>(ub_am + t * 4), 2, 1, 1, 1, 8, 8, 1, 1);
    }
  }
  Alu62::sync_v();
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] > 64) { va_sort(b_prop_a + t * 256, v_d2 + t * 128, c_idx, 4); }
  }
  Alu62::sync_v();
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] > 64) {
      __ubuf__ float* p_a = b_prop_a + t * 256;
      __ubuf__ float* a4[4] = {p_a, p_a + 64, p_a + 128, p_a + 192};
      va_mrg4(b_prop_b + t * 256, a4, pack_mrg_lens(32, 32, 32, 32), pack_mrg_cfg(1, 0xF));
    }
  }
  Alu62::sync_v();
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] > 64) {
      __ubuf__ uint32_t* p32 = ub_as<uint32_t>(b_prop_b + t * 256);
      va_red(ub_as<uint32_t>(s_sc + t * 64), p32, p32, 2, 1, 1, 8, 0);
      va_red(s_out_j + t * 64, p32, p32, 2, 1, 2, 8, 0);
    }
  }
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slabb_dense_insert_sorted(float* ex_d, uint32_t* ex_j, int32_t k,
                                                                                float ed, uint32_t jj) {
  int32_t ins = k;
  while (ins > 0 && (ex_d[ins - 1] > ed || (ex_d[ins - 1] == ed && ex_j[ins - 1] > jj))) {
    ex_d[ins] = ex_d[ins - 1];
    ex_j[ins] = ex_j[ins - 1];
    --ins;
  }
  ex_d[ins] = ed;
  ex_j[ins] = jj;
}

__aicore__ __attribute__((always_inline)) inline bool slabb_dense_fix_bndry(int32_t Ni, int32_t row_lo, int32_t t,
                                                                            int32_t c_tot, float rc_lo2,
                                                                            float bnd_d2_gap, bool did_wrap,
                                                                            const float* L, float r_cut,
                                                                            bool& any_bndry) {
  __ubuf__ float* tmp_b = UBF(133120) + t * 256;
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(tmp_b);
  const float d2_63 = -tmp_b[126];
  const float d2_64 = -tmp_b[128];
  if (d2_63 < rc_lo2 && (d2_64 - d2_63) > bnd_d2_gap) { return true; }
  int32_t cap = (c_tot > 128) ? 128 : c_tot;
  int32_t p_lo = 63;
  while (p_lo > 0 && (d2_63 - (-tmp_b[(p_lo - 1) * 2])) <= bnd_d2_gap) { --p_lo; }
  int32_t p_hi = 64;
  while (p_hi + 1 < cap && ((-tmp_b[(p_hi + 1) * 2]) - d2_64) <= bnd_d2_gap) { ++p_hi; }
  int32_t sh_len = p_hi - p_lo + 1;
  if (d2_63 >= rc_lo2 || sh_len > 48) { return false; }
  const uint32_t inf_bits = 0x7F800000u;
  const float inf_v = *reinterpret_cast<const float*>(&inf_bits);
  F64Pair rc2_p = fp_two_sqr(r_cut);
  const int32_t ii = row_lo + t;
  float ex_d[48];
  uint32_t ex_j[48];
  for (int32_t k = 0; k < sh_len; ++k) {
    uint32_t jj = p32[(p_lo + k) * 2 + 1];
    bool ok = false;
    float ed = (jj < uint32_t(Ni))
                   ? slabb_eft_scalar_dist(ii, int32_t(jj), UBF(1792)[ii], UBF(2368)[ii], UBF(2944)[ii],
                                           UBF(9280) + t * 128, UBF(21632) + t * 128, UBF(33984) + t * 128, did_wrap, L,
                                           rc2_p.h, rc2_p.l, inf_v, ok)
                   : inf_v;
    slabb_dense_insert_sorted(ex_d, ex_j, k, ed, jj);
  }
  int32_t keep_end = (p_hi < 63) ? p_hi : 63;
  for (int32_t pos = p_lo; pos <= keep_end; ++pos) {
    float dv = ex_d[pos - p_lo];
    UBF(58688)[t * 64 + pos] = -(dv * dv);
    UBU(102016)[t * 64 + pos] = ex_j[pos - p_lo];
  }
  any_bndry = true;
  return true;
}

__aicore__ static bool slab24_dense_sort(int32_t Ni, int32_t row_lo, int32_t n_rows, int32_t* sp_cnt, float rc_hi_val,
                                         float rc_lo_f32, float tie_tol_f32, float d_err, bool did_wrap,
                                         const float* L, float r_cut) {
  const uint8_t rep_s = uint8_t(n_rows);
  const float bnd_tol = (tie_tol_f32 > 4.0f * d_err) ? tie_tol_f32 : (4.0f * d_err);
  const float bnd_d2_gap = 2.2f * rc_hi_val * bnd_tol + bnd_tol * bnd_tol + 1.0e-6f;
  const float rc_lo2 = rc_lo_f32 * rc_lo_f32;
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  slabb_dense_sparse_pass(Ni, n_rows, sp_cnt, rep_s);
  slabb_dense_full_pass(n_rows, sp_cnt);
  bool any_bndry = false;
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] <= 64) { continue; }
    if (!slabb_dense_fix_bndry(Ni, row_lo, t, sp_cnt[t], rc_lo2, bnd_d2_gap, did_wrap, L, r_cut, any_bndry)) {
      return false;
    }
    sp_cnt[t] = 64;
  }
  if (any_bndry) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
  return true;
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_s_sort_runs(__ubuf__ float* sd,
                                                                               __ubuf__ uint32_t* sj, int32_t c,
                                                                               uint64_t f0) {
  for (int32_t k = 0; k < c;) {
    if (((f0 >> k) & 1ULL) == 0ULL) {
      ++k;
      continue;
    }
    int32_t lo = k;
    while (k < c && (((f0 >> k) & 1ULL) != 0ULL)) { ++k; }
    slab_ins_sort_dj(sd, sj, lo, k);
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slabb_refine_s_compact(__ubuf__ float* sd,
                                                                                __ubuf__ uint32_t* sj, int32_t c,
                                                                                float inf_val) {
  return slab_compact_dj(sd, sj, c, inf_val);
}

__aicore__ static void slab24_refine_s(const uint64_t* flg0, const int32_t* sp_cnt, int32_t row_lo, int32_t n_rows,
                                       int32_t padS, bool did_wrap, const float* L, float rc2_h, float rc2_l) {
  const uint32_t inf_bits = 0x7F800000u;
  const float inf_val = *reinterpret_cast<const float*>(&inf_bits);
  __ubuf__ int32_t* out_num = UBI(178816);
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t c = sp_cnt[t];
    uint64_t f0 = flg0[t];
    if (f0 == 0ULL) {
      out_num[t] = (c < 64) ? c : 64;
      continue;
    }
    const int32_t ii = row_lo + t;
    float pix_i = UBF(1792)[ii];
    float piy_i = UBF(2368)[ii];
    float piz_i = UBF(2944)[ii];
    __ubuf__ float* sd = UBF(95808) + t * padS;
    __ubuf__ uint32_t* sj = UBU(102016) + t * padS;
    bool dropped = false;
    uint64_t m0 = f0;
    while (m0 != 0ULL) {
      int32_t k = ctz64(m0);
      m0 &= (m0 - 1ULL);
      bool ok = false;
      float ed = slabb_eft_scalar_dist(ii, int32_t(sj[k]), pix_i, piy_i, piz_i, UBF(9280) + t * 128,
                                       UBF(21632) + t * 128, UBF(33984) + t * 128, did_wrap, L, rc2_h, rc2_l, inf_val,
                                       ok);
      sd[k] = ed;
      if (!ok) {
        sj[k] = 0xFFFFFFFFu;
        dropped = true;
      }
    }
    slabb_refine_s_sort_runs(sd, sj, c, f0);
    int32_t oc = dropped ? slabb_refine_s_compact(sd, sj, c, inf_val) : c;
    out_num[t] = (oc < 64) ? oc : 64;
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_REFINE_S_H_

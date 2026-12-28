/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABA_GENERAL_H_
#define PBC_FIXEDK_SLABA_GENERAL_H_

#include "pbc_fixedk_slaba_cx_prep.h"
#include "pbc_fixedk_slaba_gen_prep.h"
#include "pbc_fixedk_slaba_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_sub_box(
    const float* L, bool is_diag, uint8_t rep_t) {
  __ubuf__ float* v_sx = UBF(9280);
  __ubuf__ float* v_sy = UBF(17536);
  __ubuf__ float* v_sz = UBF(25792);
  __ubuf__ float* v_t0 = UBF(74112);
  __ubuf__ float* v_t1 = UBF(82368);
  __ubuf__ float* v_t2 = UBF(90624);
  if (is_diag) {
    v3_axpy_b(v_t0, v_sx, -L[0], v_t1, v_sy, -L[4], v_t2, v_sz, -L[8], rep_t);
    return;
  }
  if (L[0] != 0.0f) { va_axpy(v_t0, v_sx, -L[0], rep_t); }
  if (L[1] != 0.0f) { va_axpy(v_t1, v_sx, -L[1], rep_t); }
  if (L[2] != 0.0f) { va_axpy(v_t2, v_sx, -L[2], rep_t); }
  Alu62::sync_v();
  if (L[3] != 0.0f) { va_axpy(v_t0, v_sy, -L[3], rep_t); }
  if (L[4] != 0.0f) { va_axpy(v_t1, v_sy, -L[4], rep_t); }
  if (L[5] != 0.0f) { va_axpy(v_t2, v_sy, -L[5], rep_t); }
  Alu62::sync_v();
  if (L[6] != 0.0f) { va_axpy(v_t0, v_sz, -L[6], rep_t); }
  if (L[7] != 0.0f) { va_axpy(v_t1, v_sz, -L[7], rep_t); }
  if (L[8] != 0.0f) { va_axpy(v_t2, v_sz, -L[8], rep_t); }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_screen(
    const SlabGenState& st, int32_t i0, int32_t n_scr) {
  const uint8_t rep_t = uint8_t((n_scr * st.npad) >> 6);
  Alu62::mf();
  slaba_bias_rows(UBF(34048), UBF(42304), UBF(50560), UBF(5248), UBF(5824), UBF(6400), UBF(6976), UBF(7552),
                  UBF(8128), i0, n_scr, st.npad, st.rep_n);
  Alu62::sync_v();
  v3_rintf(UBF(9280), UBF(34048), UBF(17536), UBF(42304), UBF(25792), UBF(50560), rep_t);
  if (st.need_half_guard) {
    Alu62::sync_v();
    v3_sub_b(UBF(34048), UBF(34048), UBF(9280), UBF(42304), UBF(42304), UBF(17536), UBF(50560), UBF(50560),
             UBF(25792), rep_t);
    v3_abs_b(UBF(34048), UBF(34048), UBF(42304), UBF(42304), UBF(50560), UBF(50560), rep_t);
    va_max_b(UBF(34048), UBF(34048), UBF(42304), rep_t);
    va_max_b(UBF(34048), UBF(34048), UBF(50560), rep_t);
    va_gt(UBB(185408), UBF(34048), st.hg_thresh, rep_t);
  }
  slaba_bias_rows(UBF(74112), UBF(82368), UBF(90624), UBF(1792), UBF(2368), UBF(2944), UBF(3520), UBF(4096),
                  UBF(4672), i0, n_scr, st.npad, st.rep_n);
  Alu62::sync_v();
  slaba_gen_fp32_sub_box(st.L, st.is_diag, rep_t);
  slaba_screen_d2_lt(rep_t, st.rc_hi_f32);
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_half_one(
    const SlabGenState& st, int32_t t, int32_t j, float pix_i, float piy_i, float piz_i, float sxv, float syv,
    float szv, uint64_t& m0, uint64_t& m1) {
  const float* L = st.L;
  UBF(9280)[t * st.npad + j] = sxv;
  UBF(17536)[t * st.npad + j] = syv;
  UBF(25792)[t * st.npad + j] = szv;
  float dxv = (pix_i - UBF(1792)[j]) - (sxv * L[0] + syv * L[3] + szv * L[6]);
  float dyv = (piy_i - UBF(2368)[j]) - (sxv * L[1] + syv * L[4] + szv * L[7]);
  float dzv = (piz_i - UBF(2944)[j]) - (sxv * L[2] + syv * L[5] + szv * L[8]);
  float d2v = dxv * dxv + dyv * dyv + dzv * dzv;
  UBF(98880)[t * st.npad + j] = d2v;
  uint64_t bit = (j < 64) ? (1ULL << j) : (1ULL << (j - 64));
  uint64_t& dst_m = (j < 64) ? m0 : m1;
  if (!(d2v < st.rc_hi_f32)) {
    dst_m &= ~bit;
  } else {
    dst_m |= bit;
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_half_row(
    const SlabGenState& st, int32_t ii, int32_t t, uint64_t hm0, uint64_t hm1, uint64_t& m0, uint64_t& m1) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  float pix_i = px[ii];
  float piy_i = py[ii];
  float piz_i = pz[ii];
  float fxh_i = st.has_ds_f ? UBF(5248)[ii] : 0.0f;
  float fyh_i = st.has_ds_f ? UBF(5824)[ii] : 0.0f;
  float fzh_i = st.has_ds_f ? UBF(6400)[ii] : 0.0f;
  float fxl_i = st.has_ds_f ? UBF(193728)[ii] : 0.0f;
  float fyl_i = st.has_ds_f ? UBF(194240)[ii] : 0.0f;
  float fzl_i = st.has_ds_f ? UBF(194752)[ii] : 0.0f;
  for (int32_t hw = 0; hw < 2; ++hw) {
    uint64_t hm = (hw == 0) ? hm0 : hm1;
    int32_t jbase = hw * 64;
    while (hm != 0ULL) {
      int32_t j = jbase + ctz64(hm);
      hm &= (hm - 1ULL);
      float sxv = 0.0f;
      float syv = 0.0f;
      float szv = 0.0f;
      if (!st.has_ds_f) {
        LatticeOps::exact_shift3(pix_i, piy_i, piz_i, px[j], py[j], pz[j], st.inv_h, st.inv_l, sxv, syv, szv);
      } else {
        slaba_shift_ds_pair(fxh_i, fyh_i, fzh_i, fxl_i, fyl_i, fzl_i, j, sxv, syv, szv);
      }
      slaba_gen_fp32_half_one(st, t, j, pix_i, piy_i, piz_i, sxv, syv, szv, m0, m1);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_masks(
    const SlabGenState& st, int32_t i0, int32_t n_scr, int32_t* sp_cnt) {
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(185152ULL);
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(185408ULL);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(186176ULL);
  for (int32_t t = 0; t < n_scr; ++t) {
    const int32_t ii = i0 + t;
    uint64_t m0 = ((st.rep_n == 1) ? ub_mask[t] : ub_mask[2 * t]) & st.vm0;
    uint64_t m1 = ((st.rep_n == 1) ? 0ULL : ub_mask[2 * t + 1]) & st.vm1;
    if (ii < 64) {
      m0 &= ~(1ULL << ii);
    } else {
      m1 &= ~(1ULL << (ii - 64));
    }
    if (st.need_half_guard) {
      uint64_t hm0 = ((st.rep_n == 1) ? ub_half[t] : ub_half[2 * t]) & st.vm0;
      uint64_t hm1 = ((st.rep_n == 1) ? 0ULL : ub_half[2 * t + 1]) & st.vm1;
      if (ii < 64) {
        hm0 &= ~(1ULL << ii);
      } else {
        hm1 &= ~(1ULL << (ii - 64));
      }
      if ((hm0 | hm1) != 0ULL) { slaba_gen_fp32_half_row(st, ii, t, hm0, hm1, m0, m1); }
    }
    sp_cnt[t] = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
    ub_am[t * 4 + 0] = m0;
    ub_am[t * 4 + 1] = m1;
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_flag_row(
    int32_t t, int32_t c, int32_t pad_s, uint64_t& f0, uint64_t& f1) {
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(185408ULL);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(185920ULL);
  f0 = 0ULL;
  f1 = 0ULL;
  if (c <= 0) { return; }
  uint64_t cm0 = (c >= 64) ? ~0ULL : ((1ULL << c) - 1ULL);
  uint64_t cm1 = (c <= 64) ? 0ULL : ((c >= 128) ? ~0ULL : ((1ULL << (c - 64)) - 1ULL));
  uint64_t t0m = 0ULL;
  uint64_t t1m = 0ULL;
  uint64_t b0m = 0ULL;
  uint64_t b1m = 0ULL;
  if (pad_s != 32) {
    int32_t pr = pad_s >> 6;
    b0m = ub_half[t * pr] & cm0;
    if (pr > 1) { b1m = ub_half[t * pr + 1] & cm1; }
    if (c > 1) {
      int32_t nc = c - 1;
      t0m = ub_tmask[t * pr] & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
      if (pr > 1 && nc > 64) {
        t1m = ub_tmask[t * pr + 1] & ((nc >= 128) ? ~0ULL : ((1ULL << (nc - 64)) - 1ULL));
      }
    }
  } else {
    int32_t sh = (t & 1) * 32;
    b0m = (ub_half[t >> 1] >> sh) & cm0;
    if (c > 1) { t0m = (ub_tmask[t >> 1] >> sh) & ((1ULL << (c - 1)) - 1ULL); }
  }
  f0 = (b0m | t0m | (t0m << 1)) & cm0;
  f1 = (b1m | t1m | (t1m << 1) | ((t0m >> 63) & 1ULL)) & cm1;
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_gen_fp32_flags(
    int32_t sub, int32_t sub_rows, int32_t pad_s, const int32_t* sp_cnt, uint64_t* flg0, uint64_t* flg1) {
  int32_t tot_flagged = 0;
  for (int32_t t = 0; t < sub_rows; ++t) {
    uint64_t f0 = 0ULL;
    uint64_t f1 = 0ULL;
    slaba_gen_fp32_flag_row(t, sp_cnt[sub + t], pad_s, f0, f1);
    flg0[t] = f0;
    flg1[t] = f1;
    tot_flagged += int32_t(popcnt64(f0)) + int32_t(popcnt64(f1));
  }
  return tot_flagged;
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_fp32_compact_sort(
    const SlabGenState& st, int32_t sub, int32_t sub_rows, int32_t pad_s, uint8_t rep_s, uint8_t b_rep,
    const int32_t* sp_cnt) {
  __ubuf__ float* s_sc = UBF(118464);
  __ubuf__ uint32_t* s_ji = UBU(122624);
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ float* s_sh1 = UBF(151616);
  __ubuf__ float* s_diff = UBF(155776);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(186176ULL);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  Alu62::dp(rep_s, 1e38f, s_sc);
  va_dup_b(ub_as<int32_t>(s_ji), int32_t(-1), rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(st.ni));
  for (int32_t t = 0; t < sub_rows; ++t) {
    if (sp_cnt[sub + t] > 0) {
      __ubuf__ uint32_t* mk = ub_as<uint32_t>(ub_am + (sub + t) * 4);
      va_red(ub_as<uint32_t>(s_sc + t * pad_s), ub_as<uint32_t>(UBF(98880) + (sub + t) * st.npad), mk, 1, 1, 0, 8, 8);
      va_red(s_ji + t * pad_s, UBU(8704), mk, 1, 1, 0, 8, 8);
    }
  }
  Alu62::sync_v();
  Alu62::mf();
  va_scale_b(s_sc, s_sc, -1.0f, rep_s);
  slaba_merge_sort_out(pad_s, sub_rows, b_rep);
  va_abs(s_outD, s_sc, rep_s);
  va_gt_b(UBB(185664), s_sc, -1e36f, rep_s);
  va_sqrt_b(s_outD, s_outD, rep_s);
  va_gath(ub_as<uint32_t>(s_sh1), UBU(187456), uint32_t(reinterpret_cast<uint64_t>(s_outD)), 8, rep_s);
  va_ge_b(UBB(185408), s_outD, st.rc_lo_f32, rep_s);
  Alu62::s3(rep_s, s_sh1, s_outD, s_diff);
  m_cmp(UBF(185024));
  va_sel_s(s_outD, s_outD, UBB(185664), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_lt(UBB(185920), s_diff, st.tie_tol_f32, rep_s);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_gen_fp32_resolve(
    const SlabGenState& st, int32_t i0, int32_t row_lo, int32_t sub, int32_t sub_rows, int32_t pad_s,
    int32_t tot_flagged, const uint64_t* flg0, const uint64_t* flg1, const int32_t* sp_cnt, int32_t* ocnt,
    bool& fixed_t) {
  if (tot_flagged != 0) {
    uint64_t pk_rf = uint64_t(uint32_t(sub_rows)) | (uint64_t(uint32_t(i0 + sub)) << 8) |
                     (uint64_t(uint32_t(row_lo)) << 16) | (uint64_t(uint32_t(st.npad)) << 24) |
                     (uint64_t(uint32_t(pad_s)) << 32) | (uint64_t(uint32_t(st.ki)) << 40) |
                     (st.did_wrap ? (1ULL << 56) : 0ULL) | (uint64_t(uint32_t(sub)) << 57);
    fixed_t = true;
    return slab_refine_flags_s(flg0, flg1, sp_cnt + sub, ocnt, pk_rf, st.rc2_h, st.rc2_l);
  }
  int32_t max_oc = 0;
  for (int32_t t = 0; t < sub_rows; ++t) {
    int32_t c = sp_cnt[sub + t];
    ocnt[t] = c;
    UBI(184512)[(i0 + sub - row_lo) + t] = (c < st.ki) ? c : st.ki;
    if (c > max_oc) { max_oc = c; }
  }
  return max_oc;
}

__aicore__ __attribute__((always_inline)) inline bool slaba_gen_fp32_sub(
    SlabGenState& st, __gm__ int32_t* idx, __gm__ float* dist, int64_t b, int32_t i0, int32_t row_lo, int32_t sub,
    int32_t sub_rows, int32_t max_c, const int32_t* sp_cnt, int32_t* ocnt, int32_t& db, bool* db_in_flight,
    int32_t* db_prev_pad) {
  const int32_t sl = db;
  slaba_wait_db(sl, db_in_flight);
  __ubuf__ int32_t* out_idx[2] = {UBI(159936), UBI(166080)};
  __ubuf__ float* out_dst[2] = {UBF(172224), UBF(178368)};
  __ubuf__ int32_t* oidx = out_idx[sl];
  __ubuf__ float* odst = out_dst[sl];
  if (max_c != 0) {
    const int32_t pad_s = (max_c <= 32) ? 32 : ((max_c <= 64) ? 64 : 128);
    const uint8_t rep_s = uint8_t((sub_rows * pad_s + 63) >> 6);
    const uint8_t b_rep = uint8_t(sub_rows * (pad_s >> 5));
    slaba_gen_fp32_compact_sort(st, sub, sub_rows, pad_s, rep_s, b_rep, sp_cnt);
    uint64_t flg0[16];
    uint64_t flg1[16];
    int32_t tot_flagged = slaba_gen_fp32_flags(sub, sub_rows, pad_s, sp_cnt, flg0, flg1);
    if (tot_flagged > 36 && tot_flagged >= 2 * sub_rows) {
      st.crystal_mode = true;
      return true;
    }
    bool fixed_t = false;
    int32_t max_oc = slaba_gen_fp32_resolve(st, i0, row_lo, sub, sub_rows, pad_s, tot_flagged, flg0, flg1, sp_cnt, ocnt,
                                            fixed_t);
    slaba_pack_nonzero(oidx, odst, ocnt, sub_rows, pad_s, st.ki, rep_s, max_oc, fixed_t, db_prev_pad[sl]);
  } else {
    slaba_pack_empty(oidx, odst, i0 + sub - row_lo, sub_rows, st.ki, db_prev_pad[sl]);
  }
  slaba_dma_out(idx, dist, oidx, odst, (b * st.N + i0 + sub) * st.K, sub_rows, st.ki, db, db_in_flight);
  return false;
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_gen_fp32_burst(
    SlabGenState& st, __gm__ int32_t* idx, __gm__ float* dist, int64_t b, int32_t i0, int32_t row_lo, int32_t row_hi,
    int32_t* sp_cnt, int32_t* ocnt, int32_t& db, bool* db_in_flight, int32_t* db_prev_pad) {
  const int32_t n_scr = ((row_hi - i0) > st.fp32_burst) ? st.fp32_burst : (row_hi - i0);
  slaba_gen_fp32_screen(st, i0, n_scr);
  slaba_gen_fp32_masks(st, i0, n_scr, sp_cnt);
  for (int32_t sub = 0; sub < n_scr;) {
    int32_t sub_rows = 0;
    int32_t max_c = 0;
    while (sub + sub_rows < n_scr) {
      int32_t c = sp_cnt[sub + sub_rows];
      int32_t nm = (c > max_c) ? c : max_c;
      int32_t np = (nm <= 32) ? 32 : ((nm <= 64) ? 64 : 128);
      int32_t mr = safe_div_i32(1024, np);
      if (mr > st.max_r_cap) { mr = st.max_r_cap; }
      if (sub_rows > 0 && sub_rows + 1 > mr) { break; }
      max_c = nm;
      ++sub_rows;
    }
    if (slaba_gen_fp32_sub(st, idx, dist, b, i0, row_lo, sub, sub_rows, max_c, sp_cnt, ocnt, db, db_in_flight,
                           db_prev_pad)) {
      return i0 + sub;
    }
    sub += sub_rows;
  }
  return i0 + n_scr;
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_init_state(
    SlabGenState& st, int64_t N, int64_t K, float r_cut) {
  st.N = N;
  st.K = K;
  st.ni = int32_t(N);
  st.ki = int32_t(K);
  st.npad = (st.ni <= 64) ? 64 : 128;
  st.rep_n = uint8_t(st.npad >> 6);
  st.vm0 = (st.ni >= 64) ? ~0ULL : ((1ULL << st.ni) - 1ULL);
  st.vm1 = (st.ni <= 64) ? 0ULL : ((st.ni >= 128) ? ~0ULL : ((1ULL << (st.ni - 64)) - 1ULL));
  st.r_cut = r_cut;
  st.rc2 = r_cut * r_cut;
  F64Pair rcp = fp_two_sqr(r_cut);
  st.rc2_h = rcp.h;
  st.rc2_l = rcp.l;
  st.max_r_cap = (st.ki <= 64) ? 24 : ((st.ki <= 128) ? 12 : safe_div_i32(1536, st.ki));
  st.fp32_burst = (st.ki <= 64) ? 16 : ((st.max_r_cap < 8) ? st.max_r_cap : 8);
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_gen_run_crystal(
    const SlabGenState& st, __gm__ int32_t* idx, __gm__ float* dist, int64_t b, int32_t i0, int32_t row_lo,
    int32_t row_hi, int32_t& db, bool* db_in_flight, int32_t* db_prev_pad) {
  uint32_t cflags = (st.is_diag ? 1u : 0u) | (st.need_half_guard ? 2u : 0u) | (st.has_ds_f ? 4u : 0u) |
                    (st.did_wrap ? 8u : 0u) | (st.fast_col_exact ? 16u : 0u);
  SlabCrystalCfg cctx{idx,        dist,      b,        st.N,         st.K,         i0,           row_lo,
                      row_hi,     st.max_r_cap, st.vm0, st.vm1,      st.L,         st.inv_h,     st.inv_l,
                      st.max_f,   st.rc2_h,  st.rc2_l, st.hg_thresh, st.rc_hi_eft, cflags,       db,
                      db_in_flight, db_prev_pad};
  int32_t n_rows = slab_crystal_exec(&cctx);
  db = cctx.db;
  return n_rows;
}

__aicore__ static void slab_general_exec(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
                                         __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, float r_cut,
                                         bool force_crystal, int32_t single_b, int32_t single_lo, int32_t single_hi) {
  const int64_t B = int64_t(bnk >> 32);
  const int64_t N = int64_t((bnk >> 16) & 0xFFFFULL);
  const int64_t K = int64_t(bnk & 0xFFFFULL);
  int64_t b0 = 0;
  int64_t b1 = 0;
  int32_t row_lo = 0;
  int32_t row_hi = int32_t(N);
  if (!slaba_gen_partition(B, N, K, single_b, single_lo, single_hi, b0, b1, row_lo, row_hi)) { return; }
  SlabGenState st{};
  slaba_gen_init_state(st, N, K, r_cut);
  slaba_gen_init_luts(pos, box, b0, N, st.ni, st.rep_n);
  int32_t db = 0;
  bool db_in_flight[2] = {false, false};
  int32_t db_prev_pad[2] = {999, 999};
  int32_t sp_cnt[24];
  int32_t ocnt[24];
  for (int64_t b = b0; b < b1; ++b) {
    slaba_gen_prep_batch(pos, box, b, b0, force_crystal, st);
    for (int32_t i0 = row_lo; i0 < row_hi;) {
      if (!st.crystal_mode) {
        i0 = slaba_gen_fp32_burst(st, idx, dist, b, i0, row_lo, row_hi, sp_cnt, ocnt, db, db_in_flight, db_prev_pad);
      } else {
        i0 += slaba_gen_run_crystal(st, idx, dist, b, i0, row_lo, row_hi, db, db_in_flight, db_prev_pad);
      }
    }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID1>();
    gm_write_a(num + b * N + row_lo, UBI(184512), uint32_t((row_hi - row_lo) * 4));
    if (b + 1 < b1) { xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID1>(); }
  }
  if (db_in_flight[0]) { wait_p<PIPE_MTE3, PIPE_S, EVENT_ID2>(); }
  if (db_in_flight[1]) { wait_p<PIPE_MTE3, PIPE_S, EVENT_ID3>(); }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABA_GENERAL_H_

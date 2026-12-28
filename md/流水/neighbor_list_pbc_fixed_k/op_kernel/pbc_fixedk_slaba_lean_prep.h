/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABA_LEAN_PREP_H_
#define PBC_FIXEDK_SLABA_LEAN_PREP_H_

#include "pbc_fixedk_slaba_eft.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct SlabLeanCfg {
  int64_t b;
  int64_t N;
  int64_t K;
  int32_t ni;
  int32_t w_row_lo;
  int32_t w_row_hi;
  float L_lc[9];
  float max_L;
  float r_cut;
  float rc2;
  float max_f_in;
  float max_p_in;
  float half_thr;
  uint64_t vm0;
  uint64_t vm1;
  bool did_wrap;
  bool check_half;
  bool is_diag_l;
  bool is_ltri_l;
  bool fast_col;
  bool exact_prod;
};

__aicore__ __attribute__((always_inline)) inline void slaba_lean_partition_auto(
    int32_t bi, int32_t ni, int64_t N, int32_t bid, int32_t bnum, int32_t& my_b, int32_t& w_row_lo,
    int32_t& w_row_hi) {
  const int32_t base_w = safe_div_i32(bnum, bi);
  const int32_t rem_w = bnum - base_w * bi;
  const int32_t split_bid = rem_w * (base_w + 1);
  int32_t local_w = 0;
  int32_t nw_b = 0;
  if (!(bid < split_bid)) {
    nw_b = base_w;
    int32_t off = bid - split_bid;
    my_b = rem_w + safe_div_i32(off, nw_b);
    local_w = off - (my_b - rem_w) * nw_b;
  } else {
    nw_b = base_w + 1;
    my_b = safe_div_i32(bid, nw_b);
    local_w = bid - my_b * nw_b;
  }
  const int32_t base_r = safe_div_i32(ni, nw_b);
  const int32_t rem_r = ni - base_r * nw_b;
  w_row_lo = (local_w < rem_r) ? (local_w * (base_r + 1)) : (rem_r * (base_r + 1) + (local_w - rem_r) * base_r);
  w_row_hi = w_row_lo + ((local_w < rem_r) ? (base_r + 1) : base_r);
  if (nw_b > 1) {
    if (local_w > 0 && (((int64_t(my_b) * N + w_row_lo) & 1LL) != 0LL)) { ++w_row_lo; }
    if (local_w + 1 < nw_b && (((int64_t(my_b) * N + w_row_hi) & 1LL) != 0LL)) { ++w_row_hi; }
    if (w_row_hi > ni) { w_row_hi = ni; }
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_init_box(SlabLeanCfg& lc) {
  slaba_copy_box(UBF(1536), lc.L_lc);
  bool upper_zero = (lc.L_lc[1] == 0.0f && lc.L_lc[2] == 0.0f && lc.L_lc[5] == 0.0f);
  bool lower_zero = (lc.L_lc[3] == 0.0f && lc.L_lc[6] == 0.0f && lc.L_lc[7] == 0.0f);
  lc.is_ltri_l = upper_zero;
  lc.is_diag_l = upper_zero && lower_zero;
  bool q16_l = true;
  float max_l = 0.0f;
  for (int t = 0; t < 9; ++t) {
    float a = (lc.L_lc[t] < 0.0f) ? -lc.L_lc[t] : lc.L_lc[t];
    if (a > max_l) { max_l = a; }
    if (a != 0.0f && (a > 256.0f || (a * 16.0f) != fp_rint(a * 16.0f))) { q16_l = false; }
  }
  lc.max_L = max_l;
  lc.fast_col = (lc.is_ltri_l && q16_l && lc.max_f_in <= 128.0f);
  lc.exact_prod = (lc.max_f_in <= 1.24f) || (q16_l && lc.max_f_in <= 128.0f);
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_init_cfg(SlabLeanCfg& lc) {
  __ubuf__ uint64_t* ub_msh1 = ub_at<uint64_t>(187136ULL);
  ub_msh1[0] = ~1ULL;
  for (int32_t w = 1; w < 12; ++w) {
    ub_msh1[w] = ~0ULL;
  }
  slaba_lean_init_box(lc);
  lc.rc2 = lc.r_cut * lc.r_cut;
  lc.vm0 = (lc.ni >= 64) ? ~0ULL : ((1ULL << lc.ni) - 1ULL);
  lc.vm1 = (lc.ni <= 64) ? 0ULL : ((lc.ni >= 128) ? ~0ULL : ((1ULL << (lc.ni - 64)) - 1ULL));
  Alu62::mf();
  v3_dup(ub_as<uint32_t>(UBF(185024)), 0x7F800000u, UBF(195264), -1e38f, UBI(195392), int32_t(-1), 1);
  va_dup(UBU(4800), uint32_t(384u * 4u), 1);
  const uint8_t init_nr = uint8_t(((lc.w_row_hi - lc.w_row_lo) > 24) ? 24 : (lc.w_row_hi - lc.w_row_lo));
  va_dup(UBI(159936), int32_t(-1), init_nr);
  va_dup(ub_as<uint32_t>(UBF(172224)), 0x7F800000u, init_nr);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_shl(ub_as<uint16_t>(UBU(3520)), ub_as<uint16_t>(UBU(8704)), uint16_t(2), 2);
  Alu62::mf();
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_brc_diff(int32_t row_lo, int32_t n_rows) {
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  __ubuf__ float* v_dx = UBF(74112);
  __ubuf__ float* v_dy = UBF(86464);
  __ubuf__ float* v_dz = UBF(98816);
  __ubuf__ float* v_t0 = UBF(118464);
  const int32_t al_r = row_lo & ~7;
  const int32_t sh_r = row_lo & 7;
  const uint8_t brc_rep = uint8_t((sh_r + n_rows + 7) >> 3);
  va_brcb(ub_as<uint32_t>(v_t0), ub_as<uint32_t>(fx + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(v_t0 + 256), ub_as<uint32_t>(fy + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(v_t0 + 512), ub_as<uint32_t>(fz + al_r), 1, 8, brc_rep);
  Alu62::sync_v();
  __ubuf__ float* qx_s = v_t0 + sh_r * 8;
  __ubuf__ float* qy_s = v_t0 + 256 + sh_r * 8;
  __ubuf__ float* qz_s = v_t0 + 512 + sh_r * 8;
  const uint8_t nr8 = uint8_t(n_rows);
  va_sub_s(v_dx + 0, qx_s, fx + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dx + 64, qx_s, fx + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dy + 0, qy_s, fy + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dy + 64, qy_s, fy + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dz + 0, qz_s, fz + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dz + 64, qz_s, fz + 64, nr8, 1, 0, 1, 16, 1, 0);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_prep_flat_idx(int32_t row_lo, int32_t n_rows) {
  __ubuf__ float* v_dx = UBF(74112);
  __ubuf__ float* v_dy = UBF(86464);
  __ubuf__ float* v_t1 = UBF(130816);
  const int32_t al_r2 = row_lo & ~7;
  const int32_t sh_r2 = row_lo & 7;
  const uint8_t brc_rep2 = uint8_t((sh_r2 + n_rows + 7) >> 3);
  const uint8_t nr8_2 = uint8_t(n_rows);
  va_brcb(ub_as<uint32_t>(v_t1), UBU(3520) + al_r2, 1, 8, brc_rep2);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_or_s(ub_as<uint16_t>(v_dx + 0), ub_as<uint16_t>(UBU(8704) + 0), ub_as<uint16_t>(UBU(8704) + 0), nr8_2, 1, 1, 1,
          16, 0, 0);
  va_or_s(ub_as<uint16_t>(v_dx + 64), ub_as<uint16_t>(UBU(8704) + 64), ub_as<uint16_t>(UBU(8704) + 64), nr8_2, 1, 1, 1,
          16, 0, 0);
  Alu62::sync_v();
  __ubuf__ uint16_t* qi4 = ub_as<uint16_t>(v_t1 + sh_r2 * 8);
  va_or_s(ub_as<uint16_t>(v_dy + 0), qi4, qi4, nr8_2, 1, 0, 0, 16, 1, 1);
  va_or_s(ub_as<uint16_t>(v_dy + 64), qi4, qi4, nr8_2, 1, 0, 0, 16, 1, 1);
  Alu62::mf();
}

__aicore__ __attribute__((always_inline)) inline bool slaba_lean_screen_tile(
    const SlabLeanCfg& lc, int32_t row_lo, int32_t n_rows) {
  __ubuf__ float* v_dx = UBF(74112);
  __ubuf__ float* v_dy = UBF(86464);
  __ubuf__ float* v_dz = UBF(98816);
  __ubuf__ float* v_t0 = UBF(118464);
  __ubuf__ float* v_t1 = UBF(130816);
  __ubuf__ float* v_t2 = UBF(143168);
  const uint8_t rep_t = uint8_t(n_rows * 2);
  Alu62::mf();
  slaba_lean_brc_diff(row_lo, n_rows);
  v3_rintf_b(UBF(9280), v_dx, UBF(21632), v_dy, UBF(33984), v_dz, rep_t);
  v3_sub_b(v_dx, v_dx, UBF(9280), v_dy, v_dy, UBF(21632), v_dz, v_dz, UBF(33984), rep_t);
  if (__builtin_expect(lc.check_half, 0)) {
    if (slab_lean_half_check(row_lo, n_rows, rep_t, lc.vm0, lc.vm1, lc.half_thr)) { return false; }
  }
  if (!lc.is_ltri_l) {
    slab_lean_skew_d2(lc.L_lc, rep_t);
  } else {
    v3_scale_b(v_t0, v_dx, lc.L_lc[0], v_t1, v_dy, lc.L_lc[4], v_t2, v_dz, lc.L_lc[8], rep_t);
    if (lc.L_lc[3] != 0.0f) { va_axpy(v_t0, v_dy, lc.L_lc[3], rep_t); }
    if (lc.L_lc[7] != 0.0f) { va_axpy(v_t1, v_dz, lc.L_lc[7], rep_t); }
    if (lc.L_lc[3] != 0.0f || lc.L_lc[7] != 0.0f) { Alu62::sync_v(); }
    if (lc.L_lc[6] != 0.0f) { va_axpy_b(v_t0, v_dz, lc.L_lc[6], rep_t); }
  }
  v3_mul_b(v_t0, v_t0, v_t0, v_t1, v_t1, v_t1, v_t2, v_t2, v_t2, rep_t);
  Alu62::a3b(rep_t, v_t0, v_t1, v_t0);
  Alu62::a3b(rep_t, v_t0, v_t2, v_t0);
  float d_err_lc = 2.0e-6f * (lc.max_p_in + (2.0f * lc.max_f_in + 1.0f) * lc.max_L + lc.r_cut);
  float wide_m = 4.0e-3f * lc.rc2 + 3.0f * lc.r_cut * d_err_lc + d_err_lc * d_err_lc;
  float wide_l = 32.0f * lc.r_cut * 2.0e-5f * lc.max_L;
  float rc_thr = lc.rc2 + ((wide_l > wide_m) ? wide_l : wide_m);
  va_lt(UBB(111168), v_t0, rc_thr, rep_t);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  slaba_lean_prep_flat_idx(row_lo, n_rows);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  return true;
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_count_tile(
    const SlabLeanCfg& lc, int32_t row_lo, int32_t n_rows, int32_t* sp_cnt, int32_t& max_c, int32_t& tot_c) {
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(111168ULL);
  __ubuf__ uint64_t* ub_flat_m = ub_at<uint64_t>(4032ULL);
  __ubuf__ uint32_t* ub_roff = UBU(4544);
  __ubuf__ uint32_t* ub_rmask32 = UBU(4672);
  max_c = 0;
  tot_c = 0;
  for (int32_t t = 0; t < n_rows; ++t) {
    const int32_t ii = row_lo + t;
    uint64_t m0 = ub_mask[2 * t] & lc.vm0;
    uint64_t m1 = ub_mask[2 * t + 1] & lc.vm1;
    if (ii < 64) {
      m0 &= ~(1ULL << ii);
    } else {
      m1 &= ~(1ULL << (ii - 64));
    }
    int32_t c = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
    if (c > max_c) { max_c = c; }
    sp_cnt[t] = c;
    ub_flat_m[2 * t + 0] = m0;
    ub_flat_m[2 * t + 1] = m1;
    ub_roff[t] = uint32_t(tot_c << 2);
    ub_rmask32[t] = (c >= 32) ? 0xFFFFFFFFu : ((c > 0) ? ((1u << c) - 1u) : 0u);
    tot_c += c;
  }
  if ((n_rows & 1) != 0) { ub_rmask32[n_rows] = 0u; }
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_lean_write_empty(
    const SlabLeanCfg& lc, __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, int32_t row_lo,
    int32_t n_rows) {
  __ubuf__ int32_t* out_num = UBI(184512);
  __ubuf__ int32_t* oidx = UBI(159936);
  __ubuf__ float* odst = UBF(172224);
  for (int32_t t = 0; t < n_rows; ++t) {
    out_num[t] = 0;
  }
  if (row_lo > lc.w_row_lo) {
    Alu62::mf();
    va_dup(oidx, int32_t(-1), uint8_t(n_rows));
    va_dup(ub_as<uint32_t>(odst), 0x7F800000u, uint8_t(n_rows));
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  const int64_t goff = (lc.b * lc.N + row_lo) * lc.K;
  const uint16_t oblks = uint16_t((n_rows * 64 * 4) >> 5);
  gm_st_blk(idx + goff, oidx, 0, 1, oblks, 0, 0);
  gm_st_blk(dist + goff, odst, 0, 1, oblks, 0, 0);
  gm_write_a(num + lc.b * lc.N + row_lo, out_num, uint32_t(n_rows * 4));
  if (row_lo + 24 < lc.w_row_hi) { pipe_barrier(PIPE_ALL); }
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_flat_gather(
    int32_t n_rows, uint8_t rke, bool did_wrap) {
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ uint32_t* b_joff = UBU(72000);
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* flat_m32 = ub_as<uint32_t>(ub_at<uint64_t>(4032ULL));
  const int32_t tail_o = int32_t(rke - 1u) * 64;
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  v3_dup(UBF(63552) + tail_o, 0.0f, UBF(65664) + tail_o, 0.0f, UBF(67776) + tail_o, 0.0f, 1);
  va_dup(ub_as<int32_t>(b_ji + tail_o), int32_t(0), 1);
  va_dup_b(ub_as<int32_t>(b_joff + tail_o), int32_t(0), 1);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * 128));
  va_red(UBU(63552), UBU(9280), flat_m32, 1, 1, 0, 8, 8);
  va_red(UBU(65664), UBU(21632), flat_m32, 1, 1, 0, 8, 8);
  va_red(UBU(67776), UBU(33984), flat_m32, 1, 1, 0, 8, 8);
  va_red(b_ji, UBU(74112), flat_m32, 1, 1, 0, 8, 8);
  va_red(b_joff, UBU(86464), flat_m32, 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  va_gath(UBU(50880), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, rke);
  va_gath(UBU(52992), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, rke);
  va_gath(UBU(55104), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, rke);
  const int32_t se = int32_t(rke) * 64;
  const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
  if (did_wrap) {
    va_gath(ub_as<uint32_t>(ws_eft + 10 * sse), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(192192))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 12 * sse), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(192704))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 14 * sse), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(193216))), 8, rke);
  }
  Alu62::sync_v();
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_shl(ub_as<uint16_t>(b_joff), ub_as<uint16_t>(b_ji), uint16_t(2), rke);
  Alu62::mf();
  Alu62::sync_v();
  slaba_lean_gen_gath_pj(rke, did_wrap);
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_flat_path(
    const SlabLeanCfg& lc, int32_t n_rows, int32_t tot_c, uint8_t rep_s, float rc2_h, float rc2_l) {
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ float* ws_eft = UBF(74112);
  const uint8_t rke = uint8_t((tot_c + 63) >> 6);
  slaba_lean_flat_gather(n_rows, rke, lc.did_wrap);
  if (lc.did_wrap) {
    slab_lean_eft_path(lc.L_lc[0], lc.L_lc[3], lc.L_lc[4], lc.L_lc[6], lc.L_lc[7], lc.L_lc[8], rc2_h, rc2_l, rke,
                       1u | (lc.fast_col ? 2u : 0u));
  } else {
    slab_eft_ltri_core(lc.L_lc, lc.is_diag_l, lc.is_ltri_l, lc.fast_col, lc.exact_prod, rc2_h, rc2_l, rke);
  }
  Alu62::mf();
  Alu62::sc(rke, -1.0f, ws_eft, ws_eft);
  const uint8_t brc_ro = uint8_t((n_rows + 7) >> 3);
  __ubuf__ uint32_t* ub_ro_brc = UBU(143296);
  __ubuf__ uint32_t* ub_uoff = UBU(126784);
  va_brcb(ub_ro_brc, UBU(4544), 1, 8, brc_ro);
  Alu62::sync_v();
  m_cmp(UBF(195264));
  va_sel_s(ws_eft, ws_eft, UBB(185664), rke, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(ub_as<float>(UBI(195392)));
  va_sel_s(ub_as<float>(b_ji), ub_as<float>(b_ji), UBB(185664), rke, 1, 1, 1, 8, 8, 1, 1);
  Alu62::mn();
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_add_s(ub_as<int32_t>(ub_uoff), ub_as<int32_t>(ub_ro_brc), ub_as<int32_t>(UBU(3520)), uint8_t(n_rows), 1, 0, 1, 4,
           1, 0);
  Alu62::mf();
  Alu62::sync_v();
  m_cmp(ub_as<float>(UBU(4800)));
  va_sel_s(ub_as<float>(ub_uoff), ub_as<float>(ub_uoff), UBB(4672), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::mn();
  Alu62::ms(1ULL, 0ULL);
  Alu62::dp(1, -1e38f, ws_eft + 384);
  va_dup(ub_as<int32_t>(b_ji + 384), int32_t(-1), 1);
  Alu62::mf();
  Alu62::sync_v();
  va_gath(UBU(118464), ub_uoff, uint32_t(reinterpret_cast<uint64_t>(ws_eft)), 8, rep_s);
  va_gath(UBU(122624), ub_uoff, uint32_t(reinterpret_cast<uint64_t>(b_ji)), 8, rep_s);
}

__aicore__ __attribute__((always_inline)) inline bool slaba_lean_fix_ties(int32_t n_rows) {
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  __ubuf__ int32_t* out_num = UBI(184512);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(185664ULL);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(185920ULL);
  bool fixed_t = false;
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t oc = int32_t(popcnt64((ub_vmask[t >> 1] >> ((t & 1) * 32)) & 0xFFFFFFFFULL));
    out_num[t] = oc;
    if (oc <= 1) { continue; }
    uint64_t e0 = (ub_tmask[t >> 1] >> ((t & 1) * 32)) & ((1ULL << (oc - 1)) - 1ULL);
    if (e0 == 0ULL) { continue; }
    if ((e0 & (e0 << 1)) != 0ULL) {
      TopKOps::sort_tied_runs(s_outD + t * 32, s_outJ + t * 32, oc, 64, e0, 0ULL);
      fixed_t = true;
      continue;
    }
    __ubuf__ uint32_t* oj = s_outJ + t * 32;
    uint64_t em = e0;
    while (em != 0ULL) {
      int32_t p = ctz64(em);
      em &= (em - 1ULL);
      uint32_t j0 = oj[p];
      uint32_t j1 = oj[p + 1];
      if (j0 > j1) {
        oj[p] = j1;
        oj[p + 1] = j0;
        fixed_t = true;
      }
    }
  }
  return fixed_t;
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_sort_dist(
    __gm__ float* dist, int64_t goff, int32_t n_rows, uint8_t rep_s, uint32_t obytes) {
  __ubuf__ float* s_sc = UBF(118464);
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ float* odst = UBF(172224);
  Alu62::sync_v();
  va_sort(UBF(126784), s_sc, UBU(122624), uint8_t(n_rows));
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = UBU(126784);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, uint8_t(n_rows), 1, 1, 8, 0);
  va_red(UBU(147456), p32, p32, uint8_t(n_rows), 1, 2, 8, 0);
  Alu62::sync_v();
  va_abs(s_outD, s_sc, rep_s);
  va_gt(UBB(185664), s_sc, -1e36f, rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * 32));
  va_red(UBU(151616), ub_as<uint32_t>(s_sc), UBU(187136), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_s, s_sc, UBF(151616), UBF(155776));
  m_cmp(UBF(185024));
  va_sel_s(s_outD, s_outD, UBB(185664), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(UBB(185920), UBF(155776), 0.0f, rep_s);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_outD), ub_as<uint16_t>(s_outD), uint8_t(n_rows), 1, 1, 1, 8, 4, 4);
  Alu62::mf();
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  Alu62::wr(obytes, odst, dist + goff);
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_sort_store(
    const SlabLeanCfg& lc, __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, int32_t row_lo,
    int32_t n_rows, uint8_t rep_s) {
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  __ubuf__ int32_t* oidx = UBI(159936);
  const int64_t goff = (lc.b * lc.N + row_lo) * lc.K;
  const uint32_t obytes = uint32_t(n_rows * 64 * 4);
  slaba_lean_sort_dist(dist, goff, n_rows, rep_s, obytes);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  bool fixed_t = slaba_lean_fix_ties(n_rows);
  sig_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  if (fixed_t) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_outJ), ub_as<uint16_t>(s_outJ), uint8_t(n_rows), 1, 1, 1, 8, 4, 4);
  Alu62::mf();
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  wait_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  gm_write_a(num + lc.b * lc.N + row_lo, UBI(184512), uint32_t(n_rows * 4));
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  Alu62::wr(obytes, oidx, idx + goff);
  if (row_lo + 24 < lc.w_row_hi) { pipe_barrier(PIPE_ALL); }
}

__aicore__ __attribute__((always_inline)) inline bool slaba_lean_run_tile(
    const SlabLeanCfg& lc, __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, int32_t row_lo,
    int32_t n_rows) {
  if (!slaba_lean_screen_tile(lc, row_lo, n_rows)) { return false; }
  int32_t sp_cnt[24];
  int32_t max_c = 0;
  int32_t tot_c = 0;
  slaba_lean_count_tile(lc, row_lo, n_rows, sp_cnt, max_c, tot_c);
  if (max_c == 0) {
    slaba_lean_write_empty(lc, idx, dist, num, row_lo, n_rows);
    return true;
  }
  if (max_c > 32) { return false; }
  const uint8_t rep_s = uint8_t((n_rows * 32 + 63) >> 6);
  F64Pair rcp = fp_two_sqr(lc.r_cut);
  if (tot_c <= 384) {
    slaba_lean_flat_path(lc, n_rows, tot_c, rep_s, rcp.h, rcp.l);
  } else {
    __ubuf__ uint64_t* ub_flat_m = ub_at<uint64_t>(4032ULL);
    __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(186176ULL);
    for (int32_t t = 0; t < n_rows; ++t) {
      ub_am[t * 4 + 0] = ub_flat_m[2 * t + 0];
      ub_am[t * 4 + 1] = ub_flat_m[2 * t + 1];
    }
    slab_lean_general_path(lc.ni, row_lo, n_rows, sp_cnt, rep_s, lc.did_wrap, lc.L_lc, lc.is_diag_l, lc.is_ltri_l,
                           lc.fast_col, lc.exact_prod, rcp.h, rcp.l);
  }
  slaba_lean_sort_store(lc, idx, dist, num, row_lo, n_rows, rep_s);
  return true;
}

static __aicore__ bool slab_lean_crystal_path(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
                                              __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, float r_cut,
                                              bool did_wrap, float max_f_in, float max_p_in, bool check_half,
                                              float half_thr, int32_t single_b, int32_t single_lo, int32_t single_hi) {
  (void)pos;
  (void)box;
  const int64_t B = int64_t(bnk >> 32);
  const int64_t N = int64_t((bnk >> 16) & 0xFFFFULL);
  const int64_t K = int64_t(bnk & 0xFFFFULL);
  const int32_t bid = int32_t(get_block_idx()) * 2 + int32_t(get_subblockid());
  const int32_t bnum = int32_t(get_block_num()) * 2;
  const int32_t bi = int32_t(B);
  const int32_t ni = int32_t(N);
  const int32_t ki = int32_t(K);
  if (bnum < bi || ki != 64 || ni <= 64 || ni > 128) { return false; }
  int32_t my_b = single_b;
  int32_t w_row_lo = single_lo;
  int32_t w_row_hi = single_hi;
  if (!(single_b >= 0)) { slaba_lean_partition_auto(bi, ni, N, bid, bnum, my_b, w_row_lo, w_row_hi); }
  if (w_row_hi <= w_row_lo) { return true; }
  SlabLeanCfg lc{};
  lc.b = int64_t(my_b);
  lc.N = N;
  lc.K = K;
  lc.ni = ni;
  lc.w_row_lo = w_row_lo;
  lc.w_row_hi = w_row_hi;
  lc.r_cut = r_cut;
  lc.max_f_in = max_f_in;
  lc.max_p_in = max_p_in;
  lc.half_thr = half_thr;
  lc.did_wrap = did_wrap;
  lc.check_half = check_half;
  slaba_lean_init_cfg(lc);
  for (int32_t row_lo = w_row_lo; row_lo < w_row_hi; row_lo += 24) {
    const int32_t n_rows = ((w_row_hi - row_lo) > 24) ? 24 : (w_row_hi - row_lo);
    if (!slaba_lean_run_tile(lc, idx, dist, num, row_lo, n_rows)) { return false; }
  }
  return true;
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_SLABA_LEAN_PREP_H_

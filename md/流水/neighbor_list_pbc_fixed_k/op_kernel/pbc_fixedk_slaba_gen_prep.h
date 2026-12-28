/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABA_GEN_PREP_H_
#define PBC_FIXEDK_SLABA_GEN_PREP_H_

#include "pbc_fixedk_slaba_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct SlabGenState {
  int64_t N;
  int64_t K;
  int32_t ni;
  int32_t ki;
  int32_t npad;
  uint8_t rep_n;
  uint64_t vm0;
  uint64_t vm1;
  float r_cut;
  float rc2;
  float rc2_h;
  float rc2_l;
  float L[9];
  float inv_h[9];
  float inv_l[9];
  float max_L;
  float max_cn2;
  float max_p;
  float max_f;
  float rc_hi_f32;
  float rc_lo_f32;
  float tie_tol_f32;
  float hg_thresh;
  float rc_hi_eft;
  int32_t max_r_cap;
  int32_t fp32_burst;
  bool is_diag;
  bool fast_col_exact;
  bool need_half_guard;
  bool has_ds_f;
  bool did_wrap;
  bool crystal_mode;
};

__aicore__ __attribute__((always_inline)) inline bool slaba_gen_partition_many(
    int64_t B, int64_t N, int64_t K, int64_t bid, int64_t bnum, int64_t& b0, int64_t& b1, int32_t& row_lo,
    int32_t& row_hi) {
  const int64_t base_w = safe_div_i64(bnum, B);
  const int64_t rem_w = bnum - base_w * B;
  const int64_t split_bid = rem_w * (base_w + 1);
  int64_t my_b = 0;
  int64_t local_w = 0;
  int64_t nw_b = 0;
  if (!(bid < split_bid)) {
    nw_b = base_w;
    const int64_t off = bid - split_bid;
    my_b = rem_w + safe_div_i64(off, nw_b);
    local_w = off - (my_b - rem_w) * nw_b;
  } else {
    nw_b = base_w + 1;
    my_b = safe_div_i64(bid, nw_b);
    local_w = bid - my_b * nw_b;
  }
  const int64_t base_r = safe_div_i64(N, nw_b);
  const int64_t rem_r = N - base_r * nw_b;
  int64_t i0 = (local_w < rem_r) ? (local_w * (base_r + 1)) : (rem_r * (base_r + 1) + (local_w - rem_r) * base_r);
  int64_t i1 = i0 + ((local_w < rem_r) ? (base_r + 1) : base_r);
  if (K == 64 && nw_b > 1) {
    if (local_w > 0 && (((my_b * N + i0) & 1LL) != 0LL)) { ++i0; }
    if (local_w + 1 < nw_b && (((my_b * N + i1) & 1LL) != 0LL)) { ++i1; }
    if (i1 > N) { i1 = N; }
  }
  if (i0 >= i1) { return false; }
  b0 = my_b;
  b1 = my_b + 1;
  row_lo = int32_t(i0);
  row_hi = int32_t(i1);
  return true;
}

__aicore__ __attribute__((always_inline)) inline bool slaba_gen_partition(
    int64_t B, int64_t N, int64_t K, int32_t single_b, int32_t single_lo, int32_t single_hi, int64_t& b0, int64_t& b1,
    int32_t& row_lo, int32_t& row_hi) {
  const int64_t bid = int64_t(get_block_idx()) * 2 + int64_t(get_subblockid());
  const int64_t bnum = int64_t(get_block_num()) * 2;
  row_lo = 0;
  row_hi = int32_t(N);
  if (single_b >= 0) {
    b0 = int64_t(single_b);
    b1 = b0 + 1;
    row_lo = single_lo;
    row_hi = single_hi;
    return (row_hi > row_lo);
  }
  if (bnum >= B) { return slaba_gen_partition_many(B, N, K, bid, bnum, b0, b1, row_lo, row_hi); }
  const int64_t b_per_c = safe_div_i64(B + bnum - 1, bnum);
  b0 = bid * b_per_c;
  b1 = b0 + b_per_c;
  if (b1 > B) { b1 = B; }
  return (b0 < b1);
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_init_luts(
    __gm__ const float* pos, __gm__ const float* box, int64_t b0, int64_t N, int32_t ni, uint8_t rep_n) {
  __ubuf__ float* s_sh1 = UBF(151616);
  __ubuf__ uint32_t* off1 = UBU(187456);
  gm_read_a(UBF(0), pos + b0 * N * 3, uint32_t(ni * 12));
  Alu62::rd(36u, box + b0 * 9, UBF(1536));
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  build_index_lut(UBU(8704), UBU(186944), off1, s_sh1, UBF(155776), rep_n);
  Alu62::mf();
  v3_dup(ub_as<uint32_t>(UBF(185024)), 0x7F800000u, UBF(195264), -1e38f, UBI(195392), int32_t(-1), 1);
  va_i2f_b(s_sh1, ub_as<int32_t>(off1), rep_n);
  if (rep_n == 1) { va_bias_b(s_sh1 + 64, s_sh1, 256.0f, 1); }
  va_bias_b(s_sh1 + 128, s_sh1, 512.0f, 2);
  va_bias_b(s_sh1 + 256, s_sh1, 1024.0f, 4);
  va_bias_b(s_sh1 + 512, s_sh1, 2048.0f, 8);
  va_rints_b(ub_as<int32_t>(off1), s_sh1, 16);
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_wrap_batch(SlabGenState& st) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  __ubuf__ float* kx = UBF(9280);
  __ubuf__ float* ky = UBF(17536);
  __ubuf__ float* kz = UBF(25792);
  __ubuf__ float* w0 = UBF(74112);
  __ubuf__ float* w1 = UBF(82368);
  __ubuf__ float* w2 = UBF(90624);
  __ubuf__ float* px_l = UBF(192192);
  __ubuf__ float* py_l = UBF(192704);
  __ubuf__ float* pz_l = UBF(193216);
  __ubuf__ float* fx_l = UBF(193728);
  __ubuf__ float* fy_l = UBF(194240);
  __ubuf__ float* fz_l = UBF(194752);
  ds_matmul3_v(fx, fx_l, fy, fy_l, fz, fz_l, px, py, pz, st.inv_h, st.inv_l, false, w0, st.rep_n);
  st.has_ds_f = true;
  Alu62::mf();
  v3_add_b(w0, fx, fx_l, w1, fy, fy_l, w2, fz, fz_l, st.rep_n);
  v3_rintf_b(kx, w0, ky, w1, kz, w2, st.rep_n);
  v3_sub_b(fx, fx, kx, fy, fy, ky, fz, fz, kz, st.rep_n);
  knuth_twosum3_v(fx, fx_l, fy, fy_l, fz, fz_l, UBF(34048), UBF(42304), UBF(98880), st.rep_n);
  v3_dup_b(px_l, 0.0f, py_l, 0.0f, pz_l, 0.0f, st.rep_n);
  float neg_l[9];
  for (int t = 0; t < 9; ++t) {
    neg_l[t] = -st.L[t];
  }
  ds_matmul3_v(px, px_l, py, py_l, pz, pz_l, kx, ky, kz, neg_l, nullptr, true, w0, st.rep_n);
  knuth_twosum3_v(px, px_l, py, py_l, pz, pz_l, UBF(34048), UBF(42304), UBF(98880), st.rep_n);
  v3_scale(UBF(3520), px, -1.0f, UBF(4096), py, -1.0f, UBF(4672), pz, -1.0f, st.rep_n);
  v3_scale(UBF(6976), fx, -1.0f, UBF(7552), fy, -1.0f, UBF(8128), fz, -1.0f, st.rep_n);
  st.did_wrap = true;
  st.max_f = 0.55f;
  st.max_p = 1.6f * st.max_L;
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_analyze_box(SlabGenState& st) {
  slaba_copy_box(UBF(1536), st.L);
  st.is_diag = LatticeOps::invert_f32(st.L, st.inv_h);
  float max_l = 0.0f;
  bool fast_col_exact = true;
  for (int t = 0; t < 9; ++t) {
    float a = (st.L[t] < 0.0f) ? -st.L[t] : st.L[t];
    if (a > max_l) { max_l = a; }
    if (!st.is_diag && fast_col_exact && a != 0.0f) {
      float s16 = a * 16.0f;
      if (a > 65536.0f || s16 != fp_rint(s16)) { fast_col_exact = false; }
    }
  }
  st.max_L = max_l;
  st.fast_col_exact = fast_col_exact;
  float c0 = st.inv_h[0] * st.inv_h[0] + st.inv_h[3] * st.inv_h[3] + st.inv_h[6] * st.inv_h[6];
  float c1 = st.inv_h[1] * st.inv_h[1] + st.inv_h[4] * st.inv_h[4] + st.inv_h[7] * st.inv_h[7];
  float c2 = st.inv_h[2] * st.inv_h[2] + st.inv_h[5] * st.inv_h[5] + st.inv_h[8] * st.inv_h[8];
  float max_cn2 = (c1 > c0) ? c1 : c0;
  if (c2 > max_cn2) { max_cn2 = c2; }
  st.max_cn2 = max_cn2;
  st.need_half_guard = (st.rc2 * max_cn2 >= 0.235f);
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_compute_frac_extents(SlabGenState& st) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  __ubuf__ float* v_dx = UBF(34048);
  __ubuf__ float* v_t0 = UBF(74112);
  __ubuf__ float* ub_red = UBF(191680);
  Alu62::sync_v();
  if (!st.is_diag) {
    v3_scale(fx, px, st.inv_h[0], fy, px, st.inv_h[1], fz, px, st.inv_h[2], st.rep_n);
    va_max_b(v_dx, v_dx, UBF(42304), st.rep_n);
    v3_axpy(fx, py, st.inv_h[3], fy, py, st.inv_h[4], fz, py, st.inv_h[5], st.rep_n);
    va_max_b(v_dx, v_dx, UBF(50560), st.rep_n);
    v3_axpy_b(fx, pz, st.inv_h[6], fy, pz, st.inv_h[7], fz, pz, st.inv_h[8], st.rep_n);
  } else {
    v3_scale(fx, px, st.inv_h[0], fy, py, st.inv_h[4], fz, pz, st.inv_h[8], st.rep_n);
    va_max_b(v_dx, v_dx, UBF(42304), st.rep_n);
  }
  v3_abs(v_t0, fx, UBF(82368), fy, UBF(90624), fz, st.rep_n);
  if (st.is_diag) { Alu62::mx3(st.rep_n, v_dx, UBF(50560), v_dx); }
  Alu62::sync_v();
  va_max_b(v_t0, v_t0, UBF(82368), st.rep_n);
  va_max_b(v_t0, v_t0, UBF(90624), st.rep_n);
  Alu62::mn();
  Alu62::ms(st.vm0, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red, v_dx, 1, 1, 1, 8);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 16, v_t0, 1, 1, 1, 8);
  if (st.rep_n > 1) {
    Alu62::ms(st.vm1, 0ULL);
    va_cmax<Order_t::VALUE_INDEX>(ub_red + 8, v_dx + 64, 1, 1, 1, 8);
    va_cmax<Order_t::VALUE_INDEX>(ub_red + 24, v_t0 + 64, 1, 1, 1, 8);
  }
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  st.max_p = ub_red[0];
  st.max_f = ub_red[16];
  if (st.rep_n > 1) {
    if (ub_red[8] > st.max_p) { st.max_p = ub_red[8]; }
    if (ub_red[24] > st.max_f) { st.max_f = ub_red[24]; }
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_set_tols(SlabGenState& st, bool force_crystal) {
  const float max_s_est = 2.0f * st.max_f + 1.0f;
  const float eps_f = 1.1920929e-7f;
  const float d_err = (st.did_wrap ? 4.0f : 2.5f) * eps_f * (st.max_p + max_s_est * st.max_L + st.r_cut);
  const float rc_scale = (st.r_cut > 1.0f) ? st.r_cut : 1.0f;
  const float rc_hi_val = st.r_cut + 2.0f * d_err;
  st.rc_hi_f32 = rc_hi_val * rc_hi_val;
  st.rc_lo_f32 = (st.r_cut > 2.0f * d_err) ? (st.r_cut - 2.0f * d_err) : 0.0f;
  float tie_tol = (st.did_wrap || st.max_f <= 1.5f) ? (0.25f * d_err) : (4.0f * d_err);
  st.tie_tol_f32 = (tie_tol < 4.5e-6f) ? 4.5e-6f : tie_tol;
  float hg_m = 16.0f * eps_f * (st.max_f + 1.0f) * (1.0f + st.max_p * st.max_cn2);
  hg_m = (hg_m < 1.0e-5f) ? 1.0e-5f : ((hg_m > 2.0e-3f) ? 2.0e-3f : hg_m);
  st.hg_thresh = 0.5f - hg_m;
  float wide_m = 4.0e-3f * st.rc2;
  float wide_l = 32.0f * st.r_cut * 2.0e-5f * st.max_L;
  st.rc_hi_eft = st.rc2 + ((wide_l > wide_m) ? wide_l : wide_m);
  st.crystal_mode = (!(d_err < 5.0e-5f * rc_scale)) || force_crystal;
}

__aicore__ __attribute__((always_inline)) inline void slaba_gen_prep_batch(
    __gm__ const float* pos, __gm__ const float* box, int64_t b, int64_t b0, bool force_crystal, SlabGenState& st) {
  if (b > b0) {
    xfer_p<PIPE_V, PIPE_MTE2, EVENT_ID0>();
    xfer_p<PIPE_S, PIPE_MTE2, EVENT_ID0>();
    gm_read_a(UBF(0), pos + b * st.N * 3, uint32_t(st.ni * 12));
    Alu62::rd(36u, box + b * 9, UBF(1536));
    sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  }
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  __ubuf__ uint32_t* off3 = UBU(186944);
  va_gath(UBU(1792), off3, uint32_t(reinterpret_cast<uint64_t>(UBF(0))), 8, st.rep_n);
  va_gath(UBU(2368), off3, uint32_t(reinterpret_cast<uint64_t>(UBF(4))), 8, st.rep_n);
  va_gath(UBU(2944), off3, uint32_t(reinterpret_cast<uint64_t>(UBF(8))), 8, st.rep_n);
  Alu62::sync_v();
  v3_abs(UBF(34048), UBF(1792), UBF(42304), UBF(2368), UBF(50560), UBF(2944), st.rep_n);
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  slaba_gen_analyze_box(st);
  slaba_gen_compute_frac_extents(st);
  st.has_ds_f = false;
  st.did_wrap = false;
  const bool want_wrap = (st.max_f > 1.5f && st.max_f < 8.0e6f);
  if (want_wrap || (st.need_half_guard && !st.is_diag)) { LatticeOps::invert_ds(st.L, st.inv_h, st.inv_l); }
  if (!want_wrap) {
    Alu62::mf();
    v3_scale(UBF(3520), UBF(1792), -1.0f, UBF(4096), UBF(2368), -1.0f, UBF(4672), UBF(2944), -1.0f, st.rep_n);
    v3_scale_b(UBF(6976), UBF(5248), -1.0f, UBF(7552), UBF(5824), -1.0f, UBF(8128), UBF(6400), -1.0f, st.rep_n);
  } else {
    slaba_gen_wrap_batch(st);
  }
  slaba_gen_set_tols(st, force_crystal);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABA_GEN_PREP_H_

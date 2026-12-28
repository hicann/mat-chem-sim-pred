/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_FAST1_H_
#define PBC_FIXEDK_SLABB_FAST1_H_

#include "pbc_fixedk_slabb_refine_v.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ static void slab_shift_pos(float ax0, float ay0, float az0, float aax, float aay, float aaz, uint64_t vm0,
                                      uint64_t vm1) {
  __ubuf__ float* ub_red = UBF(180288);
  v3_bias_b(UBF(58688), UBF(1792), -ax0, UBF(71040), UBF(2368), -ay0, UBF(83392), UBF(2944), -az0, 2);
  v3_abs_b(UBF(9280), UBF(58688), UBF(21632), UBF(71040), UBF(33984), UBF(83392), 2);
  Alu62::mn();
  Alu62::ms(vm0, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 0, UBF(9280), 1, 1, 1, 8);
  Alu62::ms(vm1, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 8, UBF(9280) + 64, 1, 1, 1, 8);
  Alu62::ms(vm0, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 16, UBF(21632), 1, 1, 1, 8);
  Alu62::ms(vm1, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 24, UBF(21632) + 64, 1, 1, 1, 8);
  Alu62::ms(vm0, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 32, UBF(33984), 1, 1, 1, 8);
  Alu62::ms(vm1, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 40, UBF(33984) + 64, 1, 1, 1, 8);
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  float spx = (ub_red[0] > ub_red[8]) ? ub_red[0] : ub_red[8];
  float spy = (ub_red[16] > ub_red[24]) ? ub_red[16] : ub_red[24];
  float spz = (ub_red[32] > ub_red[40]) ? ub_red[32] : ub_red[40];
  bool sh_any = false;
  if (aax > 32.0f && spx <= 0.5f * aax) {
    va_bias(UBF(1792), UBF(58688), 0.0f, 2);
    sh_any = true;
  }
  if (aay > 32.0f && spy <= 0.5f * aay) {
    va_bias(UBF(2368), UBF(71040), 0.0f, 2);
    sh_any = true;
  }
  if (aaz > 32.0f && spz <= 0.5f * aaz) {
    va_bias(UBF(2944), UBF(83392), 0.0f, 2);
    sh_any = true;
  }
  if (sh_any) { Alu62::sync_v(); }
}

struct SlabbFastCfg {
  __gm__ const float* pos;
  __gm__ const float* box;
  __gm__ int32_t* idx;
  __gm__ float* dist;
  __gm__ int32_t* num;
  uint64_t bnk;
  float r_cut;
  int32_t my_b;
  int32_t w_row_lo;
  int32_t w_row_hi;
  const float* L;
  bool is_diag;
  bool is_ltri;
  bool need_half;
  bool need_h0;
  bool need_h1;
  bool need_h2;
  uint32_t need_hmask;
  float max_f;
  float c0n2;
  float c1n2;
  float c2n2;
  bool did_wrap;
  bool has_ds_f;
  float d_err;
  float rc_hi_val;
  float rc_hi_f32;
  float rc_lo_f32;
  float tie_tol_f32;
  float hg_thresh;
};

__aicore__ __attribute__((always_inline)) inline void slabb_fast_brcb_frac(int32_t row_lo, int32_t n_rows,
                                                                           uint8_t rep_t) {
  __ubuf__ float* s_out_d = UBF(95808);
  const int32_t al_r = row_lo & ~7;
  const int32_t sh_r = row_lo & 7;
  const uint8_t brc_rep = uint8_t((sh_r + n_rows + 7) >> 3);
  const uint8_t nr8 = uint8_t(n_rows);
  va_brcb(ub_as<uint32_t>(s_out_d + 0), ub_as<uint32_t>(UBF(5248) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(s_out_d + 256), ub_as<uint32_t>(UBF(5824) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(s_out_d + 512), ub_as<uint32_t>(UBF(6400) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(s_out_d + 768), ub_as<uint32_t>(UBF(1792) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(s_out_d + 1024), ub_as<uint32_t>(UBF(2368) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(s_out_d + 1280), ub_as<uint32_t>(UBF(2944) + al_r), 1, 8, brc_rep);
  Alu62::sync_v();
  __ubuf__ float* qfx = s_out_d + 0 + sh_r * 8;
  __ubuf__ float* qfy = s_out_d + 256 + sh_r * 8;
  __ubuf__ float* qfz = s_out_d + 512 + sh_r * 8;
  va_sub_s(UBF(58688) + 0, qfx, UBF(5248) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(UBF(58688) + 64, qfx, UBF(5248) + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(UBF(71040) + 0, qfy, UBF(5824) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(UBF(71040) + 64, qfy, UBF(5824) + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(UBF(83392) + 0, qfz, UBF(6400) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(UBF(83392) + 64, qfz, UBF(6400) + 64, nr8, 1, 0, 1, 16, 1, 0);
  Alu62::sync_v();
  v3_rintf_b(UBF(9280), UBF(58688), UBF(21632), UBF(71040), UBF(33984), UBF(83392), rep_t);
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_half_axis_prep(const SlabbFastCfg& cfg, uint8_t rep_t,
                                                                                bool filt_nonh) {
  __ubuf__ float* v_dx = UBF(58688);
  __ubuf__ float* v_dy = UBF(71040);
  __ubuf__ float* v_dz = UBF(83392);
  if (cfg.need_h0 || filt_nonh) { Alu62::s3(rep_t, v_dx, UBF(9280), v_dx); }
  if (cfg.need_h1 || filt_nonh) { Alu62::s3(rep_t, v_dy, UBF(21632), v_dy); }
  if (cfg.need_h2 || filt_nonh) { Alu62::s3b(rep_t, v_dz, UBF(33984), v_dz); }
  if (cfg.need_h0) { va_abs(v_dx, v_dx, rep_t); } else if (filt_nonh) { Alu62::m3(rep_t, v_dx, v_dx, v_dx); }
  if (cfg.need_h1) { va_abs(v_dy, v_dy, rep_t); } else if (filt_nonh) { Alu62::m3(rep_t, v_dy, v_dy, v_dy); }
  if (cfg.need_h2) { va_abs(v_dz, v_dz, rep_t); } else if (filt_nonh) { Alu62::m3b(rep_t, v_dz, v_dz, v_dz); }
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_half_mask(const SlabbFastCfg& cfg, uint8_t rep_t) {
  const bool filt_nonh = (!cfg.is_diag && cfg.need_hmask != 7u);
  slabb_fast_half_axis_prep(cfg, rep_t, filt_nonh);
  __ubuf__ float* v_dx = UBF(58688);
  __ubuf__ float* v_dy = UBF(71040);
  __ubuf__ float* v_dz = UBF(83392);
  __ubuf__ float* v_maxh = cfg.need_h0 ? v_dx : nullptr;
  if (cfg.need_h1) {
    if (v_maxh == nullptr) { v_maxh = v_dy; } else { va_max_b(v_maxh, v_maxh, v_dy, rep_t); }
  }
  if (cfg.need_h2) {
    if (v_maxh == nullptr) { v_maxh = v_dz; } else { va_max_b(v_maxh, v_maxh, v_dz, rep_t); }
  }
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(uint64_t(176512));
  va_gt_b(ub_as<uint8_t>(ub_half), v_maxh, cfg.hg_thresh, rep_t);
  if (filt_nonh) {
    slab24_filter_clean(v_dx, v_dy, v_dz, ub_half, ub_at<uint64_t>(uint64_t(176000)), rep_t, cfg.need_hmask,
                        cfg.rc_hi_f32, cfg.c0n2, cfg.c1n2, cfg.c2n2);
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_d2_ltri(const float* L, uint8_t rep_t) {
  __ubuf__ float* v_dx = UBF(58688);
  __ubuf__ float* v_dy = UBF(71040);
  __ubuf__ float* v_dz = UBF(83392);
  __ubuf__ float* v_d2 = UBF(46336);
  if (L[0] != 0.0f) { va_axpy(v_dx, UBF(9280), -L[0], rep_t); }
  if (L[4] != 0.0f) { va_axpy(v_dy, UBF(21632), -L[4], rep_t); }
  if (L[8] != 0.0f) { va_axpy(v_dz, UBF(33984), -L[8], rep_t); }
  Alu62::sync_v();
  if (L[3] != 0.0f) { va_axpy(v_dx, UBF(21632), -L[3], rep_t); }
  if (L[7] != 0.0f) { va_axpy(v_dy, UBF(33984), -L[7], rep_t); }
  Alu62::m3b(rep_t, v_dz, v_dz, v_d2);
  if (L[6] != 0.0f) { va_axpy(v_dx, UBF(33984), -L[6], rep_t); }
  Alu62::f3b(rep_t, v_dy, v_dy, v_d2);
  Alu62::f3b(rep_t, v_dx, v_dx, v_d2);
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_d2_gen(const float* L, uint8_t rep_t) {
  __ubuf__ float* v_dx = UBF(58688);
  __ubuf__ float* v_dy = UBF(71040);
  __ubuf__ float* v_dz = UBF(83392);
  __ubuf__ float* v_d2 = UBF(46336);
  if (L[0] != 0.0f) { va_axpy(v_dx, UBF(9280), -L[0], rep_t); }
  if (L[1] != 0.0f) { va_axpy(v_dy, UBF(9280), -L[1], rep_t); }
  if (L[2] != 0.0f) { va_axpy(v_dz, UBF(9280), -L[2], rep_t); }
  Alu62::sync_v();
  if (L[3] != 0.0f) { va_axpy(v_dx, UBF(21632), -L[3], rep_t); }
  if (L[4] != 0.0f) { va_axpy(v_dy, UBF(21632), -L[4], rep_t); }
  if (L[5] != 0.0f) { va_axpy(v_dz, UBF(21632), -L[5], rep_t); }
  Alu62::sync_v();
  if (L[6] != 0.0f) { va_axpy(v_dx, UBF(33984), -L[6], rep_t); }
  if (L[7] != 0.0f) { va_axpy(v_dy, UBF(33984), -L[7], rep_t); }
  if (L[8] != 0.0f) { va_axpy(v_dz, UBF(33984), -L[8], rep_t); }
  Alu62::sync_v();
  Alu62::m3b(rep_t, v_dx, v_dx, v_d2);
  Alu62::f3b(rep_t, v_dy, v_dy, v_d2);
  Alu62::f3b(rep_t, v_dz, v_dz, v_d2);
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_cart_d2(const SlabbFastCfg& cfg, int32_t row_lo,
                                                                         int32_t n_rows, uint8_t rep_t) {
  __ubuf__ float* v_dx = UBF(58688);
  __ubuf__ float* v_dy = UBF(71040);
  __ubuf__ float* v_dz = UBF(83392);
  __ubuf__ float* v_d2 = UBF(46336);
  const int32_t sh_r = row_lo & 7;
  const uint8_t nr8 = uint8_t(n_rows);
  __ubuf__ float* qpx = UBF(95808) + 768 + sh_r * 8;
  __ubuf__ float* qpy = UBF(95808) + 1024 + sh_r * 8;
  __ubuf__ float* qpz = UBF(95808) + 1280 + sh_r * 8;
  va_sub_s(v_dx + 0, qpx, UBF(1792) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dx + 64, qpx, UBF(1792) + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dy + 0, qpy, UBF(2368) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dy + 64, qpy, UBF(2368) + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dz + 0, qpz, UBF(2944) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(v_dz + 64, qpz, UBF(2944) + 64, nr8, 1, 0, 1, 16, 1, 0);
  Alu62::sync_v();
  if (cfg.is_diag) {
    v3_axpy_b(v_dx, UBF(9280), -cfg.L[0], v_dy, UBF(21632), -cfg.L[4], v_dz, UBF(33984), -cfg.L[8], rep_t);
    Alu62::m3b(rep_t, v_dx, v_dx, v_d2);
    Alu62::f3b(rep_t, v_dy, v_dy, v_d2);
    Alu62::f3b(rep_t, v_dz, v_dz, v_d2);
  } else if (cfg.is_ltri) {
    slabb_fast_d2_ltri(cfg.L, rep_t);
  } else {
    slabb_fast_d2_gen(cfg.L, rep_t);
  }
  va_lt(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(176000))), v_d2, cfg.rc_hi_f32, rep_t);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline int32_t slabb_fast_scan_masks(SlabbFastCfg& cfg, int32_t row_lo,
                                                                               int32_t n_rows, uint64_t vm0,
                                                                               uint64_t vm1, int32_t* sp_cnt) {
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(176000));
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(uint64_t(176512));
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  int32_t max_c = 0;
  uint64_t any_half = 0ULL;
  for (int32_t t = 0; t < n_rows; ++t) {
    const int32_t ii = row_lo + t;
    uint64_t m0 = ub_mask[2 * t] & vm0;
    uint64_t m1 = ub_mask[2 * t + 1] & vm1;
    if (ii < 64) { m0 &= ~(1ULL << ii); } else { m1 &= ~(1ULL << (ii - 64)); }
    ub_am[t * 4 + 0] = m0;
    ub_am[t * 4 + 1] = m1;
    int32_t c = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
    sp_cnt[t] = c;
    if (c > max_c) { max_c = c; }
    if (cfg.need_half) {
      uint64_t hm0 = ub_half[2 * t] & vm0;
      uint64_t hm1 = ub_half[2 * t + 1] & vm1;
      if (cfg.is_diag) {
        hm0 &= m0;
        hm1 &= m1;
      }
      if (ii < 64) { hm0 &= ~(1ULL << ii); } else { hm1 &= ~(1ULL << (ii - 64)); }
      any_half |= (hm0 | hm1);
    }
  }
  if (cfg.need_half && any_half != 0ULL) {
    cfg.has_ds_f = slab24_half_scalar(row_lo, n_rows, vm1, cfg.has_ds_f, cfg.did_wrap, cfg.is_diag, cfg.need_hmask,
                                      cfg.hg_thresh, cfg.L, cfg.rc_hi_f32, sp_cnt);
    max_c = 0;
    for (int32_t t = 0; t < n_rows; ++t) {
      if (sp_cnt[t] > max_c) { max_c = sp_cnt[t]; }
    }
  }
  return max_c;
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_FAST1_H_

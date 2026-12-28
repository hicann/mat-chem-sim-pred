/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_FAST_H_
#define PBC_FIXEDK_SLABB_FAST_H_

#include "pbc_fixedk_slabb_fast1.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slabb_fast_emit_zero(const SlabbFastCfg& cfg, int64_t b,
                                                                           int64_t N, int32_t row_lo, int32_t n_rows) {
  __ubuf__ int32_t* out_num = UBI(178816);
  for (int32_t t = 0; t < n_rows; ++t) { out_num[t] = 0; }
  Alu62::mf();
  va_dup(UBI(120640), int32_t(-1), uint8_t(n_rows));
  va_dup(ub_as<uint32_t>(UBF(126848)), 0x7F800000u, uint8_t(n_rows));
  xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>();
  const int64_t goff = (b * N + row_lo) * 64;
  const uint16_t oblks = uint16_t((n_rows * 64) >> 3);
  gm_st_blk(cfg.idx + goff, UBI(120640), 0, 1, oblks, 0, 0);
  gm_st_blk(cfg.dist + goff, UBF(126848), 0, 1, oblks, 0, 0);
  gm_write_a(cfg.num + b * N + row_lo, out_num, uint32_t(n_rows * 4));
  if (row_lo + 24 < cfg.w_row_hi) { pipe_barrier(PIPE_ALL); }
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_sparse_sort(int32_t Ni, int32_t n_rows, int32_t padS,
                                                                             const int32_t* sp_cnt, uint8_t rep_s,
                                                                             uint8_t b_rep) {
  __ubuf__ float* s_sc = UBF(58688);
  __ubuf__ uint32_t* s_ji = UBU(64896);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(178048));
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  Alu62::dp(rep_s, 1e38f, s_sc);
  va_dup(ub_as<int32_t>(s_ji), int32_t(-1), rep_s);
  if (padS == 32) {
    va_dup(UBI(120640), int32_t(-1), uint8_t(n_rows));
    va_dup(ub_as<uint32_t>(UBF(126848)), 0x7F800000u, uint8_t(n_rows));
  }
  Alu62::sync_v();
  Alu62::mc();
  m_set(0ULL, uint64_t(Ni));
  for (int32_t t = 0; t < n_rows; ++t) {
    if (sp_cnt[t] > 0) {
      __ubuf__ uint32_t* mk = ub_as<uint32_t>(ub_am + t * 4);
      va_red(ub_as<uint32_t>(s_sc + t * padS), ub_as<uint32_t>(UBF(46336) + t * 128), mk, 1, 1, 0, 8, 8);
      va_red(s_ji + t * padS, UBU(8704), mk, 1, 1, 0, 8, 8);
    }
  }
  Alu62::sync_v();
  Alu62::mf();
  va_scale_b(s_sc, s_sc, -1.0f, rep_s);
  slabb_sort_merge_unpack(n_rows, padS, b_rep, s_ji);
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_flag_masks_v(const SlabbFastCfg& cfg, int32_t n_rows,
                                                                              int32_t padS, uint8_t rep_s) {
  __ubuf__ float* s_sc = UBF(58688);
  __ubuf__ float* s_out_d = UBF(95808);
  __ubuf__ uint32_t* s_out_j = UBU(102016);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(177024));
  va_abs(s_out_d, s_sc, rep_s);
  va_gt_b(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_s);
  va_sqrt_b(s_out_d, s_out_d, rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * padS));
  va_red(ub_as<uint32_t>(UBF(108224)), ub_as<uint32_t>(s_out_d), UBU(187136), 1, 1, 0, 8, 8);
  Alu62::mf();
  va_ge_b(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(176512))), s_out_d, cfg.rc_lo_f32, rep_s);
  Alu62::s3(rep_s, UBF(108224), s_out_d, UBF(114432));
  m_cmp(UBF(179072));
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(UBF(179584));
  va_sel_s(ub_as<float>(s_out_j), ub_as<float>(s_out_j), ub_as<uint8_t>(ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_lt(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(177536))), UBF(114432), cfg.tie_tol_f32, rep_s);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline int32_t slabb_fast_scan_flags(const SlabbFastCfg& cfg, int32_t n_rows,
                                                                               int32_t padS, const int32_t* sp_cnt,
                                                                               uint8_t rep_s, uint64_t* flg0) {
  slabb_fast_flag_masks_v(cfg, n_rows, padS, rep_s);
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(uint64_t(176512));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(177536));
  int32_t tot_flagged = 0;
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t c = sp_cnt[t];
    uint64_t f0 = 0ULL;
    if (c > 0) {
      uint64_t cm0 = (c >= 64) ? ~0ULL : ((1ULL << c) - 1ULL);
      uint64_t b0m = 0ULL;
      uint64_t t0m = 0ULL;
      if (padS == 32) {
        int32_t sh = (t & 1) * 32;
        b0m = (ub_half[t >> 1] >> sh) & cm0;
        if (c > 1) { t0m = (ub_tmask[t >> 1] >> sh) & ((1ULL << (c - 1)) - 1ULL); }
      } else {
        b0m = ub_half[t] & cm0;
        if (c > 1) {
          int32_t nc = c - 1;
          t0m = ub_tmask[t] & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
        }
      }
      f0 = (b0m | t0m | (t0m << 1)) & cm0;
    }
    flg0[t] = f0;
    tot_flagged += int32_t(popcnt64(f0));
  }
  return tot_flagged;
}

__aicore__ __attribute__((always_inline)) inline bool slabb_fast_run_refine(const SlabbFastCfg& cfg, int32_t row_lo,
                                                                            int32_t n_rows, int32_t padS,
                                                                            const int32_t* sp_cnt,
                                                                            const uint64_t* flg0,
                                                                            int32_t tot_flagged) {
  if (tot_flagged == 0) {
    __ubuf__ int32_t* out_num = UBI(178816);
    for (int32_t t = 0; t < n_rows; ++t) { out_num[t] = sp_cnt[t]; }
    return false;
  }
  F64Pair rc2_p = fp_two_sqr(cfg.r_cut);
  if (tot_flagged <= 12) {
    slab24_refine_s(flg0, sp_cnt, row_lo, n_rows, padS, cfg.did_wrap, cfg.L, rc2_p.h, rc2_p.l);
    return true;
  }
  bool fast_col_exact = cfg.is_diag;
  if (cfg.is_ltri) {
    fast_col_exact = true;
    const float* L = cfg.L;
    float lv[6] = {L[0], L[3], L[4], L[6], L[7], L[8]};
    for (int t = 0; t < 6; ++t) {
      float a = (lv[t] < 0.0f) ? -lv[t] : lv[t];
      if (a != 0.0f && (a > 65536.0f || (a * 16.0f) != fp_rint(a * 16.0f))) { fast_col_exact = false; }
    }
  }
  slab24_refine_v(flg0, sp_cnt, row_lo, n_rows, padS, cfg.did_wrap, fast_col_exact, cfg.L, rc2_p.h, rc2_p.l,
                  cfg.max_f);
  return true;
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_store(const SlabbFastCfg& cfg, int64_t b, int64_t N,
                                                                       int32_t row_lo, int32_t n_rows, int32_t padS,
                                                                       bool refined) {
  const int64_t goff = (b * N + row_lo) * 64;
  const uint32_t obytes = uint32_t(n_rows * 64 * 4);
  const uint16_t oblks = uint16_t(obytes >> 5);
  __gm__ int32_t* g_idx = cfg.idx + goff;
  __gm__ float* g_dst = cfg.dist + goff;
  const bool al32 = (((reinterpret_cast<uint64_t>(g_idx) | reinterpret_cast<uint64_t>(g_dst)) & 31ULL) == 0ULL);
  if (padS == 64) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    if (al32) {
      gm_st_blk(g_idx, ub_as<int32_t>(UBU(102016)), 0, 1, oblks, 0, 0);
      gm_st_blk(g_dst, UBF(95808), 0, 1, oblks, 0, 0);
    } else {
      gm_write_a(g_idx, ub_as<int32_t>(UBU(102016)), obytes);
      Alu62::wr(obytes, UBF(95808), g_dst);
    }
  } else {
    if (refined) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_or_s(ub_as<uint16_t>(UBI(120640)), ub_as<uint16_t>(UBU(102016)), ub_as<uint16_t>(UBU(102016)), uint8_t(n_rows),
            1, 1, 1, 8, 4, 4);
    va_or_s(ub_as<uint16_t>(UBF(126848)), ub_as<uint16_t>(UBF(95808)), ub_as<uint16_t>(UBF(95808)), uint8_t(n_rows), 1,
            1, 1, 8, 4, 4);
    Alu62::mf();
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>();
    if (al32) {
      gm_st_blk(g_idx, UBI(120640), 0, 1, oblks, 0, 0);
      gm_st_blk(g_dst, UBF(126848), 0, 1, oblks, 0, 0);
    } else {
      Alu62::wr(obytes, UBI(120640), g_idx);
      Alu62::wr(obytes, UBF(126848), g_dst);
    }
  }
  gm_write_a(cfg.num + b * N + row_lo, UBI(178816), uint32_t(n_rows * 4));
  if (row_lo + 24 < cfg.w_row_hi) { pipe_barrier(PIPE_ALL); }
}

__aicore__ __attribute__((always_inline)) inline void slabb_fast_run_rows(SlabbFastCfg& cfg, int64_t b, int64_t N,
                                                                          int32_t Ni, uint64_t vm0, uint64_t vm1) {
  for (int32_t row_lo = cfg.w_row_lo; row_lo < cfg.w_row_hi; row_lo += 24) {
    const int32_t n_rows = ((cfg.w_row_hi - row_lo) > 24) ? 24 : (cfg.w_row_hi - row_lo);
    Alu62::mf();
    if (row_lo > cfg.w_row_lo) {
      v3_dup(ub_as<uint32_t>(UBF(179072)), 0x7F800000u, UBF(179328), -1e38f, UBI(179584), int32_t(-1), 1);
    }
    const uint8_t rep_t = uint8_t(n_rows * 2);
    slabb_fast_brcb_frac(row_lo, n_rows, rep_t);
    if (cfg.need_half) { slabb_fast_half_mask(cfg, rep_t); }
    slabb_fast_cart_d2(cfg, row_lo, n_rows, rep_t);
    int32_t sp_cnt[24];
    int32_t max_c = slabb_fast_scan_masks(cfg, row_lo, n_rows, vm0, vm1, sp_cnt);
    if (max_c == 0) {
      slabb_fast_emit_zero(cfg, b, N, row_lo, n_rows);
      continue;
    }
    const int32_t pad_s = (max_c <= 32) ? 32 : 64;
    const uint8_t rep_s = uint8_t((n_rows * pad_s + 63) >> 6);
    const uint8_t b_rep = uint8_t(n_rows * (pad_s >> 5));
    if (max_c <= 64) {
      slabb_fast_sparse_sort(Ni, n_rows, pad_s, sp_cnt, rep_s, b_rep);
    } else {
      if (!slab24_dense_sort(Ni, row_lo, n_rows, sp_cnt, cfg.rc_hi_val, cfg.rc_lo_f32, cfg.tie_tol_f32, cfg.d_err,
                             cfg.did_wrap, cfg.L, cfg.r_cut)) {
        slab_general_exec(cfg.pos, cfg.box, cfg.idx, cfg.dist, cfg.num, cfg.bnk, cfg.r_cut, false, cfg.my_b, row_lo,
                          cfg.w_row_hi);
        break;
      }
      Alu62::mf();
    }
    uint64_t flg0[24];
    int32_t tot_flagged = slabb_fast_scan_flags(cfg, n_rows, pad_s, sp_cnt, rep_s, flg0);
    bool refined = slabb_fast_run_refine(cfg, row_lo, n_rows, pad_s, sp_cnt, flg0, tot_flagged);
    slabb_fast_store(cfg, b, N, row_lo, n_rows, pad_s, refined);
  }
}

__aicore__ __attribute__((always_inline)) inline bool slabb_fast_fill_bounds(SlabbFastCfg& cfg, float max_L,
                                                                             float max_p, float max_cn2) {
  const float eps_f = 1.1920929e-7f;
  const float d_err = (cfg.did_wrap ? 4.0f : 2.5f) * eps_f * (max_p + (2.0f * cfg.max_f + 1.0f) * max_L + cfg.r_cut);
  const float rc_scale = (cfg.r_cut > 1.0f) ? cfg.r_cut : 1.0f;
  if (!(d_err < 5.0e-5f * rc_scale)) { return false; }
  float tie_tol = (cfg.did_wrap || cfg.max_f <= 1.5f) ? (0.25f * d_err) : (4.0f * d_err);
  if (tie_tol < 4.5e-6f) { tie_tol = 4.5e-6f; }
  float hg_m = cfg.has_ds_f ? 4.0e-6f : (16.0f * eps_f * (cfg.max_f + 1.0f) * (1.0f + max_p * max_cn2));
  if (!cfg.has_ds_f && hg_m < 1.0e-5f) { hg_m = 1.0e-5f; }
  if (hg_m > 2.0e-3f) { hg_m = 2.0e-3f; }
  cfg.d_err = d_err;
  cfg.rc_hi_val = cfg.r_cut + 2.0f * d_err;
  cfg.rc_hi_f32 = cfg.rc_hi_val * cfg.rc_hi_val;
  cfg.rc_lo_f32 = (cfg.r_cut > 2.0f * d_err) ? (cfg.r_cut - 2.0f * d_err) : 0.0f;
  cfg.tie_tol_f32 = tie_tol;
  cfg.hg_thresh = 0.5f - hg_m;
  return true;
}

__aicore__ static void slab24_fast_exec(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
                                        __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, float r_cut,
                                        int32_t my_b, int32_t w_row_lo, int32_t w_row_hi, const float* L,
                                        float* inv_L, bool is_diag, bool is_ltri, bool lean_density_ok,
                                        bool tried_lean, bool need_half, bool need_h0, bool need_h1, bool need_h2,
                                        uint32_t need_hmask, float max_L, float max_f, float max_p, float c0n2,
                                        float c1n2, float c2n2, float max_cn2) {
  const int64_t N = int64_t((bnk >> 16) & 0xFFFFULL);
  const int32_t Ni = int32_t(N);
  const uint64_t vm0 = (Ni >= 64) ? ~0ULL : ((1ULL << Ni) - 1ULL);
  const uint64_t vm1 = (Ni <= 64) ? 0ULL : ((Ni >= 128) ? ~0ULL : ((1ULL << (Ni - 64)) - 1ULL));
  Alu62::mf();
  v3_dup_b(ub_as<uint32_t>(UBF(179072)), 0x7F800000u, UBF(179328), -1e38f, UBI(179584), int32_t(-1), 1);
  SlabbFastCfg cfg = {pos,      box,      idx,      dist,      num,      bnk,     r_cut,  my_b,    w_row_lo, w_row_hi,
                      L,        is_diag,  is_ltri,  need_half, need_h0,  need_h1, need_h2, need_hmask, max_f, c0n2,
                      c1n2,     c2n2,     false,    false,     0.0f,     0.0f,    0.0f,   0.0f,    0.0f,     0.0f};
  if (max_f > 4.0f && max_f < 8.0e6f) {
    cfg.has_ds_f = slab24_wrap_pos(L, inv_L, max_f);
    cfg.did_wrap = true;
    cfg.max_f = 0.55f;
    max_p = 1.6f * max_L;
    if (!tried_lean && lean_density_ok && (is_ltri || is_diag) && !need_half) {
      if (slab_lean_crystal_path(pos, box, idx, dist, num, bnk, r_cut, true, 1.0f, 100.0f, false, 0.499f, my_b,
                                 w_row_lo, w_row_hi)) {
        return;
      }
      Alu62::mf();
      v3_dup(ub_as<uint32_t>(UBF(179072)), 0x7F800000u, UBF(179328), -1e38f, UBI(179584), int32_t(-1), 1);
    }
  }
  if (!slabb_fast_fill_bounds(cfg, max_L, max_p, max_cn2)) {
    slab_general_exec(pos, box, idx, dist, num, bnk, r_cut, true, my_b, w_row_lo, w_row_hi);
    return;
  }
  slabb_fast_run_rows(cfg, int64_t(my_b), N, Ni, vm0, vm1);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_FAST_H_

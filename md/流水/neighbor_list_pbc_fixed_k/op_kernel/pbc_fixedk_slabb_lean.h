/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_LEAN_H_
#define PBC_FIXEDK_SLABB_LEAN_H_

#include "pbc_fixedk_slabb_flat.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slabb_lean_d2_eval(const float* L, bool is_ltri_l, float rc_thr,
                                                                         uint8_t rep_t) {
  __ubuf__ float* lc_v_dx = UBF(74112);
  __ubuf__ float* lc_v_dy = UBF(86464);
  __ubuf__ float* lc_v_dz = UBF(98816);
  __ubuf__ float* lc_v_t0 = UBF(118464);
  __ubuf__ float* lc_v_t1 = UBF(130816);
  __ubuf__ float* lc_v_t2 = UBF(143168);
  __ubuf__ uint8_t* lc_mask = ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(111168)));
  if (!is_ltri_l) {
    slab_lean_skew_d2(L, rep_t);
    v3_mul_b(lc_v_t0, lc_v_t0, lc_v_t0, lc_v_t1, lc_v_t1, lc_v_t1, lc_v_t2, lc_v_t2, lc_v_t2, rep_t);
    Alu62::a3b(rep_t, lc_v_t0, lc_v_t1, lc_v_t0);
    Alu62::a3b(rep_t, lc_v_t0, lc_v_t2, lc_v_t0);
    va_lt(lc_mask, lc_v_t0, rc_thr, rep_t);
  } else {
    v3_scale_b(lc_v_t0, lc_v_dx, L[0], lc_v_t1, lc_v_dy, L[4], lc_v_t2, lc_v_dz, L[8], rep_t);
    if (L[3] != 0.0f) { va_axpy(lc_v_t0, lc_v_dy, L[3], rep_t); }
    if (L[7] != 0.0f) { va_axpy(lc_v_t1, lc_v_dz, L[7], rep_t); }
    Alu62::m3b(rep_t, lc_v_t2, lc_v_t2, lc_v_t2);
    if (L[6] != 0.0f) { va_axpy(lc_v_t0, lc_v_dz, L[6], rep_t); }
    Alu62::f3b(rep_t, lc_v_t1, lc_v_t1, lc_v_t2);
    Alu62::f3b(rep_t, lc_v_t0, lc_v_t0, lc_v_t2);
    va_lt(lc_mask, lc_v_t2, rc_thr, rep_t);
  }
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_frac_d2(int32_t row_lo, int32_t n_rows, const float* L,
                                                                         bool is_ltri_l, float rc_thr) {
  __ubuf__ float* lc_v_dx = UBF(74112);
  __ubuf__ float* lc_v_dy = UBF(86464);
  __ubuf__ float* lc_v_dz = UBF(98816);
  __ubuf__ float* lc_v_t0 = UBF(118464);
  const uint8_t rep_t = uint8_t(n_rows * 2);
  const int32_t al_r = row_lo & ~7;
  const int32_t sh_r = row_lo & 7;
  const uint8_t brc_rep = uint8_t((sh_r + n_rows + 7) >> 3);
  const uint8_t nr8 = uint8_t(n_rows);
  va_brcb(ub_as<uint32_t>(lc_v_t0 + 0), ub_as<uint32_t>(UBF(5248) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(lc_v_t0 + 256), ub_as<uint32_t>(UBF(5824) + al_r), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(lc_v_t0 + 512), ub_as<uint32_t>(UBF(6400) + al_r), 1, 8, brc_rep);
  Alu62::sync_v();
  __ubuf__ float* qx_s = lc_v_t0 + 0 + sh_r * 8;
  __ubuf__ float* qy_s = lc_v_t0 + 256 + sh_r * 8;
  __ubuf__ float* qz_s = lc_v_t0 + 512 + sh_r * 8;
  va_sub_s(lc_v_dx + 0, qx_s, UBF(5248) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(lc_v_dx + 64, qx_s, UBF(5248) + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(lc_v_dy + 0, qy_s, UBF(5824) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(lc_v_dy + 64, qy_s, UBF(5824) + 64, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(lc_v_dz + 0, qz_s, UBF(6400) + 0, nr8, 1, 0, 1, 16, 1, 0);
  va_sub_s(lc_v_dz + 64, qz_s, UBF(6400) + 64, nr8, 1, 0, 1, 16, 1, 0);
  Alu62::sync_v();
  v3_rintf_b(UBF(9280), lc_v_dx, UBF(21632), lc_v_dy, UBF(33984), lc_v_dz, rep_t);
  v3_sub_b(lc_v_dx, lc_v_dx, UBF(9280), lc_v_dy, lc_v_dy, UBF(21632), lc_v_dz, lc_v_dz, UBF(33984), rep_t);
  slabb_lean_d2_eval(L, is_ltri_l, rc_thr, rep_t);
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_prep_idx(int32_t row_lo, int32_t n_rows) {
  const int32_t al_r2 = row_lo & ~7;
  const int32_t sh_r2 = row_lo & 7;
  const uint8_t brc_rep2 = uint8_t((sh_r2 + n_rows + 7) >> 3);
  const uint8_t nr8 = uint8_t(n_rows);
  va_brcb(ub_as<uint32_t>(UBF(130816)), UBU(3520) + al_r2, 1, 8, brc_rep2);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_or_s(ub_as<uint16_t>(UBF(74112) + 0), ub_as<uint16_t>(UBU(8704) + 0), ub_as<uint16_t>(UBU(8704) + 0), nr8, 1, 1, 1,
          16, 0, 0);
  va_or_s(ub_as<uint16_t>(UBF(74112) + 64), ub_as<uint16_t>(UBU(8704) + 64), ub_as<uint16_t>(UBU(8704) + 64), nr8, 1, 1,
          1, 16, 0, 0);
  Alu62::sync_v();
  __ubuf__ uint16_t* qi4 = ub_as<uint16_t>(UBF(130816) + sh_r2 * 8);
  va_or_s(ub_as<uint16_t>(UBF(86464) + 0), qi4, qi4, nr8, 1, 0, 0, 16, 1, 1);
  va_or_s(ub_as<uint16_t>(UBF(86464) + 64), qi4, qi4, nr8, 1, 0, 0, 16, 1, 1);
  Alu62::mf();
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline uint32_t slabb_lean_row_mask(int32_t row_lo, int32_t t, uint64_t vm0,
                                                                              uint64_t vm1, int32_t& max_c,
                                                                              int32_t& tot_c, int32_t* sp_cnt) {
  __ubuf__ uint64_t* lc_ub_mask = ub_at<uint64_t>(uint64_t(111168));
  __ubuf__ uint64_t* lc_flat_m = ub_at<uint64_t>(uint64_t(4032));
  const int32_t ii = row_lo + t;
  uint64_t m0 = lc_ub_mask[2 * t] & vm0;
  uint64_t m1 = lc_ub_mask[2 * t + 1] & vm1;
  if (ii < 64) { m0 &= ~(1ULL << ii); } else { m1 &= ~(1ULL << (ii - 64)); }
  int32_t c = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
  if (c > max_c) { max_c = c; }
  sp_cnt[t] = c;
  lc_flat_m[2 * t + 0] = m0;
  lc_flat_m[2 * t + 1] = m1;
  tot_c += c;
  return (c >= 32) ? 0xFFFFFFFFu : ((c > 0) ? ((1u << c) - 1u) : 0u);
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_scan_masks(int32_t row_lo, int32_t n_rows,
                                                                            uint64_t vm0, uint64_t vm1, int32_t& max_c,
                                                                            int32_t& tot_c, int32_t* sp_cnt) {
  __ubuf__ uint64_t* lc_roff64 = ub_at<uint64_t>(uint64_t(4544));
  __ubuf__ uint64_t* lc_rmask64 = ub_at<uint64_t>(uint64_t(4672));
  max_c = 0;
  tot_c = 0;
  for (int32_t t = 0; t < n_rows; t += 2) {
    uint32_t ro0 = uint32_t(tot_c << 2);
    uint32_t rm0 = slabb_lean_row_mask(row_lo, t, vm0, vm1, max_c, tot_c, sp_cnt);
    uint32_t ro1 = uint32_t(tot_c << 2);
    uint32_t rm1 = (t + 1 < n_rows) ? slabb_lean_row_mask(row_lo, t + 1, vm0, vm1, max_c, tot_c, sp_cnt) : 0u;
    lc_roff64[t >> 1] = uint64_t(ro0) | (uint64_t(ro1) << 32);
    lc_rmask64[t >> 1] = uint64_t(rm0) | (uint64_t(rm1) << 32);
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_emit_zero(__gm__ int32_t* idx, __gm__ float* dist,
                                                                           __gm__ int32_t* num, int64_t b, int64_t N,
                                                                           int64_t K, int32_t row_lo, int32_t w_row_lo,
                                                                           int32_t w_row_hi, int32_t n_rows) {
  __ubuf__ int32_t* lc_out_num = UBI(184512);
  for (int32_t t = 0; t < n_rows; ++t) { lc_out_num[t] = 0; }
  if (row_lo > w_row_lo) {
    Alu62::mf();
    va_dup(UBI(159936), int32_t(-1), uint8_t(n_rows));
    va_dup(ub_as<uint32_t>(UBF(172224)), 0x7F800000u, uint8_t(n_rows));
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  const int64_t goff = (b * N + row_lo) * K;
  const uint16_t oblks = uint16_t((n_rows * int32_t(K) * 4) >> 5);
  gm_st_blk(idx + goff, UBI(159936), 0, 1, oblks, 0, 0);
  gm_st_blk(dist + goff, UBF(172224), 0, 1, oblks, 0, 0);
  gm_write_a(num + b * N + row_lo, lc_out_num, uint32_t(n_rows * 4));
  if (row_lo + 24 < w_row_hi) { pipe_barrier(PIPE_ALL); }
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_gather_eft32(int32_t n_rows, int32_t tot_c,
                                                                              const float* L, bool is_diag,
                                                                              bool is_ltri_l, bool fast_col,
                                                                              bool exact_prod, float rc2_h,
                                                                              float rc2_l, uint8_t rke) {
  __ubuf__ uint32_t* lc_b_ji = UBU(69888);
  __ubuf__ uint32_t* lc_b_joff = UBU(72000);
  __ubuf__ uint32_t* lc_flat_m = UBU(4032);
  (void)tot_c;
  const int32_t tail_o = int32_t(rke - 1u) * 64;
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  v3_dup(UBF(63552) + tail_o, 0.0f, UBF(65664) + tail_o, 0.0f, UBF(67776) + tail_o, 0.0f, 1);
  va_dup(ub_as<int32_t>(lc_b_ji + tail_o), int32_t(0), 1);
  va_dup_b(ub_as<int32_t>(lc_b_joff + tail_o), int32_t(0), 1);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * 128));
  va_red(ub_as<uint32_t>(UBF(63552)), ub_as<uint32_t>(UBF(9280)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(65664)), ub_as<uint32_t>(UBF(21632)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(67776)), ub_as<uint32_t>(UBF(33984)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(lc_b_ji, ub_as<uint32_t>(UBF(74112)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(lc_b_joff, ub_as<uint32_t>(UBF(86464)), lc_flat_m, 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  va_gath(ub_as<uint32_t>(UBF(50880)), lc_b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(52992)), lc_b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(55104)), lc_b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, rke);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_shl(ub_as<uint16_t>(lc_b_joff), ub_as<uint16_t>(lc_b_ji), uint16_t(2), rke);
  Alu62::mf();
  Alu62::sync_v();
  va_gath(ub_as<uint32_t>(UBF(57216)), lc_b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(59328)), lc_b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(61440)), lc_b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, rke);
  Alu62::sync_v();
  slab_eft_ltri_core(L, is_diag, is_ltri_l, fast_col, exact_prod, rc2_h, rc2_l, rke);
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_pack_sort32(int32_t n_rows, uint8_t rke,
                                                                             uint8_t rep_s) {
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* lc_b_ji = UBU(69888);
  __ubuf__ uint32_t* ub_ro_brc = ub_as<uint32_t>(UBF(143296));
  __ubuf__ uint32_t* ub_uoff = ub_as<uint32_t>(UBF(126784));
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  Alu62::mf();
  Alu62::sc(rke, -1.0f, ws_eft, ws_eft);
  const uint8_t brc_ro = uint8_t((n_rows + 7) >> 3);
  va_brcb(ub_ro_brc, UBU(4544), 1, 8, brc_ro);
  Alu62::sync_v();
  m_cmp(UBF(195264));
  va_sel_s(ws_eft, ws_eft, ub_as<uint8_t>(lc_ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(UBF(195392));
  va_sel_s(ub_as<float>(lc_b_ji), ub_as<float>(lc_b_ji), ub_as<uint8_t>(lc_ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  Alu62::mn();
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_add_s(ub_as<int32_t>(ub_uoff), ub_as<int32_t>(ub_ro_brc), ub_as<int32_t>(UBU(3520)), uint8_t(n_rows), 1, 0, 1, 4,
           1, 0);
  Alu62::mf();
  Alu62::sync_v();
  m_cmp(UBF(4800));
  va_sel_s(ub_as<float>(ub_uoff), ub_as<float>(ub_uoff), ub_as<uint8_t>(UBU(4672)), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::mn();
  Alu62::ms(1ULL, 0ULL);
  Alu62::dp(1, -1e38f, ws_eft + 384);
  va_dup(ub_as<int32_t>(lc_b_ji + 384), int32_t(-1), 1);
  Alu62::mf();
  Alu62::sync_v();
  va_gath(ub_as<uint32_t>(UBF(118464)), ub_uoff, uint32_t(reinterpret_cast<uint64_t>(ws_eft)), 8, rep_s);
  va_gath(UBU(122624), ub_uoff, uint32_t(reinterpret_cast<uint64_t>(lc_b_ji)), 8, rep_s);
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_sort_store_d(__gm__ float* dist, int64_t goff,
                                                                              int32_t n_rows, int32_t Ki, uint8_t rep_s,
                                                                              uint32_t obytes) {
  __ubuf__ float* lc_s_sc = UBF(118464);
  __ubuf__ float* lc_s_buf_a = UBF(126784);
  __ubuf__ float* lc_s_out_d = UBF(143296);
  __ubuf__ uint32_t* lc_s_out_j = UBU(147456);
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  Alu62::sync_v();
  va_sort(lc_s_buf_a, lc_s_sc, UBU(122624), uint8_t(n_rows));
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(lc_s_buf_a);
  va_red(ub_as<uint32_t>(lc_s_sc), p32, p32, uint8_t(n_rows), 1, 1, 8, 0);
  va_red(lc_s_out_j, p32, p32, uint8_t(n_rows), 1, 2, 8, 0);
  Alu62::sync_v();
  va_abs(lc_s_out_d, lc_s_sc, rep_s);
  va_gt(ub_as<uint8_t>(lc_ub_vmask), lc_s_sc, -1e36f, rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * 32));
  va_red(ub_as<uint32_t>(UBF(151616)), ub_as<uint32_t>(lc_s_sc), UBU(187136), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_s, lc_s_sc, UBF(151616), UBF(155776));
  m_cmp(UBF(185024));
  va_sel_s(lc_s_out_d, lc_s_out_d, ub_as<uint8_t>(lc_ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(185920))), UBF(155776), 0.0f, rep_s);
  const uint8_t drep_k = (Ki == 32) ? 4 : 8;
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(UBF(172224)), ub_as<uint16_t>(lc_s_out_d), ub_as<uint16_t>(lc_s_out_d), uint8_t(n_rows), 1, 1,
          1, drep_k, 4, 4);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  va_or_s(ub_as<uint16_t>(UBI(159936)), ub_as<uint16_t>(lc_s_out_j), ub_as<uint16_t>(lc_s_out_j), uint8_t(n_rows), 1, 1,
          1, drep_k, 4, 4);
  Alu62::mf();
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  Alu62::wr(obytes, UBF(172224), dist + goff);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_fix_row_ties(int32_t row_idx, int32_t oc, int32_t Ki,
                                                                              uint64_t tm_bits) {
  if (oc <= 1) { return; }
  uint64_t e_mask = tm_bits & ((1ULL << (oc - 1)) - 1ULL);
  if (e_mask == 0ULL) { return; }
  __ubuf__ uint32_t* oj = ub_as<uint32_t>(UBI(159936) + row_idx * Ki);
  if (!__builtin_expect((e_mask & (e_mask << 1)) == 0ULL, 1)) {
    TopKOps::sort_tied_runs(UBF(143296) + row_idx * 32, oj, oc, Ki, e_mask, 0ULL);
    return;
  }
  while (e_mask != 0ULL) {
    int32_t p = ctz64(e_mask);
    e_mask &= (e_mask - 1ULL);
    if ((p & 1) == 0) {
      __ubuf__ uint64_t* oj64 = ub_as<uint64_t>(oj + p);
      uint64_t w = oj64[0];
      uint32_t j0 = uint32_t(w);
      uint32_t j1 = uint32_t(w >> 32);
      if (j0 > j1) { oj64[0] = uint64_t(j1) | (uint64_t(j0) << 32); }
    } else {
      uint32_t j0 = oj[p];
      uint32_t j1 = oj[p + 1];
      if (j0 > j1) {
        oj[p] = j1;
        oj[p + 1] = j0;
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_lean_ties_and_store(__gm__ int32_t* idx,
                                                                                __gm__ int32_t* num, int64_t b,
                                                                                int64_t N, int64_t goff,
                                                                                int32_t row_lo, int32_t n_rows,
                                                                                int32_t Ki, uint32_t obytes) {
  __ubuf__ uint64_t* lc_onum64 = ub_at<uint64_t>(uint64_t(184512));
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  __ubuf__ uint64_t* lc_ub_tmask = ub_at<uint64_t>(uint64_t(185920));
  for (int32_t t = 0; t < n_rows; t += 2) {
    uint64_t vmw = lc_ub_vmask[t >> 1];
    uint64_t tmw = lc_ub_tmask[t >> 1];
    int32_t oc0 = int32_t(popcnt64(vmw & 0xFFFFFFFFULL));
    int32_t oc1 = (t + 1 < n_rows) ? int32_t(popcnt64(vmw >> 32)) : 0;
    lc_onum64[t >> 1] = uint64_t(uint32_t(oc0)) | (uint64_t(uint32_t(oc1)) << 32);
    slabb_lean_fix_row_ties(t, oc0, Ki, tmw);
    slabb_lean_fix_row_ties(t + 1, oc1, Ki, tmw >> 32);
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  gm_write_a(num + b * N + row_lo, UBI(184512), uint32_t(n_rows * 4));
  Alu62::wr(obytes, UBI(159936), idx + goff);
}

__aicore__ __attribute__((always_inline)) inline bool slabb_lean_run_tile(__gm__ int32_t* idx, __gm__ float* dist,
                                                                          __gm__ int32_t* num, int64_t b, int64_t N,
                                                                          int64_t K, int32_t row_lo, int32_t w_row_lo,
                                                                          int32_t w_row_hi, uint64_t vm0, uint64_t vm1,
                                                                          const float* L, uint32_t lflags, float rc_thr,
                                                                          float rc2_h, float rc2_l) {
  const int32_t n_rows = ((w_row_hi - row_lo) > 24) ? 24 : (w_row_hi - row_lo);
  const bool is_diag = (lflags & 1u) != 0u;
  const bool is_ltri_l = (lflags & 2u) != 0u;
  const bool fast_col = (lflags & 4u) != 0u;
  const bool exact_prod = (lflags & 8u) != 0u;
  Alu62::mf();
  slabb_lean_frac_d2(row_lo, n_rows, L, is_ltri_l, rc_thr);
  slabb_lean_prep_idx(row_lo, n_rows);
  int32_t sp_cnt[24];
  int32_t max_c = 0;
  int32_t tot_c = 0;
  slabb_lean_scan_masks(row_lo, n_rows, vm0, vm1, max_c, tot_c, sp_cnt);
  if (__builtin_expect(max_c == 0, 0)) {
    slabb_lean_emit_zero(idx, dist, num, b, N, K, row_lo, w_row_lo, w_row_hi, n_rows);
    return true;
  }
  const int32_t Ki = int32_t(K);
  if (__builtin_expect(max_c > 32 || tot_c > 384, 0)) {
    if (max_c <= 64 && tot_c <= 1528 && (Ki == 64 || Ki == 32)) {
      const uint32_t p64f = (is_diag ? 1u : 0u) | (is_ltri_l ? 2u : 0u) | (exact_prod ? 4u : 0u);
      slab_flat_eft_exec(idx, dist, num, b, N, K, row_lo, n_rows, max_c, tot_c, sp_cnt, L, p64f, rc2_h, rc2_l);
      if (row_lo + 24 < w_row_hi) { pipe_barrier(PIPE_ALL); }
      return true;
    }
    return false;
  }
  const uint8_t rep_s = uint8_t((n_rows * 32 + 63) >> 6);
  const uint8_t rke = uint8_t((tot_c + 63) >> 6);
  slabb_lean_gather_eft32(n_rows, tot_c, L, is_diag, is_ltri_l, fast_col, exact_prod, rc2_h, rc2_l, rke);
  slabb_lean_pack_sort32(n_rows, rke, rep_s);
  const int64_t goff = (b * N + row_lo) * K;
  const uint32_t obytes = uint32_t(n_rows * Ki * 4);
  slabb_lean_sort_store_d(dist, goff, n_rows, Ki, rep_s, obytes);
  slabb_lean_ties_and_store(idx, num, b, N, goff, row_lo, n_rows, Ki, obytes);
  if (row_lo + 24 < w_row_hi) { pipe_barrier(PIPE_ALL); }
  return true;
}

__aicore__ __attribute__((always_inline)) inline bool slabb_lean_run_batch(__gm__ int32_t* idx, __gm__ float* dist,
                                                                           __gm__ int32_t* num, int64_t b, int64_t N,
                                                                           int64_t K, int32_t w_row_lo,
                                                                           int32_t w_row_hi, uint64_t vm0, uint64_t vm1,
                                                                           const float* L, bool is_diag, bool q16_l,
                                                                           float max_L, float max_f, float max_p,
                                                                           float r_cut) {
  const bool is_ltri_l = (L[1] == 0.0f && L[2] == 0.0f && L[5] == 0.0f);
  const bool fast_col = (is_ltri_l && q16_l && max_f <= 128.0f);
  const bool exact_prod = (max_f <= 1.24f) || (q16_l && max_f <= 128.0f);
  const uint32_t lflags = (is_diag ? 1u : 0u) | (is_ltri_l ? 2u : 0u) | (fast_col ? 4u : 0u) | (exact_prod ? 8u : 0u);
  float d_err_lc = 2.0e-6f * (max_p + (2.0f * max_f + 1.0f) * max_L + r_cut);
  float rc2 = r_cut * r_cut;
  float wide_m = 4.0e-3f * rc2 + 3.0f * r_cut * d_err_lc + d_err_lc * d_err_lc;
  float wide_l = 32.0f * r_cut * 2.0e-5f * max_L;
  const float rc_thr = rc2 + ((wide_l > wide_m) ? wide_l : wide_m);
  F64Pair rc2_p = fp_two_sqr(r_cut);
  Alu62::sync_v();
  for (int32_t row_lo = w_row_lo; row_lo < w_row_hi; row_lo += 24) {
    if (!slabb_lean_run_tile(idx, dist, num, b, N, K, row_lo, w_row_lo, w_row_hi, vm0, vm1, L, lflags, rc_thr, rc2_p.h,
                             rc2_p.l)) {
      return false;
    }
  }
  return true;
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_LEAN_H_

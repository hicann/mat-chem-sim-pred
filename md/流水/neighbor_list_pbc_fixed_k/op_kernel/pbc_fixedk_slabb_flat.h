/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_FLAT_H_
#define PBC_FIXEDK_SLABB_FLAT_H_

#include "pbc_fixedk_slabb_eft15.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slabb_flat_build_rmask(int32_t n_rows, int32_t padS,
                                                                             const int32_t* sp_cnt, int32_t tail_o) {
  __ubuf__ uint64_t* p_rmask = ub_at<uint64_t>(uint64_t(178944));
  __ubuf__ uint32_t* p_roff = UBU(179200);
  int32_t off = 0;
  if (padS == 64) {
    for (int32_t t = 0; t < n_rows; ++t) {
      int32_t c = sp_cnt[t];
      p_roff[t] = uint32_t(off << 2);
      p_rmask[t] = (c >= 64) ? ~0ULL : ((c > 0) ? ((1ULL << c) - 1ULL) : 0ULL);
      off += c;
    }
  } else {
    __ubuf__ uint32_t* rm32 = ub_as<uint32_t>(p_rmask);
    for (int32_t t = 0; t < n_rows; ++t) {
      int32_t c = sp_cnt[t];
      p_roff[t] = uint32_t(off << 2);
      rm32[t] = (c >= 32) ? 0xFFFFFFFFu : ((c > 0) ? ((1u << c) - 1u) : 0u);
      off += c;
    }
    if (n_rows & 1) { rm32[n_rows] = 0u; }
  }
  sig_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  v3_dup(UBF(99072ULL) + tail_o, 0.0f, UBF(105216ULL) + tail_o, 0.0f, UBF(111360ULL) + tail_o, 0.0f, 1);
  v3_dup(ub_as<int32_t>(UBU(117504ULL) + tail_o), int32_t(0), ub_as<int32_t>(UBU(123648ULL) + tail_o), int32_t(0),
         UBU(180224), uint32_t(1528u * 4u), 1);
  Alu62::dp(1, 0xFFFFF000u, UBU(180480));
  wait_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_flat_gather_diff(int32_t n_rows, uint8_t ds_rep) {
  __ubuf__ uint32_t* e_ji = UBU(117504ULL);
  __ubuf__ uint32_t* e_joff = UBU(123648ULL);
  __ubuf__ uint32_t* lc_flat_m = UBU(4032);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * 128));
  va_red(ub_as<uint32_t>(UBF(99072ULL)), ub_as<uint32_t>(UBF(9280)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(105216ULL)), ub_as<uint32_t>(UBF(21632)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(111360ULL)), ub_as<uint32_t>(UBF(33984)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(e_ji, ub_as<uint32_t>(UBF(74112)), lc_flat_m, 1, 1, 0, 8, 8);
  va_red(e_joff, ub_as<uint32_t>(UBF(86464)), lc_flat_m, 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(0)), e_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, ds_rep);
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(1)), e_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, ds_rep);
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(2)), e_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, ds_rep);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_shl(ub_as<uint16_t>(e_joff), ub_as<uint16_t>(e_ji), uint16_t(2), ds_rep);
  Alu62::mf();
  Alu62::sync_v();
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(3)), e_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, ds_rep);
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(4)), e_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, ds_rep);
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(5)), e_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, ds_rep);
  Alu62::sync_v();
  v3_sub_b(slabb_eft15_buf(15), slabb_eft15_buf(0), slabb_eft15_buf(3), slabb_eft15_buf(16), slabb_eft15_buf(1),
           slabb_eft15_buf(4), slabb_eft15_buf(17), slabb_eft15_buf(2), slabb_eft15_buf(5), ds_rep);
  v3_sub_b(slabb_eft15_buf(18), slabb_eft15_buf(15), slabb_eft15_buf(0), slabb_eft15_buf(19), slabb_eft15_buf(16),
           slabb_eft15_buf(1), slabb_eft15_buf(20), slabb_eft15_buf(17), slabb_eft15_buf(2), ds_rep);
  v3_sub(slabb_eft15_buf(9), slabb_eft15_buf(15), slabb_eft15_buf(18), slabb_eft15_buf(10), slabb_eft15_buf(16),
         slabb_eft15_buf(19), slabb_eft15_buf(11), slabb_eft15_buf(17), slabb_eft15_buf(20), ds_rep);
  v3_add_b(slabb_eft15_buf(12), slabb_eft15_buf(3), slabb_eft15_buf(18), slabb_eft15_buf(13), slabb_eft15_buf(4),
           slabb_eft15_buf(19), slabb_eft15_buf(14), slabb_eft15_buf(5), slabb_eft15_buf(20), ds_rep);
  v3_sub_b(slabb_eft15_buf(9), slabb_eft15_buf(0), slabb_eft15_buf(9), slabb_eft15_buf(10), slabb_eft15_buf(1),
           slabb_eft15_buf(10), slabb_eft15_buf(11), slabb_eft15_buf(2), slabb_eft15_buf(11), ds_rep);
  v3_sub_b(slabb_eft15_buf(6), slabb_eft15_buf(9), slabb_eft15_buf(12), slabb_eft15_buf(7), slabb_eft15_buf(10),
           slabb_eft15_buf(13), slabb_eft15_buf(8), slabb_eft15_buf(11), slabb_eft15_buf(14), ds_rep);
}

__aicore__ __attribute__((always_inline)) inline void slabb_flat_gather_rows(int32_t n_rows, int32_t padS,
                                                                             uint8_t ds_rep, uint8_t rep_s) {
  __ubuf__ uint32_t* e_ji = UBU(117504ULL);
  __ubuf__ uint32_t* p_ro_brc = UBU(179456);
  __ubuf__ uint32_t* p_uoff = ub_as<uint32_t>(slabb_eft15_buf(3));
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  const uint8_t brc_ro = uint8_t((n_rows + 7) >> 3);
  va_brcb(p_ro_brc, UBU(179200), 1, 8, brc_ro);
  Alu62::sync_v();
  m_cmp(UBF(195264));
  va_sel_s(slabb_eft15_buf(2), slabb_eft15_buf(2), ub_as<uint8_t>(lc_ub_vmask), ds_rep, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(UBF(195392));
  va_sel_s(ub_as<float>(e_ji), ub_as<float>(e_ji), ub_as<uint8_t>(lc_ub_vmask), ds_rep, 1, 1, 1, 8, 8, 1, 1);
  if (padS == 64) {
    va_add_s(ub_as<int32_t>(p_uoff), ub_as<int32_t>(p_ro_brc), ub_as<int32_t>(UBU(3520)), uint8_t(n_rows), 1, 0, 1, 8,
             1, 0);
  } else {
    Alu62::mn();
    Alu62::ms(0xFFFFFFFFULL, 0ULL);
    va_add_s(ub_as<int32_t>(p_uoff), ub_as<int32_t>(p_ro_brc), ub_as<int32_t>(UBU(3520)), uint8_t(n_rows), 1, 0, 1, 4,
             1, 0);
    Alu62::mf();
  }
  Alu62::sync_v();
  m_cmp(UBF(180224));
  va_sel_s(ub_as<float>(p_uoff), ub_as<float>(p_uoff), ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(178944))), rep_s, 1, 1,
           1, 8, 8, 1, 1);
  Alu62::mn();
  Alu62::ms(1ULL, 0ULL);
  va_dup(slabb_eft15_buf(2) + 1528, -1e38f, 1);
  va_dup(ub_as<int32_t>(e_ji + 1528), int32_t(-1), 1);
  Alu62::mf();
  Alu62::sync_v();
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(4)), p_uoff, uint32_t(reinterpret_cast<uint64_t>(slabb_eft15_buf(2))), 8,
          rep_s);
  va_gath(ub_as<uint32_t>(slabb_eft15_buf(5)), p_uoff, uint32_t(reinterpret_cast<uint64_t>(e_ji)), 8, rep_s);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_flat_sort_masks(int32_t n_rows, int32_t padS, uint8_t rep_s,
                                                                            uint8_t b_rep) {
  __ubuf__ float* p_sc = slabb_eft15_buf(4);
  __ubuf__ uint32_t* p_ji = ub_as<uint32_t>(slabb_eft15_buf(5));
  __ubuf__ float* p_buf_a = slabb_eft15_buf(6);
  __ubuf__ float* p_buf_b = slabb_eft15_buf(8);
  __ubuf__ float* p_out_d = slabb_eft15_buf(10);
  __ubuf__ uint32_t* p_out_j = ub_as<uint32_t>(slabb_eft15_buf(11));
  __ubuf__ float* p_sh1 = slabb_eft15_buf(12);
  __ubuf__ float* p_diff = slabb_eft15_buf(13);
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  __ubuf__ uint64_t* lc_ub_tmask = ub_at<uint64_t>(uint64_t(185920));
  va_sort(p_buf_a, p_sc, p_ji, b_rep);
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(p_buf_a);
  if (padS == 64) {
    for (int32_t t = 0; t < n_rows; ++t) {
      __ubuf__ float* a1[4] = {p_buf_a + t * 128, p_buf_a + t * 128 + 64, p_buf_a + t * 128, p_buf_a + t * 128};
      va_mrg4(p_buf_b + t * 128, a1, pack_mrg_lens(32, 32, 0, 0), pack_mrg_cfg(1, 0x3));
    }
    Alu62::sync_v();
    p32 = ub_as<uint32_t>(p_buf_b);
  }
  va_red(ub_as<uint32_t>(p_sc), p32, p32, b_rep, 1, 1, 8, 0);
  va_red(p_out_j, p32, p32, b_rep, 1, 2, 8, 0);
  Alu62::sync_v();
  va_abs(p_out_d, p_sc, rep_s);
  va_gt(ub_as<uint8_t>(lc_ub_vmask), p_sc, -1e36f, rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * padS));
  va_red(ub_as<uint32_t>(p_sh1), ub_as<uint32_t>(p_sc), UBU(187136), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_s, p_sc, p_sh1, p_diff);
  m_cmp(UBF(185024));
  va_sel_s(p_out_d, p_out_d, ub_as<uint8_t>(lc_ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(ub_as<uint8_t>(lc_ub_tmask), p_diff, 0.0f, rep_s);
}

__aicore__ __attribute__((always_inline)) inline void slabb_flat_store_dist(__gm__ float* dist, int64_t goff,
                                                                            int32_t n_rows, int32_t padS, int32_t Ki,
                                                                            uint32_t obytes) {
  const uint8_t nr8 = uint8_t(n_rows);
  __ubuf__ float* p_out_d = slabb_eft15_buf(10);
  __ubuf__ float* d_src = p_out_d;
  if (padS == 64 && Ki == 32) {
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_or_s(ub_as<uint16_t>(slabb_eft15_buf(4)), ub_as<uint16_t>(p_out_d), ub_as<uint16_t>(p_out_d), nr8, 1, 1, 1, 4, 8,
            8);
    Alu62::mf();
    d_src = slabb_eft15_buf(4);
  } else if (padS == 32 && Ki == 64) {
    va_dup_b(ub_as<uint32_t>(slabb_eft15_buf(14)), 0x7F800000u, nr8);
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_or_s(ub_as<uint16_t>(slabb_eft15_buf(14)), ub_as<uint16_t>(p_out_d), ub_as<uint16_t>(p_out_d), nr8, 1, 1, 1, 8,
            4, 4);
    Alu62::mf();
    d_src = slabb_eft15_buf(14);
  }
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  Alu62::wr(obytes, d_src, dist + goff);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slabb_flat_fix_ties(int32_t n_rows, int32_t padS, int32_t Ki) {
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  __ubuf__ uint64_t* lc_ub_tmask = ub_at<uint64_t>(uint64_t(185920));
  __ubuf__ int32_t* lc_out_num = UBI(184512);
  __ubuf__ float* p_out_d = slabb_eft15_buf(10);
  __ubuf__ uint32_t* p_out_j = ub_as<uint32_t>(slabb_eft15_buf(11));
  for (int32_t t = 0; t < n_rows; ++t) {
    uint64_t vmw = (padS == 64) ? lc_ub_vmask[t] : uint64_t(ub_as<uint32_t>(lc_ub_vmask)[t]);
    uint64_t tmw = (padS == 64) ? lc_ub_tmask[t] : uint64_t(ub_as<uint32_t>(lc_ub_tmask)[t]);
    int32_t oc = int32_t(popcnt64(vmw));
    lc_out_num[t] = (oc < Ki) ? oc : Ki;
    if (oc <= 1) { continue; }
    int32_t nc = oc - 1;
    uint64_t e0 = tmw & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
    if (e0 == 0ULL) { continue; }
    __ubuf__ uint32_t* oj = p_out_j + t * padS;
    if (!__builtin_expect((e0 & (e0 << 1)) == 0ULL, 1)) {
      TopKOps::sort_tied_runs(p_out_d + t * padS, oj, oc, Ki, e0, 0ULL);
      continue;
    }
    while (e0 != 0ULL) {
      int32_t p = ctz64(e0);
      e0 &= (e0 - 1ULL);
      uint32_t j0 = oj[p];
      uint32_t j1 = oj[p + 1];
      if (j0 > j1) {
        oj[p] = j1;
        oj[p + 1] = j0;
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_flat_store_idx(__gm__ int32_t* idx, __gm__ int32_t* num,
                                                                           int64_t b, int64_t N, int32_t row_lo,
                                                                           int32_t n_rows, int32_t padS, int32_t Ki,
                                                                           int64_t goff, uint32_t obytes) {
  __ubuf__ int32_t* lc_out_num = UBI(184512);
  __ubuf__ uint32_t* p_out_j = ub_as<uint32_t>(slabb_eft15_buf(11));
  const uint8_t nr8 = uint8_t(n_rows);
  if (padS == Ki) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    gm_write_a(num + b * N + row_lo, lc_out_num, uint32_t(n_rows * 4));
    gm_write_a(idx + goff, ub_as<int32_t>(p_out_j), obytes);
  } else if (padS == 64 && Ki == 32) {
    xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_or_s(ub_as<uint16_t>(slabb_eft15_buf(5)), ub_as<uint16_t>(p_out_j), ub_as<uint16_t>(p_out_j), nr8, 1, 1, 1, 4, 8,
            8);
    Alu62::mf();
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>();
    gm_write_a(num + b * N + row_lo, lc_out_num, uint32_t(n_rows * 4));
    gm_write_a(idx + goff, ub_as<int32_t>(slabb_eft15_buf(5)), obytes);
  } else {
    xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
    va_dup_b(ub_as<int32_t>(slabb_eft15_buf(15)), int32_t(-1), nr8);
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_or_s(ub_as<uint16_t>(slabb_eft15_buf(15)), ub_as<uint16_t>(p_out_j), ub_as<uint16_t>(p_out_j), nr8, 1, 1, 1, 8,
            4, 4);
    Alu62::mf();
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>();
    gm_write_a(num + b * N + row_lo, lc_out_num, uint32_t(n_rows * 4));
    gm_write_a(idx + goff, ub_as<int32_t>(slabb_eft15_buf(15)), obytes);
  }
}

__aicore__ static void slab_flat_eft_exec(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, int64_t b,
                                          int64_t N, int64_t K, int32_t row_lo, int32_t n_rows, int32_t max_c,
                                          int32_t tot_c, const int32_t* sp_cnt, const float* L, uint32_t flags,
                                          float rc2_h, float rc2_l) {
  const int32_t Ki = int32_t(K);
  const int32_t padS = (max_c <= 32) ? 32 : 64;
  const bool is_diag = (flags & 1u) != 0u;
  const bool is_ltri_l = (flags & 2u) != 0u;
  const bool fast_col = (flags & 4u) != 0u;
  const uint8_t rep_s = uint8_t((n_rows * padS + 63) >> 6);
  const uint8_t b_rep = uint8_t(n_rows * (padS >> 5));
  const uint8_t ds_rep = uint8_t((tot_c + 63) >> 6);
  const int32_t tail_o = int32_t(ds_rep - 1u) * 64;
  slabb_flat_build_rmask(n_rows, padS, sp_cnt, tail_o);
  slabb_flat_gather_diff(n_rows, ds_rep);
  slabb_eft15_shift(L, is_diag, is_ltri_l, fast_col, ds_rep);
  slabb_eft15_renorm_sq3(ds_rep);
  slabb_eft15_sum_d2(ds_rep);
  slabb_eft15_sqrt_mask(rc2_h, rc2_l, ds_rep);
  slabb_flat_gather_rows(n_rows, padS, ds_rep, rep_s);
  slabb_flat_sort_masks(n_rows, padS, rep_s, b_rep);
  const int64_t goff = (b * N + row_lo) * K;
  const uint32_t obytes = uint32_t(n_rows * Ki * 4);
  slabb_flat_store_dist(dist, goff, n_rows, padS, Ki, obytes);
  slabb_flat_fix_ties(n_rows, padS, Ki);
  slabb_flat_store_idx(idx, num, b, N, row_lo, n_rows, padS, Ki, goff, obytes);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_FLAT_H_

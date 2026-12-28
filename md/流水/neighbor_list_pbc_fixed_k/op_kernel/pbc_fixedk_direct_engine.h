/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_DIRECT_ENGINE_H_
#define PBC_FIXEDK_DIRECT_ENGINE_H_

#include "pbc_fixedk_direct_dense.h"
#include "pbc_fixedk_direct_general.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline bool direct_fast_partition(int32_t bid, int32_t bnum, int32_t bi,
                                                                            int32_t ni, int32_t& my_b, int32_t& row_lo,
                                                                            int32_t& row_hi) {
  int32_t local_w = 0;
  int32_t nw_b = 0;
  if (bi == 1) {
    my_b = 0;
    nw_b = bnum;
    local_w = bid;
  } else {
    nw_b = bnum >> 1;
    my_b = (bid >= nw_b) ? 1 : 0;
    local_w = my_b ? (bid - nw_b) : bid;
  }
  const int32_t base_c =
      (nw_b == 10) ? ((ni * 0xCCCD) >> 19) : ((nw_b == 20) ? ((ni * 0xCCCD) >> 20) : safe_div_i32(ni, nw_b));
  const int32_t rem_c = ni - base_c * nw_b;
  row_lo = (local_w < rem_c) ? (local_w * (base_c + 1)) : (rem_c * (base_c + 1) + (local_w - rem_c) * base_c);
  row_hi = row_lo + ((local_w < rem_c) ? (base_c + 1) : base_c);
  if (row_hi > ni) { row_hi = ni; }
  return row_lo < row_hi;
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_load_gm(__gm__ const float* pos,
                                                                          __gm__ const float* box, int64_t b,
                                                                          int64_t n_dim, int32_t ni) {
  __ubuf__ float* ub_pos = UBF(0);
  __ubuf__ float* ub_box = UBF(1536);
  __gm__ const float* g_pos = pos + b * n_dim * 3;
  const uint32_t pbytes = uint32_t(ni * 12);
  if (((reinterpret_cast<uint64_t>(g_pos) | uint64_t(pbytes)) & 31ULL) == 0ULL) {
    gm_ld_blk(ub_pos, const_cast<__gm__ float*>(g_pos), 0, 1, uint16_t(pbytes >> 5), 0, 0);
  } else {
    gm_ld_b32(ub_pos, const_cast<__gm__ float*>(g_pos), 0, 1, pbytes, 0, 0, 0, 0);
  }
  gm_ld_b32(ub_box, const_cast<__gm__ float*>(box + b * 9), 0, 1, 36u, 0, 0, 0, 0);
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_init_masks(bool top64_fast) {
  __ubuf__ uint64_t* ub_m3x = ub_at<uint64_t>(uint64_t(107136));
  __ubuf__ uint64_t* ub_m3y = ub_at<uint64_t>(uint64_t(107200));
  __ubuf__ uint64_t* ub_m3z = ub_at<uint64_t>(uint64_t(107264));
  __ubuf__ uint64_t* ub_msh1 = ub_at<uint64_t>(uint64_t(107328));
  const uint64_t m0 = 0x9249249249249249ULL;
  const uint64_t m1 = 0x2492492492492492ULL;
  const uint64_t m2 = 0x4924924924924924ULL;
  ub_m3x[0] = m0;
  ub_m3x[1] = m2;
  ub_m3x[2] = m1;
  ub_m3y[0] = m1;
  ub_m3y[1] = m0;
  ub_m3y[2] = m2;
  ub_m3z[0] = m2;
  ub_m3z[1] = m1;
  ub_m3z[2] = m0;
  const int32_t m_lim = top64_fast ? 8 : 4;
  ub_msh1[0] = ~1ULL;
  for (int32_t k = 1; k < m_lim; ++k) { ub_msh1[k] = ~0ULL; }
  if (top64_fast) {
    for (int32_t k = 0; k < 3; ++k) {
      ub_m3x[k + 3] = ub_m3x[k];
      ub_m3y[k + 3] = ub_m3y[k];
      ub_m3z[k + 3] = ub_m3z[k];
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_init_cidx(bool top32_fast, bool top64_fast,
                                                                            int32_t nt, uint8_t rep_n) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ uint32_t* c_idx_8x = UBU(51264);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ float* cmp_inf = UBF(102656);
  __ubuf__ uint32_t* s_ji = UBU(108224);
  const int32_t m_lim = top64_fast ? 8 : 4;
  const uint8_t rep_k0 = top32_fast ? uint8_t((nt + 1) >> 1) : uint8_t(nt);
  __ubuf__ uint64_t* idx_b64 = ub_as<uint64_t>(s_sh1);
  for (int32_t k = 0; k < 4; ++k) { idx_b64[k] = uint64_t(k * 2) | (uint64_t(k * 2 + 1) << 32); }
  __ubuf__ uint64_t* idx_s64 = ub_as<uint64_t>(s_sh1 + 16);
  for (int32_t k = 0; k < m_lim; ++k) { idx_s64[k] = uint64_t(k * 16) | (uint64_t(k * 16 + 8) << 32); }
  sig_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  va_dup(ub_as<uint32_t>(cmp_inf), 0x7F800000u, 1);
  Alu62::dp(rep_k0, -1e38f, s_sc);
  va_dup(ub_as<int32_t>(s_ji), int32_t(-1), rep_k0);
  wait_p<PIPE_S, PIPE_V, EVENT_ID0>();
  va_brcb(ub_as<uint32_t>(s_diff), ub_as<uint32_t>(s_sh1 + 16), 1, 8, rep_n);
  Alu62::sync_v();
  va_add_s(ub_as<int32_t>(c_idx_8x), ub_as<int32_t>(s_sh1), ub_as<int32_t>(s_diff), rep_n, 1, 0, 1, 8, 0, 8);
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_deinterleave_diff(int32_t ni, int32_t row_lo,
                                                                                    int32_t nt, int32_t npad,
                                                                                    uint8_t rep_n) {
  __ubuf__ float* ub_pos = UBF(0);
  __ubuf__ float* px = UBF(2048);
  __ubuf__ float* py = UBF(2624);
  __ubuf__ float* pz = UBF(3200);
  __ubuf__ float* v_dx = UBF(5504);
  __ubuf__ float* v_dy = UBF(9664);
  __ubuf__ float* v_dz = UBF(13824);
  __ubuf__ float* v_t0 = UBF(17984);
  __ubuf__ float* v_t1 = UBF(22144);
  __ubuf__ float* v_t2 = UBF(26304);
  __ubuf__ uint64_t* ub_m3x = ub_at<uint64_t>(uint64_t(107136));
  __ubuf__ uint64_t* ub_m3y = ub_at<uint64_t>(uint64_t(107200));
  __ubuf__ uint64_t* ub_m3z = ub_at<uint64_t>(uint64_t(107264));
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  Alu62::mc();
  m_set(0ULL, uint64_t(ni * 3));
  va_red(ub_as<uint32_t>(px), ub_as<uint32_t>(ub_pos), ub_as<uint32_t>(ub_m3x), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(py), ub_as<uint32_t>(ub_pos), ub_as<uint32_t>(ub_m3y), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(pz), ub_as<uint32_t>(ub_pos), ub_as<uint32_t>(ub_m3z), 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  const int32_t al_r = row_lo & ~7;
  const int32_t sh_r = row_lo & 7;
  const uint8_t brc_r = uint8_t((sh_r + nt + 7) >> 3);
  const uint8_t row_st = uint8_t(npad >> 3);
  va_brcb(ub_as<uint32_t>(v_t0), ub_as<uint32_t>(px + al_r), 1, 8, brc_r);
  va_brcb(ub_as<uint32_t>(v_t1), ub_as<uint32_t>(py + al_r), 1, 8, brc_r);
  va_brcb(ub_as<uint32_t>(v_t2), ub_as<uint32_t>(pz + al_r), 1, 8, brc_r);
  Alu62::sync_v();
  for (uint8_t c = 0; c < rep_n; ++c) {
    va_sub_s(v_dx + c * 64, px + c * 64, v_t0 + sh_r * 8, uint8_t(nt), 1, 1, 0, row_st, 0, 1);
    va_sub_s(v_dy + c * 64, py + c * 64, v_t1 + sh_r * 8, uint8_t(nt), 1, 1, 0, row_st, 0, 1);
    va_sub_s(v_dz + c * 64, pz + c * 64, v_t2 + sh_r * 8, uint8_t(nt), 1, 1, 0, row_st, 0, 1);
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_wrap_and_d2(float rc2, uint8_t rep_t) {
  __ubuf__ float* ub_box = UBF(1536);
  __ubuf__ float* v_dx = UBF(5504);
  __ubuf__ float* v_dy = UBF(9664);
  __ubuf__ float* v_dz = UBF(13824);
  __ubuf__ float* v_t0 = UBF(17984);
  __ubuf__ float* v_t1 = UBF(22144);
  __ubuf__ float* v_t2 = UBF(26304);
  __ubuf__ float* v_d2 = UBF(42944);
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  const float l0 = ub_box[0], l1 = ub_box[1], l2 = ub_box[2];
  const float l3 = ub_box[3], l4 = ub_box[4], l5 = ub_box[5];
  const float l6 = ub_box[6], l7 = ub_box[7], l8 = ub_box[8];
  const bool d0 = (l1 == 0.0f && l2 == 0.0f && l3 == 0.0f);
  const bool d1 = (l5 == 0.0f && l6 == 0.0f && l7 == 0.0f);
  if (d0 && d1) {
    float iv0 = safe_rcp_f32(l0);
    float iv4 = safe_rcp_f32(l4);
    float iv8 = safe_rcp_f32(l8);
    Alu62::sync_v();
    v3_scale_b(v_t0, v_dx, iv0, v_t1, v_dy, iv4, v_t2, v_dz, iv8, rep_t);
    v3_rintf_b(v_t0, v_t0, v_t1, v_t1, v_t2, v_t2, rep_t);
    v3_axpy_b(v_dx, v_t0, -l0, v_dy, v_t1, -l4, v_dz, v_t2, -l8, rep_t);
  } else {
    direct_wrap_skew(v_dx, v_dy, v_dz, v_t0, v_t1, v_t2, l0, l1, l2, l3, l4, l5, l6, l7, l8, rep_t);
  }
  Alu62::m3b(rep_t, v_dx, v_dx, v_d2);
  Alu62::f3b(rep_t, v_dy, v_dy, v_d2);
  Alu62::f3b(rep_t, v_dz, v_dz, v_d2);
  va_lt(ub_as<uint8_t>(ub_mask), v_d2, rc2, rep_t);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  Alu62::sc(rep_t, -1.0f, v_d2, v_d2);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_small_cnt_store(__gm__ int32_t* idx,
                                                                                  __gm__ float* dist, int64_t ooff,
                                                                                  uint16_t blks_32, uint8_t rep_k) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ float* cmp_inf = UBF(102656);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint32_t* s_ji = UBU(108224);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  va_abs(s_out_d, s_sc, rep_k);
  va_gt_b(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_k);
  va_sqrt_b(s_out_d, s_out_d, rep_k);
  m_cmp(cmp_inf);
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep_k, 1, 1, 1, 8, 8, 1, 1);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  gm_st_blk(idx + ooff, ub_as<int32_t>(s_ji), 0, 1, blks_32, 0, 0);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  gm_st_blk(dist + ooff, s_out_d, 0, 1, blks_32, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_sort_extract(int32_t nt, bool top32_fast) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ uint32_t* s_ji = UBU(108224);
  if (top32_fast) {
    va_sort(s_buf_a, s_sc, s_ji, uint8_t(nt));
    Alu62::sync_v();
    __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_a);
    va_red(s_out_j, p32, p32, uint8_t(nt), 1, 2, 8, 0);
    sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
    va_red(ub_as<uint32_t>(s_sc), p32, p32, uint8_t(nt), 1, 1, 8, 0);
  } else {
    const uint8_t b_rep64 = uint8_t(nt * 2);
    va_sort(s_buf_a, s_sc, s_ji, b_rep64);
    Alu62::sync_v();
    direct_mrg4_2x32(s_buf_b, s_buf_a, nt);
    Alu62::sync_v();
    __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b);
    va_red(s_out_j, p32, p32, b_rep64, 1, 2, 8, 0);
    sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
    va_red(ub_as<uint32_t>(s_sc), p32, p32, b_rep64, 1, 1, 8, 0);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_dist_and_ties(__gm__ int32_t* idx, __gm__ float* dist,
                                                                                int64_t ooff, uint16_t blks_32,
                                                                                int32_t nt, int32_t ki, bool top32_fast,
                                                                                uint8_t rep_k, uint64_t cnt_pack) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ float* cmp_inf = UBF(102656);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  __ubuf__ uint64_t* ub_msh1 = ub_at<uint64_t>(uint64_t(107328));
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  gm_st_blk(idx + ooff, ub_as<int32_t>(s_out_j), 0, 1, blks_32, 0, 0);
  va_abs(s_out_d, s_sc, rep_k);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_k);
  Alu62::mc();
  m_set(0ULL, uint64_t(nt * ki));
  va_red(ub_as<uint32_t>(s_sh1), ub_as<uint32_t>(s_sc), ub_as<uint32_t>(ub_msh1), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_k, s_sc, s_sh1, s_diff);
  va_sqrt_b(s_out_d, s_out_d, rep_k);
  va_le(ub_as<uint8_t>(ub_tmask), s_diff, 0.0f, rep_k);
  m_cmp(cmp_inf);
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep_k, 1, 1, 1, 8, 8, 1, 1);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  Alu62::sync_v();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  gm_st_blk(dist + ooff, s_out_d, 0, 1, blks_32, 0, 0);
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_vmask), 1);
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  uint64_t any_t = 0ULL;
  const uint64_t tmask_keep = top32_fast ? 0x7FFFFFFF7FFFFFFFULL : 0x7FFFFFFFFFFFFFFFULL;
  for (uint8_t rw = 0; rw < rep_k; ++rw) { any_t |= (ub_tmask[rw] & tmask_keep); }
  if (__builtin_expect(any_t != 0ULL, 0)) { direct_tie_fixup(idx, dist, ooff, blks_32, nt, top32_fast, cnt_pack); }
}

__aicore__ __attribute__((always_inline)) inline void direct_fast_run_tile(__gm__ const float* pos,
                                                                           __gm__ const float* box, __gm__ int32_t* idx,
                                                                           __gm__ float* dist, __gm__ int32_t* num,
                                                                           int64_t b, int64_t n_dim, int64_t k_dim,
                                                                           int32_t row_lo, int32_t nt, int32_t npad,
                                                                           bool top32_fast, bool top64_fast,
                                                                           float rc2) {
  const int32_t ni = int32_t(n_dim);
  const int32_t ki = int32_t(k_dim);
  const uint8_t rep_n = uint8_t(npad >> 6);
  const uint8_t rep_t = uint8_t((nt * npad) >> 6);
  const uint8_t rep_k = top32_fast ? uint8_t((nt + 1) >> 1) : uint8_t(nt);
  const uint64_t vm0 = (ni >= 64) ? ~0ULL : ((1ULL << ni) - 1ULL);
  const uint64_t vm1 = (ni <= 64) ? 0ULL : ((ni >= 128) ? ~0ULL : ((1ULL << (ni - 64)) - 1ULL));
  __ubuf__ int32_t* out_num = UBI(105216);
  direct_fast_load_gm(pos, box, b, n_dim, ni);
  direct_fast_init_masks(top64_fast);
  direct_fast_init_cidx(top32_fast, top64_fast, nt, rep_n);
  direct_fast_deinterleave_diff(ni, row_lo, nt, npad, rep_n);
  direct_fast_wrap_and_d2(rc2, rep_t);
  uint64_t cnt_pack = 0ULL;
  int32_t max_cnt = top32_fast ? direct_build_am32(row_lo, nt, vm0, out_num, cnt_pack)
                               : direct_build_am64(row_lo, nt, vm0, vm1, out_num, cnt_pack);
  sig_p<PIPE_S, PIPE_MTE3, EVENT_ID1>();
  sig_p<PIPE_S, PIPE_V, EVENT_ID0>();
  wait_p<PIPE_S, PIPE_MTE3, EVENT_ID1>();
  gm_st_b32(num + b * n_dim + row_lo, out_num, 0, 1, uint32_t(nt * 4), 0, 0, 0, 0);
  wait_p<PIPE_S, PIPE_V, EVENT_ID0>();
  if (max_cnt > ki) {
    direct_dense_fast(idx, dist, b, n_dim, k_dim, row_lo, nt, npad, cnt_pack);
    return;
  }
  const int64_t ooff = (b * n_dim + row_lo) * k_dim;
  const uint16_t blks_32 = uint16_t((nt * ki) >> 3);
  Alu62::sync_v();
  if (max_cnt > 0) { direct_compact_rows(nt, ni, ki, npad, cnt_pack, ki); }
  if (__builtin_expect(max_cnt <= 1, 0)) {
    direct_fast_small_cnt_store(idx, dist, ooff, blks_32, rep_k);
    return;
  }
  direct_fast_sort_extract(nt, top32_fast);
  direct_fast_dist_and_ties(idx, dist, ooff, blks_32, nt, ki, top32_fast, rep_k, cnt_pack);
}

struct DirectTileEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, uint64_t bnk, float r_cut) {
    const int64_t b_dim = int64_t(bnk >> 32);
    const int64_t n_dim = int64_t((bnk >> 16) & 0xFFFFULL);
    const int64_t k_dim = int64_t(bnk & 0xFFFFULL);
    const int32_t bid = int32_t(get_block_idx()) * 2 + int32_t(get_subblockid());
    const int32_t bnum = int32_t(get_block_num()) * 2;
    const int32_t bi = int32_t(b_dim);
    const int32_t ni = int32_t(n_dim);
    const int32_t ki = int32_t(k_dim);
    const int32_t npad = (ni <= 64) ? 64 : 128;
    const bool top32_fast = (npad == 64 && ki == 32);
    const bool top64_fast = (npad == 128 && ki == 64);
    if (bnum < bi || bi > 2 || !(top32_fast || top64_fast)) {
      direct_general_scan(pos, box, idx, dist, num, bnk, r_cut);
      return;
    }
    int32_t my_b = 0;
    int32_t row_lo = 0;
    int32_t row_hi = 0;
    if (!direct_fast_partition(bid, bnum, bi, ni, my_b, row_lo, row_hi)) { return; }
    const int32_t nt = row_hi - row_lo;
    if (nt > 8) {
      direct_general_scan(pos, box, idx, dist, num, bnk, r_cut);
      return;
    }
    direct_fast_run_tile(pos, box, idx, dist, num, int64_t(my_b), n_dim, k_dim, row_lo, nt, npad, top32_fast,
                         top64_fast, r_cut * r_cut);
  }
};

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_DIRECT_ENGINE_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_DIRECT_DENSE_H_
#define PBC_FIXEDK_DIRECT_DENSE_H_

#include "pbc_fixedk_direct_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void direct_dense32_prep_sort(int32_t nt, int32_t npad, uint8_t rep_n,
                                                                               uint8_t rep_t, uint8_t b_rep) {
  __ubuf__ float* v_d2 = UBF(42944);
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ uint32_t* c_idx_8x = UBU(51264);
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ float* cmp_neg = UBF(102400);
  __ubuf__ float* cmp_neg1 = UBF(102912);
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  __ubuf__ uint64_t* ub_msh1 = ub_at<uint64_t>(uint64_t(107328));
  direct_restore_ub_mask(nt, rep_n);
  for (int32_t w = 8; w < 16; ++w) { ub_msh1[w] = ~0ULL; }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  Alu62::dp(1, -1e38f, cmp_neg);
  va_dup(ub_as<int32_t>(cmp_neg1), int32_t(-1), 1);
  direct_replicate_cidx(c_idx_8x, nt, npad, rep_n);
  Alu62::sync_v();
  m_cmp(cmp_neg);
  va_sel_s(s_sc, v_d2, ub_as<uint8_t>(ub_mask), rep_t, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_sort(s_buf_a, s_sc, c_idx_8x, b_rep);
  Alu62::sync_v();
  direct_mrg4_by_npad(s_buf_b, s_buf_a, nt, npad);
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, b_rep, 1, 1, 8, 0);
  va_red(s_out_j, p32, p32, b_rep, 1, 2, 8, 0);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void direct_dense32_dist_mask(int32_t nt, int32_t npad,
                                                                               uint8_t rep_t) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ float* cmp_inf = UBF(102656);
  __ubuf__ float* cmp_neg1 = UBF(102912);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  __ubuf__ uint64_t* ub_msh1 = ub_at<uint64_t>(uint64_t(107328));
  va_abs(s_out_d, s_sc, rep_t);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_t);
  Alu62::mc();
  m_set(0ULL, uint64_t(nt * npad));
  va_red(ub_as<uint32_t>(s_sh1), ub_as<uint32_t>(s_sc), ub_as<uint32_t>(ub_msh1), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_t, s_sc, s_sh1, s_diff);
  m_cmp(cmp_neg1);
  va_sel_s(ub_as<float>(s_out_j), ub_as<float>(s_out_j), ub_as<uint8_t>(ub_vmask), rep_t, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(ub_as<uint8_t>(ub_tmask), s_diff, 0.0f, rep_t);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  va_sqrt_b(s_out_d, s_out_d, rep_t);
  m_cmp(cmp_inf);
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep_t, 1, 1, 1, 8, 8, 1, 1);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ static void direct_dense32_path(__gm__ int32_t* idx, __gm__ float* dist, int64_t b, int64_t n_dim,
                                           int64_t k_dim, int32_t row_lo, int32_t nt, int32_t npad, uint64_t cnt_pack) {
  const int32_t ki = int32_t(k_dim);
  const uint8_t rep_n = uint8_t(npad >> 6);
  const uint8_t rep_t = uint8_t((nt * npad) >> 6);
  const uint8_t b_rep = uint8_t(nt * (npad >> 5));
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ int32_t* oidx = UBI(88576);
  __ubuf__ float* odst = UBF(96896);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  direct_dense32_prep_sort(nt, npad, rep_n, rep_t, b_rep);
  direct_dense32_dist_mask(nt, npad, rep_t);
  bool pc_dirty = false;
  for (int32_t t = 0; t < nt; ++t) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c <= 1) { continue; }
    int32_t nc = c - 1;
    uint64_t etm0 = ub_tmask[t * rep_n] & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
    uint64_t etm1 = (rep_n > 1 && nc > 64)
                        ? (ub_tmask[t * rep_n + 1] & ((nc >= 128) ? ~0ULL : ((1ULL << (nc - 64)) - 1ULL)))
                        : 0ULL;
    if ((etm0 | etm1) != 0ULL) {
      if (!pc_dirty) { xfer_p<PIPE_V, PIPE_S, EVENT_ID1>(); }
      TopKOps::sort_tied_runs(s_out_d + t * npad, s_out_j + t * npad, c, ki, etm0, etm1);
      pc_dirty = true;
    }
  }
  if (pc_dirty) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_out_j), ub_as<uint16_t>(s_out_j), uint8_t(nt), 1, 1, 1, 4, 8, 8);
  va_or_s(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_out_d), ub_as<uint16_t>(s_out_d), uint8_t(nt), 1, 1, 1, 4, 8, 8);
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  const int64_t ooff = (b * n_dim + row_lo) * k_dim;
  const uint16_t blks_32 = uint16_t((nt * ki) >> 3);
  gm_st_blk(idx + ooff, oidx, 0, 1, blks_32, 0, 0);
  gm_st_blk(dist + ooff, odst, 0, 1, blks_32, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void direct_dense64_bndry_tie(int32_t t, int32_t c) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ int32_t* oidx = UBI(88576);
  __ubuf__ float* odst = UBF(96896);
  Alu62::mf();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b + t * 256);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, 4, 1, 1, 8, 0);
  va_red(s_out_j, p32, p32, 4, 1, 2, 8, 0);
  Alu62::sync_v();
  va_abs_b(s_out_d, s_sc, 2);
  va_sqrt(s_out_d, s_out_d, 2);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID1>();
  TopKOps::sort_tied_runs(s_out_d, s_out_j, c, 64, ~0ULL, ~0ULL);
  for (int32_t k = 0; k < 64; ++k) {
    oidx[t * 64 + k] = int32_t(s_out_j[k]);
    odst[t * 64 + k] = s_out_d[k];
  }
}

__aicore__ static void direct_dense64_ties(__gm__ int32_t* idx, __gm__ float* dist, int64_t b, int64_t n_dim,
                                           int64_t k_dim, int32_t row_lo, int32_t nt, uint64_t cnt_pack) {
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ int32_t* oidx = UBI(88576);
  __ubuf__ float* odst = UBF(96896);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  pipe_barrier(PIPE_ALL);
  bool pc_dirty = false;
  for (int32_t t = 0; t < nt; ++t) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c <= 1) { continue; }
    int32_t nc = (c <= 64) ? (c - 1) : 63;
    uint64_t etm0 = ub_tmask[t] & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
    bool bndry_tie = (c > 64 && s_buf_b[t * 256 + 126] == s_buf_b[t * 256 + 128]);
    if (bndry_tie) {
      direct_dense64_bndry_tie(t, c);
      pc_dirty = true;
    } else if (etm0 != 0ULL) {
      TopKOps::sort_tied_runs(odst + t * 64, ub_as<uint32_t>(oidx + t * 64), (c < 64) ? c : 64, 64, etm0, 0ULL);
      pc_dirty = true;
    }
  }
  if (pc_dirty) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>();
    const int64_t ooff = (b * n_dim + row_lo) * k_dim;
    const uint16_t blks_32 = uint16_t((nt * 64) >> 3);
    gm_st_blk(idx + ooff, oidx, 0, 1, blks_32, 0, 0);
    gm_st_blk(dist + ooff, odst, 0, 1, blks_32, 0, 0);
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_dense64_sort_runs(int32_t nt, int32_t ni,
                                                                               uint64_t cnt_pack) {
  __ubuf__ float* v_d2 = UBF(42944);
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ uint32_t* c_idx_8x = UBU(51264);
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* cmp_neg = UBF(102400);
  __ubuf__ uint32_t* s_ji = UBU(108224);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(112384));
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  va_dup_b(cmp_neg, -1e38f, 1);
  m_cmp(cmp_neg);
  for (int32_t t = 0; t < nt; ++t) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c > 64) {
      va_sel_s(v_d2 + t * 128, v_d2 + t * 128, ub_as<uint8_t>(ub_am + t * 4), 2, 1, 1, 1, 8, 8, 1, 1);
    }
  }
  direct_compact_rows(nt, ni, 64, 128, cnt_pack, 64);
  for (int32_t t = 0; t < nt;) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c > 64) {
      va_sort(s_buf_a + t * 256, v_d2 + t * 128, c_idx_8x, 4);
      ++t;
    } else {
      int32_t t0 = t;
      while (t < nt && int32_t((cnt_pack >> (t * 8)) & 0xFFULL) <= 64) { ++t; }
      va_sort(s_buf_a + t0 * 256, s_sc + t0 * 64, s_ji + t0 * 64, uint8_t((t - t0) * 2));
    }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void direct_dense64_merge_runs(int32_t nt, uint64_t cnt_pack) {
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* s_buf_b = UBF(63680);
  for (int32_t t = 0; t < nt;) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c > 64) {
      direct_mrg4_4x32(s_buf_b + t * 256, s_buf_a + t * 256, 1);
      ++t;
    } else {
      int32_t t0 = t;
      while (t < nt && int32_t((cnt_pack >> (t * 8)) & 0xFFULL) <= 64) { ++t; }
      direct_mrg4_2x32(s_buf_b + t0 * 256, s_buf_a + t0 * 256, t - t0);
    }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void direct_dense64_extract_runs(int32_t nt, uint64_t cnt_pack,
                                                                                  __ubuf__ uint32_t* dst_base,
                                                                                  uint8_t mode) {
  __ubuf__ float* s_buf_b = UBF(63680);
  for (int32_t t = 0; t < nt;) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c > 64) {
      __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b + t * 256);
      va_red(dst_base + t * 64, p32, p32, 2, 1, mode, 8, 0);
      ++t;
    } else {
      int32_t t0 = t;
      while (t < nt && int32_t((cnt_pack >> (t * 8)) & 0xFFULL) <= 64) { ++t; }
      __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b + t0 * 256);
      va_red(dst_base + t0 * 64, p32, p32, uint8_t((t - t0) * 2), 1, mode, 8, 0);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_dense64_dist_store(__gm__ int32_t* idx, __gm__ float* dist,
                                                                                int64_t ooff, uint16_t blks_32,
                                                                                int32_t nt, uint8_t rep_k) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ int32_t* oidx = UBI(88576);
  __ubuf__ float* odst = UBF(96896);
  __ubuf__ float* cmp_inf = UBF(102656);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  __ubuf__ uint64_t* ub_msh1 = ub_at<uint64_t>(uint64_t(107328));
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  gm_st_blk(idx + ooff, oidx, 0, 1, blks_32, 0, 0);
  va_abs(s_out_d, odst, rep_k);
  va_gt(ub_as<uint8_t>(ub_vmask), odst, -1e36f, rep_k);
  Alu62::mc();
  m_set(0ULL, uint64_t(nt * 64));
  va_red(ub_as<uint32_t>(s_sh1), ub_as<uint32_t>(odst), ub_as<uint32_t>(ub_msh1), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_k, odst, s_sh1, s_diff);
  va_sqrt_b(s_out_d, s_out_d, rep_k);
  va_le(ub_as<uint8_t>(ub_tmask), s_diff, 0.0f, rep_k);
  m_cmp(cmp_inf);
  va_sel_s(odst, s_out_d, ub_as<uint8_t>(ub_vmask), rep_k, 1, 1, 1, 8, 8, 1, 1);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  Alu62::sync_v();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  gm_st_blk(dist + ooff, odst, 0, 1, blks_32, 0, 0);
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_vmask), 1);
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ static void direct_dense_fast(__gm__ int32_t* idx, __gm__ float* dist, int64_t b, int64_t n_dim,
                                         int64_t k_dim, int32_t row_lo, int32_t nt, int32_t npad, uint64_t cnt_pack) {
  const int32_t ki = int32_t(k_dim);
  if (ki != 64 || npad != 128) {
    direct_dense32_path(idx, dist, b, n_dim, k_dim, row_lo, nt, npad, cnt_pack);
    return;
  }
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ int32_t* oidx = UBI(88576);
  __ubuf__ float* odst = UBF(96896);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  direct_dense64_sort_runs(nt, int32_t(n_dim), cnt_pack);
  direct_dense64_merge_runs(nt, cnt_pack);
  direct_dense64_extract_runs(nt, cnt_pack, ub_as<uint32_t>(oidx), 2);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  direct_dense64_extract_runs(nt, cnt_pack, ub_as<uint32_t>(odst), 1);
  Alu62::sync_v();
  const int64_t ooff = (b * n_dim + row_lo) * k_dim;
  const uint16_t blks_32 = uint16_t((nt * 64) >> 3);
  direct_dense64_dist_store(idx, dist, ooff, blks_32, nt, uint8_t(nt));
  uint64_t any_t64 = 0ULL;
  bool any_bndry = false;
  for (int32_t t = 0; t < nt; ++t) {
    any_t64 |= (ub_tmask[t] & 0x7FFFFFFFFFFFFFFFULL);
    if (int32_t((cnt_pack >> (t * 8)) & 0xFFULL) > 64 && s_buf_b[t * 256 + 126] == s_buf_b[t * 256 + 128]) {
      any_bndry = true;
    }
  }
  if (__builtin_expect(any_t64 != 0ULL || any_bndry, 0)) {
    direct_dense64_ties(idx, dist, b, n_dim, k_dim, row_lo, nt, cnt_pack);
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_DIRECT_DENSE_H_

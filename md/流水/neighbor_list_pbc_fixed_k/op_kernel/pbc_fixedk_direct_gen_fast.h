/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_DIRECT_GEN_FAST_H_
#define PBC_FIXEDK_DIRECT_GEN_FAST_H_

#include "pbc_fixedk_direct_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void direct_gen_top_zero_fill(uint8_t rep) {
  Alu62::mf();
  va_dup(ub_as<int32_t>(UBU(76096)), int32_t(-1), rep);
  va_dup(ub_as<uint32_t>(UBF(71936)), 0x7F800000u, rep);
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_top_fallback(int32_t max_nt, int32_t stride,
                                                                              uint8_t rep, bool& cidx_rep) {
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  if (!cidx_rep) {
    direct_replicate_cidx(UBU(51264), max_nt, stride, rep);
    cidx_rep = true;
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_top32_sort_vec(int32_t nt, int32_t ni, uint8_t rep32,
                                                                                uint64_t cnt_pack) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  direct_compact_rows(nt, ni, 32, 64, cnt_pack, 32);
  va_sort(s_buf_a, s_sc, UBU(108224), uint8_t(nt));
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_a);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, uint8_t(nt), 1, 1, 8, 0);
  va_red(s_out_j, p32, p32, uint8_t(nt), 1, 2, 8, 0);
  Alu62::sync_v();
  va_abs(s_out_d, s_sc, rep32);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep32);
  va_gath(ub_as<uint32_t>(s_sh1), UBU(112640), uint32_t(reinterpret_cast<uint64_t>(s_sc)), 8, rep32);
  Alu62::sync_v();
  Alu62::s3b(rep32, s_sc, s_sh1, s_diff);
  va_le_b(ub_as<uint8_t>(ub_tmask), s_diff, 0.0f, rep32);
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_vmask), 1);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  Alu62::mf();
  va_sqrt_b(s_out_d, s_out_d, rep32);
  m_cmp(UBF(105856));
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep32, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline bool direct_gen_top32_fast(const DirectGenCfg& cfg, int64_t b,
                                                                            int32_t i0, int32_t row_lo, int32_t nt,
                                                                            uint8_t rep32, uint64_t& cnt_pack,
                                                                            bool& cidx_rep, bool& pc_dirty,
                                                                            bool& num_early, __gm__ int32_t* num) {
  __ubuf__ int32_t* out_num = UBI(105216);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  Alu62::dp(rep32, -1e38f, UBF(47104));
  va_dup(ub_as<int32_t>(UBU(108224)), int32_t(-1), rep32);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  int32_t max_cnt = direct_build_am32(i0, nt, cfg.vm0, out_num + (i0 - row_lo), cnt_pack);
  if (max_cnt > 32) { direct_restore_ub_mask(nt, 1); }
  if (cfg.single_burst) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID1>();
    gm_st_b32(num + b * cfg.n_dim + row_lo, out_num, 0, 1, uint32_t(nt * 4), 0, 0, 0, 0);
    num_early = true;
  }
  if (max_cnt == 0) {
    direct_gen_top_zero_fill(rep32);
    return true;
  }
  if (max_cnt <= 32) {
    direct_gen_top32_sort_vec(nt, cfg.ni, rep32, cnt_pack);
    uint64_t any_t32 = 0ULL;
    for (uint8_t rw = 0; rw < rep32; ++rw) { any_t32 |= (ub_tmask[rw] & 0x7FFFFFFF7FFFFFFFULL); }
    if (any_t32 != 0ULL) {
      xfer_p<PIPE_V, PIPE_S, EVENT_ID1>();
      if (direct_resolve_ties_32(nt, cnt_pack, UBF(71936), UBU(76096), ub_tmask)) { pc_dirty = true; }
    }
    return true;
  }
  direct_gen_top_fallback(cfg.max_nt, 64, 1, cidx_rep);
  return false;
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_top64_sort_vec(int32_t nt, int32_t ni, uint8_t rep64,
                                                                                uint64_t cnt_pack) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  direct_compact_rows(nt, ni, 64, 128, cnt_pack, 64);
  const uint8_t b_rep64 = uint8_t(nt * 2);
  va_sort(s_buf_a, s_sc, UBU(108224), b_rep64);
  Alu62::sync_v();
  direct_mrg4_2x32(s_buf_b, s_buf_a, nt);
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, b_rep64, 1, 1, 8, 0);
  va_red(UBU(76096), p32, p32, b_rep64, 1, 2, 8, 0);
  Alu62::sync_v();
  va_abs(s_out_d, s_sc, rep64);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep64);
  va_gath(ub_as<uint32_t>(UBF(80256)), UBU(112640), uint32_t(reinterpret_cast<uint64_t>(s_sc)), 8, rep64);
  Alu62::sync_v();
  Alu62::s3(rep64, s_sc, UBF(80256), UBF(84416));
  va_sqrt_b(s_out_d, s_out_d, rep64);
  va_le(ub_as<uint8_t>(ub_tmask), UBF(84416), 0.0f, rep64);
  m_cmp(UBF(105856));
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep64, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_vmask), 1);
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline bool direct_gen_top64_fast(const DirectGenCfg& cfg, int64_t b,
                                                                            int32_t i0, int32_t row_lo, int32_t nt,
                                                                            uint64_t& cnt_pack, bool& cidx_rep,
                                                                            bool& pc_dirty, bool& num_early,
                                                                            __gm__ int32_t* num) {
  __ubuf__ int32_t* out_num = UBI(105216);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  const uint8_t rep64 = uint8_t(nt);
  Alu62::dp(rep64, -1e38f, UBF(47104));
  va_dup(ub_as<int32_t>(UBU(108224)), int32_t(-1), rep64);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  int32_t max_cnt = direct_build_am64(i0, nt, cfg.vm0, cfg.vm1, out_num + (i0 - row_lo), cnt_pack);
  if (max_cnt > 64) { direct_restore_ub_mask(nt, 2); }
  if (cfg.single_burst) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID1>();
    gm_st_b32(num + b * cfg.n_dim + row_lo, out_num, 0, 1, uint32_t(nt * 4), 0, 0, 0, 0);
    num_early = true;
  }
  if (max_cnt == 0) {
    direct_gen_top_zero_fill(rep64);
    return true;
  }
  if (max_cnt <= 64) {
    direct_gen_top64_sort_vec(nt, cfg.ni, rep64, cnt_pack);
    uint64_t any_t64 = 0ULL;
    for (int32_t t = 0; t < nt; ++t) { any_t64 |= (ub_tmask[t] & 0x7FFFFFFFFFFFFFFFULL); }
    if (any_t64 != 0ULL && direct_resolve_ties_64(nt, cnt_pack, UBF(71936), UBU(76096), ub_tmask)) { pc_dirty = true; }
    return true;
  }
  direct_gen_top_fallback(cfg.max_nt, 128, 2, cidx_rep);
  return false;
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_full_sort_stage1(const DirectGenCfg& cfg, int32_t nt,
                                                                                  uint8_t rep_t, uint8_t b_rep) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_buf_a = UBF(55424);
  __ubuf__ float* s_buf_b = UBF(63680);
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  if (!cfg.top32_fast && !cfg.top64_fast) {
    Alu62::sync_v();
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_and(ub_as<uint16_t>(ub_mask), ub_as<uint16_t>(ub_mask), ub_as<uint16_t>(ub_at<uint64_t>(uint64_t(106368))), 1);
    Alu62::mf();
  }
  Alu62::sync_v();
  m_cmp(UBF(105728));
  va_sel_s(s_sc, UBF(42944), ub_as<uint8_t>(ub_mask), rep_t, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_sort(s_buf_a, s_sc, UBU(51264), b_rep);
  Alu62::sync_v();
  direct_mrg4_by_npad(s_buf_b, s_buf_a, nt, cfg.npad);
  Alu62::sync_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(s_buf_b);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, b_rep, 1, 1, 8, 0);
  va_red(UBU(76096), p32, p32, b_rep, 1, 2, 8, 0);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_full_sort_vec(const DirectGenCfg& cfg, int32_t nt,
                                                                               uint8_t rep_t, uint8_t b_rep) {
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(106624));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  direct_gen_full_sort_stage1(cfg, nt, rep_t, b_rep);
  va_abs(s_out_d, s_sc, rep_t);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_t);
  for (uint8_t rg = 0; rg < rep_t; ++rg) {
    va_gath(ub_as<uint32_t>(s_sh1 + rg * 64), UBU(112640), uint32_t(reinterpret_cast<uint64_t>(s_sc + rg * 64)), 8, 1);
  }
  Alu62::sync_v();
  Alu62::s3(rep_t, s_sc, s_sh1, s_diff);
  m_cmp(UBF(105984));
  va_sel_s(ub_as<float>(s_out_j), ub_as<float>(s_out_j), ub_as<uint8_t>(ub_vmask), rep_t, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(ub_as<uint8_t>(ub_tmask), s_diff, 0.0f, rep_t);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  va_sqrt_b(s_out_d, s_out_d, rep_t);
  m_cmp(UBF(105856));
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep_t, 1, 1, 1, 8, 8, 1, 1);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_full_sort_ties(const DirectGenCfg& cfg, int32_t i0,
                                                                                int32_t row_lo, int32_t nt,
                                                                                uint64_t& cnt_pack, bool& pc_dirty) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ int32_t* out_num = UBI(105216);
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  const bool need_cnt = (!cfg.top32_fast && !cfg.top64_fast);
  if (need_cnt) { cnt_pack = 0ULL; }
  for (int32_t t = 0; t < nt; ++t) {
    int32_t c = 0;
    if (need_cnt) {
      uint64_t m0 = (cfg.rep_n == 1) ? ub_mask[t] : ub_mask[2 * t];
      uint64_t m1 = (cfg.rep_n == 1) ? 0ULL : ub_mask[2 * t + 1];
      c = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
      cnt_pack |= (uint64_t(c) << (t * 8));
      out_num[(i0 - row_lo) + t] = (c < cfg.ki) ? c : cfg.ki;
    } else {
      c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    }
    if (c <= 1) { continue; }
    int32_t nc = c - 1;
    uint64_t etm0 = ub_tmask[t * cfg.rep_n] & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
    uint64_t etm1 = (cfg.rep_n > 1 && nc > 64)
                        ? (ub_tmask[t * cfg.rep_n + 1] & ((nc >= 128) ? ~0ULL : ((1ULL << (nc - 64)) - 1ULL)))
                        : 0ULL;
    if ((etm0 | etm1) != 0ULL) {
      TopKOps::sort_tied_runs(s_out_d + t * cfg.npad, s_out_j + t * cfg.npad, c, cfg.ki, etm0, etm1);
      pc_dirty = true;
    }
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_DIRECT_GEN_FAST_H_

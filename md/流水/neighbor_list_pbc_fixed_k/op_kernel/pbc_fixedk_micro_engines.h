/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_MICRO_ENGINES_H_
#define PBC_FIXEDK_MICRO_ENGINES_H_

#include "pbc_fixedk_micro_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline bool micro_s8_any_hit(uint64_t m64_0, uint32_t row_valid_mask,
                                                                       int32_t rows, int32_t r0) {
  uint64_t v_all = uint64_t(row_valid_mask) * 0x0101010101010101ULL;
  if (rows < 8) { v_all &= ((1ULL << (rows * 8)) - 1ULL); }
  v_all &= ~(0x8040201008040201ULL << r0);
  return (m64_0 & v_all) != 0ULL;
}

__aicore__ __attribute__((always_inline)) inline void micro_unit_drain_rows(const MicroUbBuf& ub, uint64_t m64_0,
                                                                            uint32_t row_valid_mask, int32_t ni,
                                                                            int32_t ki) {
  wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
  float ld[8];
  int32_t lj[8];
  for (int32_t i = 0; i < ni; ++i) {
    uint32_t rm = uint32_t(m64_0 >> (i << 3)) & row_valid_mask & ~(1u << i);
    if (rm == 0u) { continue; }
    __ubuf__ int32_t* ri = ub.out_idx + i * ki;
    __ubuf__ float* rd = ub.out_dst + i * ki;
    __ubuf__ float* row_d = ub.v_D + (i << 3);
    ub.out_num[i] = micro_emit_row(rm, ki, row_d, ri, rd, ld, lj, false);
  }
}

struct MicroUnitEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, uint64_t bnk, float r_cut) {
    if (get_subblockid() != 0) { return; }
    const int32_t ni = int32_t((bnk >> 16) & 0xFFFFULL);
    const int32_t ki = int32_t(bnk & 0xFFFFULL);
    const uint32_t row_valid_mask = (1u << ni) - 1u;
    const MicroUbBuf ub = make_micro_ub_std();
    const int32_t elems_per_b = ni * ki;
    const uint8_t init_rep = uint8_t((elems_per_b + 63) >> 6);
    gm_ld_b32(ub.ub_pos, const_cast<__gm__ float*>(pos), 0, 1, uint32_t(ni * 12), 0, 0, 0, 0);
    gm_ld_b32(ub.ub_box, const_cast<__gm__ float*>(box), 0, 1, 36u, 0, 0, 0, 0);
    sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
    micro_setup_m3(ub.ub_m3, ni);
    Alu62::mf();
    Alu62::dp(1, 0.0f, ub.v_px);
    va_dup(ub.out_idx, int32_t(-1), init_rep);
    va_dup(ub_as<uint32_t>(ub.out_dst), 0x7F800000u, init_rep);
    va_dup(ub.out_num, int32_t(0), 1);
    micro_deinterleave_pos(ub);
    micro_diff_s8(ub, 0);
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    micro_wrap_box(ub, 1);
    micro_dist_and_mask(ub, r_cut * r_cut, 1);
    const uint64_t m64_0 = ub.ub_mask[0];
    const bool any_hit = micro_s8_any_hit(m64_0, row_valid_mask, ni, 0);
    if (any_hit) { micro_unit_drain_rows(ub, m64_0, row_valid_mask, ni, ki); }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    micro_store_pair_gm(idx, dist, ub.out_idx, ub.out_dst, uint32_t(elems_per_b * 4));
    gm_st_b32(num, ub.out_num, 0, 1, uint32_t(ni * 4), 0, 0, 0, 0);
    if (!any_hit) { wait_p<PIPE_V, PIPE_S, EVENT_ID1>(); }
  }
};

__aicore__ __attribute__((always_inline)) inline bool micro_split_any_hit(uint64_t m64_0, uint64_t m64_1, bool use_s8,
                                                                          uint32_t row_valid_mask, int32_t rn,
                                                                          int32_t r0) {
  if (use_s8) { return micro_s8_any_hit(m64_0, row_valid_mask, rn, r0); }
  if (rn <= 4) {
    uint64_t v_all = uint64_t(row_valid_mask) * 0x0001000100010001ULL;
    if (rn < 4) { v_all &= ((1ULL << (rn * 16)) - 1ULL); }
    return (m64_0 & (v_all & ~(0x0008000400020001ULL << r0))) != 0ULL;
  }
  return (m64_0 | m64_1) != 0ULL;
}

__aicore__ __attribute__((always_inline)) inline void micro_split_drain_rows(const MicroUbBuf& ub, uint64_t m64_0,
                                                                             uint64_t m64_1, bool use_s8,
                                                                             uint32_t row_valid_mask, int32_t r0,
                                                                             int32_t rn, int32_t ki, int32_t stride) {
  wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
  float ld[16];
  int32_t lj[16];
  const bool pack64 = ((ki & 1) == 0);
  for (int32_t t = 0; t < rn; ++t) {
    const int32_t ii = r0 + t;
    uint64_t mw = use_s8 ? m64_0 : ((t < 4) ? m64_0 : m64_1);
    uint32_t rm = use_s8 ? uint32_t(mw >> (t << 3)) : uint32_t(mw >> ((t & 3) << 4));
    rm &= row_valid_mask & ~(1u << ii);
    if (rm == 0u) { continue; }
    __ubuf__ int32_t* ri = ub.out_idx + t * ki;
    __ubuf__ float* rd = ub.out_dst + t * ki;
    __ubuf__ float* row_d = ub.v_D + t * stride;
    ub.out_num[t] = micro_emit_row(rm, ki, row_d, ri, rd, ld, lj, pack64);
  }
}

__aicore__ __attribute__((always_inline)) inline void micro_split_load_inputs(const MicroUbBuf& ub,
                                                                              __gm__ const float* pos,
                                                                              __gm__ const float* box, int32_t ni,
                                                                              uint8_t init_rep, bool use_s8) {
  const uint32_t pbytes = uint32_t(ni * 12);
  if (((reinterpret_cast<uint64_t>(pos) | uint64_t(pbytes)) & 31ULL) != 0ULL) {
    gm_ld_b32(ub.ub_pos, const_cast<__gm__ float*>(pos), 0, 1, pbytes, 0, 0, 0, 0);
  } else {
    gm_ld_blk(ub.ub_pos, const_cast<__gm__ float*>(pos), 0, 1, uint16_t(pbytes >> 5), 0, 0);
  }
  gm_ld_b32(ub.ub_box, const_cast<__gm__ float*>(box), 0, 1, 36u, 0, 0, 0, 0);
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  micro_setup_m3(ub.ub_m3, ni);
  Alu62::mf();
  va_dup(ub.out_idx, int32_t(-1), init_rep);
  va_dup(ub_as<uint32_t>(ub.out_dst), 0x7F800000u, init_rep);
  va_dup(ub.out_num, int32_t(0), 1);
  if (!use_s8) { v3_dup(ub.v_tx + 128, 0.0f, ub.v_ty + 128, 0.0f, ub.v_tz + 128, 0.0f, 1); }
}

struct MicroSplitEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, uint64_t bnk, float r_cut) {
    const int64_t k_lim = int64_t(bnk & 0xFFFFULL);
    const int32_t wid = int32_t(get_block_idx()) * 2 + int32_t(get_subblockid());
    const int32_t wpb = int32_t(get_block_num()) * 2;
    const int32_t ni = int32_t((bnk >> 16) & 0xFFFFULL);
    const int32_t ki = int32_t(k_lim);
    const int32_t base_r = (wpb == 4) ? (ni >> 2) : (ni >> 1);
    const int32_t rem_r = ni - base_r * wpb;
    const int32_t r0 = (wid < rem_r) ? (wid * (base_r + 1)) : (rem_r * (base_r + 1) + (wid - rem_r) * base_r);
    const int32_t rn = (wid < rem_r) ? (base_r + 1) : base_r;
    if (rn <= 0) { return; }
    const bool use_s8 = (ni <= 8);
    const int32_t stride = use_s8 ? 8 : 16;
    const uint8_t vrep = use_s8 ? uint8_t(1) : uint8_t((rn + 3) >> 2);
    const uint32_t row_valid_mask = (1u << ni) - 1u;
    const MicroUbBuf ub = make_micro_ub_split();
    const int32_t elems_sub = rn * ki;
    micro_split_load_inputs(ub, pos, box, ni, uint8_t((elems_sub + 63) >> 6), use_s8);
    micro_deinterleave_pos(ub);
    if (use_s8) {
      micro_diff_s8(ub, r0 << 3);
    } else {
      micro_diff_s16(ub, r0 << 3, 1);
    }
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    micro_wrap_box(ub, vrep);
    micro_dist_and_mask(ub, r_cut * r_cut, vrep);
    const uint64_t m64_0 = ub.ub_mask[0];
    const uint64_t m64_1 = (use_s8 || rn <= 4) ? 0ULL : ub.ub_mask[1];
    const bool any_hit = micro_split_any_hit(m64_0, m64_1, use_s8, row_valid_mask, rn, r0);
    if (any_hit) { micro_split_drain_rows(ub, m64_0, m64_1, use_s8, row_valid_mask, r0, rn, ki, stride); }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    const int64_t row_off = int64_t(r0);
    micro_store_pair_gm(idx + row_off * k_lim, dist + row_off * k_lim, ub.out_idx, ub.out_dst, uint32_t(elems_sub * 4));
    gm_st_b32(num + row_off, ub.out_num, 0, 1, uint32_t(rn * 4), 0, 0, 0, 0);
    if (!any_hit) { wait_p<PIPE_V, PIPE_S, EVENT_ID1>(); }
  }
};

__aicore__ __attribute__((always_inline)) inline void micro_batch_drain_rows(const MicroUbBuf& ub,
                                                                             const uint64_t* m64, bool use_s8,
                                                                             uint32_t row_valid_mask, int32_t ni,
                                                                             int32_t ki, int32_t stride) {
  wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
  float ld[16];
  int32_t lj[16];
  const bool pack64 = ((ki & 1) == 0);
  for (int32_t i = 0; i < ni; ++i) {
    uint64_t mw = use_s8 ? m64[0] : m64[i >> 2];
    uint32_t rm = use_s8 ? uint32_t(mw >> (i << 3)) : uint32_t(mw >> ((i & 3) << 4));
    rm &= row_valid_mask & ~(1u << i);
    if (rm == 0u) { continue; }
    __ubuf__ int32_t* ri = ub.out_idx + i * ki;
    __ubuf__ float* rd = ub.out_dst + i * ki;
    __ubuf__ float* row_d = ub.v_D + i * stride;
    ub.out_num[i] = micro_emit_row(rm, ki, row_d, ri, rd, ld, lj, pack64);
  }
}

__aicore__ __attribute__((always_inline)) inline void micro_batch_load_inputs(const MicroUbBuf& ub,
                                                                              __gm__ const float* pos_b,
                                                                              __gm__ const float* box_b, int32_t ni,
                                                                              uint8_t init_rep) {
  gm_ld_b32(ub.ub_pos, const_cast<__gm__ float*>(pos_b), 0, 1, uint32_t(ni * 12), 0, 0, 0, 0);
  gm_ld_b32(ub.ub_box, const_cast<__gm__ float*>(box_b), 0, 1, 36u, 0, 0, 0, 0);
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  micro_setup_m3(ub.ub_m3, ni);
  Alu62::mf();
  Alu62::dp(1, 0.0f, ub.v_px);
  va_dup(ub.out_idx, int32_t(-1), init_rep);
  va_dup(ub_as<uint32_t>(ub.out_dst), 0x7F800000u, init_rep);
  va_dup(ub.out_num, int32_t(0), 1);
}

__aicore__ __attribute__((always_inline)) inline void micro_batch_store_gm(__gm__ int32_t* idx, __gm__ float* dist,
                                                                           __gm__ int32_t* num, const MicroUbBuf& ub,
                                                                           int64_t b, int64_t natoms, int64_t k_lim,
                                                                           int32_t ni, int32_t elems_per_b) {
  micro_store_pair_gm(idx + b * natoms * k_lim, dist + b * natoms * k_lim, ub.out_idx, ub.out_dst,
                      uint32_t(elems_per_b * 4));
  __gm__ int32_t* g_num = num + b * natoms;
  const uint32_t nbytes = uint32_t(ni * 4);
  if (((reinterpret_cast<uint64_t>(g_num) | uint64_t(nbytes)) & 31ULL) != 0ULL) {
    gm_st_b32(g_num, ub.out_num, 0, 1, nbytes, 0, 0, 0, 0);
  } else {
    gm_st_blk(g_num, ub.out_num, 0, 1, uint16_t(nbytes >> 5), 0, 0);
  }
}

struct MicroBatchEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, uint64_t bnk, float r_cut) {
    const int64_t bsz = int64_t(bnk >> 32);
    const int64_t natoms = int64_t((bnk >> 16) & 0xFFFFULL);
    const int64_t k_lim = int64_t(bnk & 0xFFFFULL);
    const int64_t b = int64_t(get_block_idx()) * 2 + int64_t(get_subblockid());
    if (b >= bsz) { return; }
    const int32_t ni = int32_t(natoms);
    const int32_t ki = int32_t(k_lim);
    const bool use_s8 = (ni <= 8);
    const int32_t stride = use_s8 ? 8 : 16;
    const uint8_t vrep = use_s8 ? uint8_t(1) : uint8_t((ni + 3) >> 2);
    const uint32_t row_valid_mask = (1u << ni) - 1u;
    const MicroUbBuf ub = make_micro_ub_std();
    const int32_t elems_per_b = ni * ki;
    micro_batch_load_inputs(ub, pos + b * natoms * 3, box + b * 9, ni, uint8_t((elems_per_b + 63) >> 6));
    micro_deinterleave_pos(ub);
    if (use_s8) {
      micro_diff_s8(ub, 0);
    } else {
      micro_diff_s16(ub, 0, 2);
    }
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    micro_wrap_box(ub, vrep);
    micro_dist_and_mask(ub, r_cut * r_cut, vrep);
    uint64_t m64[4];
    m64[0] = ub.ub_mask[0];
    m64[1] = use_s8 ? 0ULL : ub.ub_mask[1];
    m64[2] = (use_s8 || ni <= 8) ? 0ULL : ub.ub_mask[2];
    m64[3] = (use_s8 || ni <= 12) ? 0ULL : ub.ub_mask[3];
    const bool any_hit = use_s8 ? micro_s8_any_hit(m64[0], row_valid_mask, ni, 0)
                                : ((m64[0] | m64[1] | m64[2] | m64[3]) != 0ULL);
    if (any_hit) { micro_batch_drain_rows(ub, m64, use_s8, row_valid_mask, ni, ki, stride); }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    micro_batch_store_gm(idx, dist, num, ub, b, natoms, k_lim, ni, elems_per_b);
    if (!any_hit) { wait_p<PIPE_V, PIPE_S, EVENT_ID1>(); }
  }
};

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_MICRO_ENGINES_H_

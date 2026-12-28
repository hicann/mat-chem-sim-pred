/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_DIRECT_COMMON_H_
#define PBC_FIXEDK_DIRECT_COMMON_H_

#include "pbc_fixedk_core_eft.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct DirectBoxInv {
  float l[9];
  float iv[9];
  bool is_diag;
};

struct DirectScanRange {
  int64_t b0;
  int64_t b1;
  int32_t row_lo;
  int32_t row_hi;
};

struct DirectGenCfg {
  int64_t b_dim;
  int64_t n_dim;
  int64_t k_dim;
  int32_t ni;
  int32_t ki;
  int32_t npad;
  uint8_t rep_n;
  uint64_t vm0;
  uint64_t vm1;
  float rc2;
  float inf_val;
  bool top32_fast;
  bool top64_fast;
  bool single_burst;
  int32_t max_nt;
};

__aicore__ __attribute__((always_inline)) inline void direct_invert_skew_3x3(const float* l, float* iv) {
  float c0 = l[4] * l[8] - l[5] * l[7];
  float c1 = l[2] * l[7] - l[1] * l[8];
  float c2 = l[1] * l[5] - l[2] * l[4];
  float c3 = l[5] * l[6] - l[3] * l[8];
  float c4 = l[0] * l[8] - l[2] * l[6];
  float c5 = l[2] * l[3] - l[0] * l[5];
  float c6 = l[3] * l[7] - l[4] * l[6];
  float c7 = l[1] * l[6] - l[0] * l[7];
  float c8 = l[0] * l[4] - l[1] * l[3];
  float idet = safe_rcp_f32(l[0] * c0 + l[1] * c3 + l[2] * c6);
  iv[0] = c0 * idet;
  iv[1] = c1 * idet;
  iv[2] = c2 * idet;
  iv[3] = c3 * idet;
  iv[4] = c4 * idet;
  iv[5] = c5 * idet;
  iv[6] = c6 * idet;
  iv[7] = c7 * idet;
  iv[8] = c8 * idet;
}

__aicore__ __attribute__((always_inline)) inline void direct_load_box_inv(__ubuf__ const float* ub_box,
                                                                          DirectBoxInv& bx) {
  for (int32_t k = 0; k < 9; ++k) {
    bx.l[k] = ub_box[k];
    bx.iv[k] = 0.0f;
  }
  bool d0 = (bx.l[1] == 0.0f && bx.l[2] == 0.0f && bx.l[3] == 0.0f);
  bool d1 = (bx.l[5] == 0.0f && bx.l[6] == 0.0f && bx.l[7] == 0.0f);
  bx.is_diag = (d0 && d1);
  if (bx.is_diag) {
    bx.iv[0] = safe_rcp_f32(bx.l[0]);
    bx.iv[4] = safe_rcp_f32(bx.l[4]);
    bx.iv[8] = safe_rcp_f32(bx.l[8]);
  } else {
    direct_invert_skew_3x3(bx.l, bx.iv);
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_wrap_skew_apply(__ubuf__ float* v_dx,
                                                                             __ubuf__ float* v_dy,
                                                                             __ubuf__ float* v_dz,
                                                                             __ubuf__ float* v_t0,
                                                                             __ubuf__ float* v_t1,
                                                                             __ubuf__ float* v_t2, const float* l,
                                                                             const float* iv, uint8_t rep_t) {
  v3_scale_b(v_t0, v_dx, iv[0], v_t1, v_dx, iv[1], v_t2, v_dx, iv[2], rep_t);
  v3_axpy_b(v_t0, v_dy, iv[3], v_t1, v_dy, iv[4], v_t2, v_dy, iv[5], rep_t);
  v3_axpy_b(v_t0, v_dz, iv[6], v_t1, v_dz, iv[7], v_t2, v_dz, iv[8], rep_t);
  v3_rintf_b(v_t0, v_t0, v_t1, v_t1, v_t2, v_t2, rep_t);
  v3_axpy_b(v_dx, v_t0, -l[0], v_dy, v_t0, -l[1], v_dz, v_t0, -l[2], rep_t);
  v3_axpy_b(v_dx, v_t1, -l[3], v_dy, v_t1, -l[4], v_dz, v_t1, -l[5], rep_t);
  v3_axpy_b(v_dx, v_t2, -l[6], v_dy, v_t2, -l[7], v_dz, v_t2, -l[8], rep_t);
}

__aicore__ __attribute__((always_inline)) inline void direct_wrap_diag_apply(__ubuf__ float* v_dx,
                                                                             __ubuf__ float* v_dy,
                                                                             __ubuf__ float* v_dz,
                                                                             __ubuf__ float* v_t0,
                                                                             __ubuf__ float* v_t1,
                                                                             __ubuf__ float* v_t2, const float* l,
                                                                             const float* iv, uint8_t rep_t) {
  v3_scale_b(v_t0, v_dx, iv[0], v_t1, v_dy, iv[4], v_t2, v_dz, iv[8], rep_t);
  v3_rintf_b(v_t0, v_t0, v_t1, v_t1, v_t2, v_t2, rep_t);
  v3_axpy_b(v_dx, v_t0, -l[0], v_dy, v_t1, -l[4], v_dz, v_t2, -l[8], rep_t);
}

__aicore__ static void direct_wrap_skew(__ubuf__ float* v_dx, __ubuf__ float* v_dy, __ubuf__ float* v_dz,
                                        __ubuf__ float* v_t0, __ubuf__ float* v_t1, __ubuf__ float* v_t2, float l0,
                                        float l1, float l2, float l3, float l4, float l5, float l6, float l7,
                                        float l8, uint8_t rep_t) {
  float l[9] = {l0, l1, l2, l3, l4, l5, l6, l7, l8};
  float iv[9];
  direct_invert_skew_3x3(l, iv);
  Alu62::sync_v();
  direct_wrap_skew_apply(v_dx, v_dy, v_dz, v_t0, v_t1, v_t2, l, iv, rep_t);
}

__aicore__ __attribute__((always_inline)) inline void direct_wrap_pbc(const DirectBoxInv& bx, __ubuf__ float* v_dx,
                                                                      __ubuf__ float* v_dy, __ubuf__ float* v_dz,
                                                                      __ubuf__ float* v_t0, __ubuf__ float* v_t1,
                                                                      __ubuf__ float* v_t2, uint8_t rep_t) {
  if (bx.is_diag) {
    direct_wrap_diag_apply(v_dx, v_dy, v_dz, v_t0, v_t1, v_t2, bx.l, bx.iv, rep_t);
  } else {
    direct_wrap_skew_apply(v_dx, v_dy, v_dz, v_t0, v_t1, v_t2, bx.l, bx.iv, rep_t);
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_mrg4_2x32(__ubuf__ float* dst, __ubuf__ float* src,
                                                                       int32_t nt) {
  for (int32_t t = 0; t < nt; ++t) {
    __ubuf__ float* base = src + t * 128;
    __ubuf__ float* a1[4] = {base, base + 64, base, base};
    va_mrg4(dst + t * 128, a1, pack_mrg_lens(32, 32, 0, 0), pack_mrg_cfg(1, 0x3));
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_mrg4_4x32(__ubuf__ float* dst, __ubuf__ float* src,
                                                                       int32_t nt) {
  for (int32_t t = 0; t < nt; ++t) {
    __ubuf__ float* base = src + t * 256;
    __ubuf__ float* a1[4] = {base, base + 64, base + 128, base + 192};
    va_mrg4(dst + t * 256, a1, pack_mrg_lens(32, 32, 32, 32), pack_mrg_cfg(1, 0xF));
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_mrg4_by_npad(__ubuf__ float* dst, __ubuf__ float* src,
                                                                          int32_t nt, int32_t npad) {
  if (npad == 64) {
    direct_mrg4_2x32(dst, src, nt);
  } else {
    direct_mrg4_4x32(dst, src, nt);
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_replicate_cidx(__ubuf__ uint32_t* c_idx_8x,
                                                                            int32_t max_nt, int32_t stride,
                                                                            uint8_t rep) {
  for (int32_t t = 1; t < max_nt; ++t) {
    va_or(ub_as<uint16_t>(c_idx_8x + t * stride), ub_as<uint16_t>(c_idx_8x), ub_as<uint16_t>(c_idx_8x), rep);
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_self_mask_fill(int32_t row_base, int32_t nt, uint64_t vm0,
                                                                            uint64_t vm1, uint8_t rep_n,
                                                                            __ubuf__ uint64_t* ub_self) {
  for (int32_t t = 0; t < nt; ++t) {
    const int32_t ii = row_base + t;
    uint64_t m0 = vm0;
    uint64_t m1 = vm1;
    if (ii < 64) {
      m0 &= ~(1ULL << ii);
    } else {
      m1 &= ~(1ULL << (ii - 64));
    }
    if (rep_n == 1) {
      ub_self[t] = m0;
    } else {
      ub_self[2 * t] = m0;
      ub_self[2 * t + 1] = m1;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t direct_build_am32(int32_t row_base, int32_t nt, uint64_t vm0,
                                                                           __ubuf__ int32_t* out_num,
                                                                           uint64_t& cnt_pack) {
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(112384));
  int32_t max_cnt = 0;
  cnt_pack = 0ULL;
  for (int32_t t = 0; t < nt; ++t) {
    const int32_t ii = row_base + t;
    uint64_t m0 = (ub_mask[t] & vm0) & ~(1ULL << ii);
    ub_am[t * 4 + 0] = m0;
    int32_t c = int32_t(popcnt64(m0));
    cnt_pack |= (uint64_t(c) << (t * 8));
    out_num[t] = (c < 32) ? c : 32;
    max_cnt = (c > max_cnt) ? c : max_cnt;
  }
  return max_cnt;
}

__aicore__ __attribute__((always_inline)) inline int32_t direct_build_am64(int32_t row_base, int32_t nt, uint64_t vm0,
                                                                           uint64_t vm1, __ubuf__ int32_t* out_num,
                                                                           uint64_t& cnt_pack) {
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(112384));
  int32_t max_cnt = 0;
  cnt_pack = 0ULL;
  for (int32_t t = 0; t < nt; ++t) {
    const int32_t ii = row_base + t;
    uint64_t m0 = ub_mask[2 * t + 0] & vm0;
    uint64_t m1 = ub_mask[2 * t + 1] & vm1;
    if (ii < 64) {
      m0 &= ~(1ULL << ii);
    } else {
      m1 &= ~(1ULL << (ii - 64));
    }
    ub_am[t * 4 + 0] = m0;
    ub_am[t * 4 + 1] = m1;
    int32_t c = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
    cnt_pack |= (uint64_t(c) << (t * 8));
    out_num[t] = (c < 64) ? c : 64;
    max_cnt = (c > max_cnt) ? c : max_cnt;
  }
  return max_cnt;
}

__aicore__ __attribute__((always_inline)) inline void direct_restore_ub_mask(int32_t nt, uint8_t rep_n) {
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(uint64_t(106112));
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(112384));
  if (rep_n == 1) {
    for (int32_t t = 0; t < nt; ++t) {
      ub_mask[t] = ub_am[t * 4 + 0];
    }
  } else {
    for (int32_t t = 0; t < nt; ++t) {
      ub_mask[2 * t + 0] = ub_am[t * 4 + 0];
      ub_mask[2 * t + 1] = ub_am[t * 4 + 1];
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_compact_rows(int32_t nt, int32_t ni, int32_t k_stride,
                                                                          int32_t n_stride, uint64_t cnt_pack,
                                                                          int32_t max_c_incl) {
  __ubuf__ float* v_d2 = UBF(42944);
  __ubuf__ float* s_sc = UBF(47104);
  __ubuf__ uint32_t* c_idx_8x = UBU(51264);
  __ubuf__ uint32_t* s_ji = UBU(108224);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(uint64_t(112384));
  Alu62::mc();
  m_set(0ULL, uint64_t(ni));
  for (int32_t t = 0; t < nt; ++t) {
    int32_t c = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c > 0 && c <= max_c_incl) {
      __ubuf__ uint32_t* mk = ub_as<uint32_t>(ub_am + t * 4);
      va_red(ub_as<uint32_t>(s_sc + t * k_stride), ub_as<uint32_t>(v_d2 + t * n_stride), mk, 1, 1, 0, 8, 8);
      va_red(s_ji + t * k_stride, c_idx_8x, mk, 1, 1, 0, 8, 8);
    }
  }
  Alu62::sync_v();
  Alu62::mf();
}

__aicore__ __attribute__((always_inline)) inline bool direct_tie_slot32(int32_t slot, uint64_t tw_bits,
                                                                        uint64_t cnt_pack, __ubuf__ float* s_out_d,
                                                                        __ubuf__ uint32_t* s_out_j) {
  int32_t c = int32_t((cnt_pack >> (slot * 8)) & 0xFFULL);
  if (c <= 1) { return false; }
  uint64_t etm = tw_bits & ((1ULL << (c - 1)) - 1ULL);
  if (etm == 0ULL) { return false; }
  TopKOps::sort_tied_runs(s_out_d + slot * 32, s_out_j + slot * 32, c, 32, etm, 0ULL);
  return true;
}

__aicore__ __attribute__((always_inline)) inline bool direct_resolve_ties_32(int32_t nt, uint64_t cnt_pack,
                                                                             __ubuf__ float* s_out_d,
                                                                             __ubuf__ uint32_t* s_out_j,
                                                                             __ubuf__ uint64_t* ub_tmask) {
  bool pc_dirty = false;
  for (int32_t t = 0; t < nt; t += 2) {
    uint64_t tw = ub_tmask[t >> 1] & 0x7FFFFFFF7FFFFFFFULL;
    if (tw == 0ULL) { continue; }
    if (direct_tie_slot32(t, tw, cnt_pack, s_out_d, s_out_j)) { pc_dirty = true; }
    if (t + 1 < nt && direct_tie_slot32(t + 1, tw >> 32, cnt_pack, s_out_d, s_out_j)) { pc_dirty = true; }
  }
  return pc_dirty;
}

__aicore__ __attribute__((always_inline)) inline bool direct_resolve_ties_64(int32_t nt, uint64_t cnt_pack,
                                                                             __ubuf__ float* s_out_d,
                                                                             __ubuf__ uint32_t* s_out_j,
                                                                             __ubuf__ uint64_t* ub_tmask) {
  bool pc_dirty = false;
  for (int32_t t = 0; t < nt; ++t) {
    uint64_t tw = ub_tmask[t] & 0x7FFFFFFFFFFFFFFFULL;
    if (tw == 0ULL) { continue; }
    int32_t c0 = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    if (c0 <= 1) { continue; }
    int32_t nc = c0 - 1;
    uint64_t etm = tw & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
    if (etm != 0ULL) {
      TopKOps::sort_tied_runs(s_out_d + t * 64, s_out_j + t * 64, c0, 64, etm, 0ULL);
      pc_dirty = true;
    }
  }
  return pc_dirty;
}

__aicore__ inline void direct_zero_fill(__gm__ int32_t* idx, __gm__ float* dist, int64_t ooff, uint16_t blks_32,
                                        uint8_t rep_k) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  Alu62::mf();
  va_dup(ub_as<int32_t>(s_out_j), int32_t(-1), rep_k);
  va_dup(ub_as<uint32_t>(s_out_d), 0x7F800000u, rep_k);
  xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  gm_st_blk(idx + ooff, ub_as<int32_t>(s_out_j), 0, 1, blks_32, 0, 0);
  gm_st_blk(dist + ooff, s_out_d, 0, 1, blks_32, 0, 0);
}

__aicore__ static void direct_tie_fixup(__gm__ int32_t* idx, __gm__ float* dist, int64_t ooff, uint16_t blks_32,
                                        int32_t nt, bool top32_fast, uint64_t cnt_pack) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(106880));
  pipe_barrier(PIPE_ALL);
  bool pc_dirty = top32_fast ? direct_resolve_ties_32(nt, cnt_pack, s_out_d, s_out_j, ub_tmask)
                             : direct_resolve_ties_64(nt, cnt_pack, s_out_d, s_out_j, ub_tmask);
  if (__builtin_expect(pc_dirty, 0)) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>();
    gm_st_blk(idx + ooff, ub_as<int32_t>(s_out_j), 0, 1, blks_32, 0, 0);
    gm_st_blk(dist + ooff, s_out_d, 0, 1, blks_32, 0, 0);
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_DIRECT_COMMON_H_

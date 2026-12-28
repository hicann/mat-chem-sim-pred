/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABA_EFT_H_
#define PBC_FIXEDK_SLABA_EFT_H_

#include "pbc_fixedk_slaba_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_eft_ts3(
    __ubuf__ float* s0, __ubuf__ float* s1, __ubuf__ float* s2, uint8_t rep) {
  va_add(slaba_ws(1), slaba_ws(15), s0, rep);
  va_add(slaba_ws(3), slaba_ws(16), s1, rep);
  va_add(slaba_ws(5), slaba_ws(17), s2, rep);
  bar_v();
  va_sub(slaba_ws(18), slaba_ws(1), slaba_ws(15), rep);
  va_sub(slaba_ws(19), slaba_ws(3), slaba_ws(16), rep);
  va_sub(slaba_ws(20), slaba_ws(5), slaba_ws(17), rep);
  bar_v();
  va_sub(slaba_ws(7), slaba_ws(1), slaba_ws(18), rep);
  va_sub(slaba_ws(8), slaba_ws(3), slaba_ws(19), rep);
  va_sub(slaba_ws(0), slaba_ws(5), slaba_ws(20), rep);
  va_sub(s0, s0, slaba_ws(18), rep);
  va_sub(s1, s1, slaba_ws(19), rep);
  va_sub(s2, s2, slaba_ws(20), rep);
  bar_v();
  va_sub(slaba_ws(7), slaba_ws(15), slaba_ws(7), rep);
  va_sub(slaba_ws(8), slaba_ws(16), slaba_ws(8), rep);
  va_sub(slaba_ws(0), slaba_ws(17), slaba_ws(0), rep);
  va_add(slaba_ws(2), slaba_ws(2), s0, rep);
  va_add(slaba_ws(4), slaba_ws(4), s1, rep);
  va_add(slaba_ws(6), slaba_ws(6), s2, rep);
  bar_v();
  va_add(slaba_ws(2), slaba_ws(2), slaba_ws(7), rep);
  va_add(slaba_ws(4), slaba_ws(4), slaba_ws(8), rep);
  va_add(slaba_ws(6), slaba_ws(6), slaba_ws(0), rep);
  va_bias(slaba_ws(15), slaba_ws(1), 0.0f, rep);
  va_bias(slaba_ws(16), slaba_ws(3), 0.0f, rep);
  va_bias(slaba_ws(17), slaba_ws(5), 0.0f, rep);
  bar_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_ts1(
    __ubuf__ float* rh, __ubuf__ float* rl, __ubuf__ float* s, uint8_t rep) {
  va_add_b(slaba_ws(1), rh, s, rep);
  va_sub(slaba_ws(18), slaba_ws(1), rh, rep);
  bar_v();
  va_sub(slaba_ws(7), slaba_ws(1), slaba_ws(18), rep);
  va_sub(s, s, slaba_ws(18), rep);
  bar_v();
  va_sub(slaba_ws(7), rh, slaba_ws(7), rep);
  va_add(rl, rl, s, rep);
  bar_v();
  va_add(rl, rl, slaba_ws(7), rep);
  va_bias(rh, slaba_ws(1), 0.0f, rep);
  bar_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_tp1(
    __ubuf__ float* rh, __ubuf__ float* rl, __ubuf__ float* sh, float cc, uint8_t rep) {
  float cs = 4097.0f * cc;
  float ch = cs - (cs - cc);
  float cl = cc - ch;
  va_scale(slaba_ws(9), sh, cc, rep);
  va_scale(slaba_ws(1), sh, ch, rep);
  va_scale(slaba_ws(18), sh, cl, rep);
  bar_v();
  va_sub(slaba_ws(1), slaba_ws(1), slaba_ws(9), rep);
  bar_v();
  va_add(slaba_ws(1), slaba_ws(1), slaba_ws(18), rep);
  bar_v();
  va_add(rl, rl, slaba_ws(1), rep);
  bar_v();
  slaba_eft_ts1(rh, rl, slaba_ws(9), rep);
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_gen_exact(
    const float* L, bool is_diag_l, bool is_ltri_l, uint8_t rep) {
  __ubuf__ float* b_sx = UBF(63552);
  __ubuf__ float* b_sy = UBF(65664);
  __ubuf__ float* b_sz = UBF(67776);
  if (!(is_diag_l || is_ltri_l)) {
    __ubuf__ float* sh_a[3] = {b_sx, b_sy, b_sz};
    for (int r = 0; r < 3; ++r) {
      float c0 = L[r * 3 + 0];
      float c1 = L[r * 3 + 1];
      float c2 = L[r * 3 + 2];
      if (c0 == 0.0f && c1 == 0.0f && c2 == 0.0f) { continue; }
      v3_scale_b(slaba_ws(9), sh_a[r], -c0, slaba_ws(11), sh_a[r], -c1, slaba_ws(13), sh_a[r], -c2, rep);
      slaba_eft_ts3(slaba_ws(9), slaba_ws(11), slaba_ws(13), rep);
    }
    return;
  }
  v3_scale_b(slaba_ws(9), b_sx, -L[0], slaba_ws(11), b_sy, -L[4], slaba_ws(13), b_sz, -L[8], rep);
  slaba_eft_ts3(slaba_ws(9), slaba_ws(11), slaba_ws(13), rep);
  if (is_diag_l) { return; }
  if (L[3] != 0.0f) {
    va_scale_b(slaba_ws(9), b_sy, -L[3], rep);
    slaba_eft_ts1(slaba_ws(15), slaba_ws(2), slaba_ws(9), rep);
  }
  if (L[7] != 0.0f) {
    va_scale_b(slaba_ws(11), b_sz, -L[7], rep);
    slaba_eft_ts1(slaba_ws(16), slaba_ws(4), slaba_ws(11), rep);
  }
  if (L[6] != 0.0f) {
    va_scale_b(slaba_ws(9), b_sz, -L[6], rep);
    slaba_eft_ts1(slaba_ws(15), slaba_ws(2), slaba_ws(9), rep);
  }
}

__aicore__ static void slab_eft_generic(const float* L, bool is_diag_l, bool is_ltri_l, bool exact_prod, uint8_t rep) {
  __ubuf__ float* b_pix = UBF(50880);
  __ubuf__ float* b_piy = UBF(52992);
  __ubuf__ float* b_piz = UBF(55104);
  __ubuf__ float* b_pjx = UBF(57216);
  __ubuf__ float* b_pjy = UBF(59328);
  __ubuf__ float* b_pjz = UBF(61440);
  v3_sub_b(slaba_ws(15), b_pix, b_pjx, slaba_ws(16), b_piy, b_pjy, slaba_ws(17), b_piz, b_pjz, rep);
  v3_sub_b(slaba_ws(18), slaba_ws(15), b_pix, slaba_ws(19), slaba_ws(16), b_piy, slaba_ws(20), slaba_ws(17), b_piz,
           rep);
  v3_sub(slaba_ws(7), slaba_ws(15), slaba_ws(18), slaba_ws(8), slaba_ws(16), slaba_ws(19), slaba_ws(0), slaba_ws(17),
         slaba_ws(20), rep);
  v3_add_b(slaba_ws(1), b_pjx, slaba_ws(18), slaba_ws(3), b_pjy, slaba_ws(19), slaba_ws(5), b_pjz, slaba_ws(20), rep);
  v3_sub_b(slaba_ws(7), b_pix, slaba_ws(7), slaba_ws(8), b_piy, slaba_ws(8), slaba_ws(0), b_piz, slaba_ws(0), rep);
  v3_sub_b(slaba_ws(2), slaba_ws(7), slaba_ws(1), slaba_ws(4), slaba_ws(8), slaba_ws(3), slaba_ws(6), slaba_ws(0),
           slaba_ws(5), rep);
  if (!exact_prod) {
    __ubuf__ float* sh_a[3] = {UBF(63552), UBF(65664), UBF(67776)};
    __ubuf__ float* rh_a[3] = {slaba_ws(15), slaba_ws(16), slaba_ws(17)};
    __ubuf__ float* rl_a[3] = {slaba_ws(2), slaba_ws(4), slaba_ws(6)};
    for (int r = 0; r < 3; ++r) {
      for (int ax = 0; ax < 3; ++ax) {
        float cc = -L[r * 3 + ax];
        if (cc != 0.0f) { slaba_eft_tp1(rh_a[ax], rl_a[ax], sh_a[r], cc, rep); }
      }
    }
  } else {
    slaba_eft_gen_exact(L, is_diag_l, is_ltri_l, rep);
  }
  v3_dup(slaba_ws(7), 0.0f, slaba_ws(8), 0.0f, slaba_ws(0), 0.0f, rep);
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_ltri_fast(const float* L, uint8_t rep) {
  __ubuf__ float* b_pix = UBF(50880);
  __ubuf__ float* b_piy = UBF(52992);
  __ubuf__ float* b_piz = UBF(55104);
  __ubuf__ float* b_pjx = UBF(57216);
  __ubuf__ float* b_pjy = UBF(59328);
  __ubuf__ float* b_pjz = UBF(61440);
  __ubuf__ float* b_sx = UBF(63552);
  __ubuf__ float* b_sy = UBF(65664);
  __ubuf__ float* b_sz = UBF(67776);
  v3_sub(slaba_ws(1), b_pix, b_pjx, slaba_ws(3), b_piy, b_pjy, slaba_ws(5), b_piz, b_pjz, rep);
  v3_scale_b(slaba_ws(9), b_sx, -L[0], slaba_ws(11), b_sy, -L[4], slaba_ws(13), b_sz, -L[8], rep);
  v3_sub(slaba_ws(18), slaba_ws(1), b_pix, slaba_ws(19), slaba_ws(3), b_piy, slaba_ws(20), slaba_ws(5), b_piz, rep);
  if (L[3] != 0.0f) { va_axpy(slaba_ws(9), b_sy, -L[3], rep); }
  if (L[7] != 0.0f) { va_axpy(slaba_ws(11), b_sz, -L[7], rep); }
  Alu62::sync_v();
  v3_sub(slaba_ws(7), slaba_ws(1), slaba_ws(18), slaba_ws(8), slaba_ws(3), slaba_ws(19), slaba_ws(0), slaba_ws(5),
         slaba_ws(20), rep);
  v3_add(slaba_ws(15), b_pjx, slaba_ws(18), slaba_ws(16), b_pjy, slaba_ws(19), slaba_ws(17), b_pjz, slaba_ws(20), rep);
  if (L[6] != 0.0f) { va_axpy(slaba_ws(9), b_sz, -L[6], rep); }
  Alu62::sync_v();
  v3_sub_b(slaba_ws(7), b_pix, slaba_ws(7), slaba_ws(8), b_piy, slaba_ws(8), slaba_ws(0), b_piz, slaba_ws(0), rep);
  v3_sub(slaba_ws(2), slaba_ws(7), slaba_ws(15), slaba_ws(4), slaba_ws(8), slaba_ws(16), slaba_ws(6), slaba_ws(0),
         slaba_ws(17), rep);
  v3_add_b(slaba_ws(15), slaba_ws(1), slaba_ws(9), slaba_ws(16), slaba_ws(3), slaba_ws(11), slaba_ws(17), slaba_ws(5),
           slaba_ws(13), rep);
  v3_sub_b(slaba_ws(18), slaba_ws(15), slaba_ws(1), slaba_ws(19), slaba_ws(16), slaba_ws(3), slaba_ws(20), slaba_ws(17),
           slaba_ws(5), rep);
  v3_sub(slaba_ws(7), slaba_ws(15), slaba_ws(18), slaba_ws(8), slaba_ws(16), slaba_ws(19), slaba_ws(0), slaba_ws(17),
         slaba_ws(20), rep);
  v3_sub_b(slaba_ws(9), slaba_ws(9), slaba_ws(18), slaba_ws(11), slaba_ws(11), slaba_ws(19), slaba_ws(13), slaba_ws(13),
           slaba_ws(20), rep);
  v3_sub(slaba_ws(7), slaba_ws(1), slaba_ws(7), slaba_ws(8), slaba_ws(3), slaba_ws(8), slaba_ws(0), slaba_ws(5),
         slaba_ws(0), rep);
  v3_add(slaba_ws(2), slaba_ws(2), slaba_ws(9), slaba_ws(4), slaba_ws(4), slaba_ws(11), slaba_ws(6), slaba_ws(6),
         slaba_ws(13), rep);
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_sq_sum(uint8_t rep) {
  v3_mul(slaba_ws(9), slaba_ws(15), slaba_ws(15), slaba_ws(11), slaba_ws(16), slaba_ws(16), slaba_ws(13), slaba_ws(17),
         slaba_ws(17), rep);
  v3_scale_b(slaba_ws(1), slaba_ws(15), 4097.0f, slaba_ws(3), slaba_ws(16), 4097.0f, slaba_ws(5), slaba_ws(17), 4097.0f,
             rep);
  v3_add(slaba_ws(2), slaba_ws(2), slaba_ws(7), slaba_ws(4), slaba_ws(4), slaba_ws(8), slaba_ws(6), slaba_ws(6),
         slaba_ws(0), rep);
  v3_sub_b(slaba_ws(18), slaba_ws(1), slaba_ws(15), slaba_ws(19), slaba_ws(3), slaba_ws(16), slaba_ws(20), slaba_ws(5),
           slaba_ws(17), rep);
  v3_mul(slaba_ws(10), slaba_ws(15), slaba_ws(2), slaba_ws(12), slaba_ws(16), slaba_ws(4), slaba_ws(14), slaba_ws(17),
         slaba_ws(6), rep);
  v3_sub_b(slaba_ws(7), slaba_ws(1), slaba_ws(18), slaba_ws(8), slaba_ws(3), slaba_ws(19), slaba_ws(0), slaba_ws(5),
           slaba_ws(20), rep);
  v3_scale(slaba_ws(10), slaba_ws(10), 2.0f, slaba_ws(12), slaba_ws(12), 2.0f, slaba_ws(14), slaba_ws(14), 2.0f, rep);
  v3_sub_b(slaba_ws(18), slaba_ws(15), slaba_ws(7), slaba_ws(19), slaba_ws(16), slaba_ws(8), slaba_ws(20), slaba_ws(17),
           slaba_ws(0), rep);
  v3_mul(slaba_ws(1), slaba_ws(7), slaba_ws(7), slaba_ws(3), slaba_ws(8), slaba_ws(8), slaba_ws(5), slaba_ws(0),
         slaba_ws(0), rep);
  v3_mul_b(slaba_ws(7), slaba_ws(7), slaba_ws(18), slaba_ws(8), slaba_ws(8), slaba_ws(19), slaba_ws(0), slaba_ws(0),
           slaba_ws(20), rep);
  v3_mla(slaba_ws(10), slaba_ws(18), slaba_ws(18), slaba_ws(12), slaba_ws(19), slaba_ws(19), slaba_ws(14), slaba_ws(20),
         slaba_ws(20), rep);
  v3_sub(slaba_ws(1), slaba_ws(1), slaba_ws(9), slaba_ws(3), slaba_ws(3), slaba_ws(11), slaba_ws(5), slaba_ws(5),
         slaba_ws(13), rep);
  v3_scale_b(slaba_ws(7), slaba_ws(7), 2.0f, slaba_ws(8), slaba_ws(8), 2.0f, slaba_ws(0), slaba_ws(0), 2.0f, rep);
  v3_add(slaba_ws(1), slaba_ws(1), slaba_ws(7), slaba_ws(3), slaba_ws(3), slaba_ws(8), slaba_ws(5), slaba_ws(5),
         slaba_ws(0), rep);
  va_add_b(slaba_ws(7), slaba_ws(9), slaba_ws(11), rep);
  v3_add(slaba_ws(10), slaba_ws(10), slaba_ws(1), slaba_ws(12), slaba_ws(12), slaba_ws(3), slaba_ws(14), slaba_ws(14),
         slaba_ws(5), rep);
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_sum3(uint8_t rep) {
  va_sub_b(slaba_ws(15), slaba_ws(7), slaba_ws(9), rep);
  va_sub(slaba_ws(16), slaba_ws(7), slaba_ws(15), rep);
  va_sub(slaba_ws(17), slaba_ws(11), slaba_ws(15), rep);
  va_add(slaba_ws(8), slaba_ws(10), slaba_ws(12), rep);
  va_add_b(slaba_ws(1), slaba_ws(7), slaba_ws(13), rep);
  va_sub(slaba_ws(16), slaba_ws(9), slaba_ws(16), rep);
  va_add(slaba_ws(8), slaba_ws(8), slaba_ws(14), rep);
  va_sub_b(slaba_ws(18), slaba_ws(1), slaba_ws(7), rep);
  va_add(slaba_ws(16), slaba_ws(16), slaba_ws(17), rep);
  va_sub(slaba_ws(19), slaba_ws(1), slaba_ws(18), rep);
  va_sub_b(slaba_ws(20), slaba_ws(13), slaba_ws(18), rep);
  va_add(slaba_ws(8), slaba_ws(8), slaba_ws(16), rep);
  va_sub_b(slaba_ws(19), slaba_ws(7), slaba_ws(19), rep);
  va_add_b(slaba_ws(19), slaba_ws(19), slaba_ws(20), rep);
  va_add_b(slaba_ws(8), slaba_ws(8), slaba_ws(19), rep);
}

__aicore__ __attribute__((always_inline)) inline void slaba_eft_reduce_sqrt(float rc2_h, float rc2_l, uint8_t rep) {
  __ubuf__ uint8_t* mask_out = UBB(185664);
  slaba_eft_sum3(rep);
  va_add_b(slaba_ws(7), slaba_ws(1), slaba_ws(8), rep);
  va_sub(slaba_ws(15), slaba_ws(7), slaba_ws(1), rep);
  va_sqrt(slaba_ws(0), slaba_ws(7), rep);
  va_bias_b(slaba_ws(19), slaba_ws(7), -rc2_h, rep);
  va_sub(slaba_ws(8), slaba_ws(8), slaba_ws(15), rep);
  va_mul(slaba_ws(16), slaba_ws(0), slaba_ws(0), rep);
  va_scale(slaba_ws(17), slaba_ws(0), 4097.0f, rep);
  va_maxs(slaba_ws(18), slaba_ws(0), 1e-15f, rep);
  Alu62::sync_v();
  va_bias(slaba_ws(12), slaba_ws(8), -rc2_l, rep);
  va_sub(slaba_ws(13), slaba_ws(17), slaba_ws(0), rep);
  va_sub(slaba_ws(20), slaba_ws(7), slaba_ws(16), rep);
  va_scale_b(slaba_ws(18), slaba_ws(18), 2.0f, rep);
  va_add(slaba_ws(19), slaba_ws(19), slaba_ws(12), rep);
  va_sub(slaba_ws(9), slaba_ws(17), slaba_ws(13), rep);
  va_add_b(slaba_ws(20), slaba_ws(20), slaba_ws(8), rep);
  va_lt(mask_out, slaba_ws(19), 0.0f, rep);
  va_sub_b(slaba_ws(11), slaba_ws(0), slaba_ws(9), rep);
  v3_mul_b(slaba_ws(17), slaba_ws(9), slaba_ws(9), slaba_ws(19), slaba_ws(9), slaba_ws(11), slaba_ws(9), slaba_ws(11),
           slaba_ws(11), rep);
  va_sub(slaba_ws(17), slaba_ws(17), slaba_ws(16), rep);
  va_scale(slaba_ws(19), slaba_ws(19), 2.0f, rep);
  va_sub_b(slaba_ws(20), slaba_ws(20), slaba_ws(9), rep);
  va_add_b(slaba_ws(17), slaba_ws(17), slaba_ws(19), rep);
  va_sub_b(slaba_ws(20), slaba_ws(20), slaba_ws(17), rep);
  va_div_s(slaba_ws(17), slaba_ws(20), slaba_ws(18), rep, 1, 1, 1, 8, 8, 8);
  Alu62::sync_v();
  va_add_b(slaba_ws(0), slaba_ws(0), slaba_ws(17), rep);
}

__aicore__ static __attribute__((always_inline)) inline void slab_eft_ltri_core(const float* L, bool is_diag_l,
                                                                                bool is_ltri_l, bool fast_col,
                                                                                bool exact_prod, float rc2_h,
                                                                                float rc2_l, uint8_t rep) {
  Alu62::mf();
  if (!(is_ltri_l && fast_col)) {
    slab_eft_generic(L, is_diag_l, is_ltri_l, exact_prod, rep);
  } else {
    slaba_eft_ltri_fast(L, rep);
  }
  slaba_eft_sq_sum(rep);
  slaba_eft_reduce_sqrt(rc2_h, rc2_l, rep);
}

__aicore__ static void slab_lean_eft_path(float L0, float L3, float L4, float L6, float L7, float L8, float rc2_h,
                                          float rc2_l, uint8_t rke, uint32_t flags) {
  float L_eft[9] = {L0, 0.0f, 0.0f, L3, L4, 0.0f, L6, L7, L8};
  eft_pairs_engine(UBF(74112), ub_at<uint64_t>(185664ULL), UBF(50880), UBF(52992), UBF(55104), UBF(57216), UBF(59328),
                   UBF(61440), UBF(63552), UBF(65664), UBF(67776), L_eft, rc2_h, rc2_l, rke, 0, (flags & 1u) != 0u,
                   (flags & 2u) != 0u);
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_lean_gen_red_shifts(
    int32_t ni, int32_t r0, int32_t nr, uint8_t rke, const int32_t* sp_cnt) {
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(186176ULL);
  Alu62::mf();
  v3_dup(UBF(63552), 0.0f, UBF(65664), 0.0f, UBF(67776), 0.0f, rke);
  va_dup_b(ub_as<int32_t>(b_ji), int32_t(0), rke);
  Alu62::mc();
  m_set(0ULL, uint64_t(ni));
  for (int32_t t = 0; t < nr; ++t) {
    const int32_t tr = r0 + t;
    if (sp_cnt[tr] > 0) {
      const int32_t eoff = t * 32;
      __ubuf__ uint32_t* mk = ub_as<uint32_t>(ub_am + tr * 4);
      va_red(UBU(63552) + eoff, ub_as<uint32_t>(UBF(9280) + tr * 128), mk, 1, 1, 0, 8, 8);
      va_red(UBU(65664) + eoff, ub_as<uint32_t>(UBF(21632) + tr * 128), mk, 1, 1, 0, 8, 8);
      va_red(UBU(67776) + eoff, ub_as<uint32_t>(UBF(33984) + tr * 128), mk, 1, 1, 0, 8, 8);
      va_red(b_ji + eoff, UBU(8704), mk, 1, 1, 0, 8, 8);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_gen_gather(
    int32_t ni, int32_t row_lo, int32_t r0, int32_t nr, uint8_t rke, const int32_t* sp_cnt, bool did_wrap) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ uint32_t* b_joff = UBU(72000);
  slaba_lean_gen_red_shifts(ni, r0, nr, rke, sp_cnt);
  const int32_t se = int32_t(rke) * 64;
  const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
  __ubuf__ float* px_l = UBF(192192);
  __ubuf__ float* py_l = UBF(192704);
  __ubuf__ float* pz_l = UBF(193216);
  __ubuf__ float* e_pl0 = ws_eft + 10 * sse;
  __ubuf__ float* e_pl1 = ws_eft + 12 * sse;
  __ubuf__ float* e_pl2 = ws_eft + 14 * sse;
  Alu62::mn();
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  for (int32_t t = 0; t < nr; ++t) {
    const int32_t tr = r0 + t;
    if (sp_cnt[tr] == 0) { continue; }
    const int32_t ii = row_lo + tr;
    const int32_t eoff = t * 32;
    v3_dup(UBF(50880) + eoff, px[ii], UBF(52992) + eoff, py[ii], UBF(55104) + eoff, pz[ii], 1);
    if (did_wrap) { v3_dup(e_pl0 + eoff, px_l[ii], e_pl1 + eoff, py_l[ii], e_pl2 + eoff, pz_l[ii], 1); }
  }
  Alu62::sync_v();
  Alu62::ms(~0ULL, ~0ULL);
  va_shl(ub_as<uint16_t>(b_joff), ub_as<uint16_t>(b_ji), uint16_t(2), rke);
  Alu62::mf();
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_gen_gath_pj(uint8_t rke, bool did_wrap) {
  __ubuf__ uint32_t* b_joff = UBU(72000);
  __ubuf__ float* ws_eft = UBF(74112);
  va_gath(UBU(57216), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, rke);
  va_gath(UBU(59328), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, rke);
  va_gath(UBU(61440), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, rke);
  if (did_wrap) {
    const int32_t se = int32_t(rke) * 64;
    const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
    __ubuf__ float* e_pl0 = ws_eft + 10 * sse;
    __ubuf__ float* e_pl1 = ws_eft + 12 * sse;
    __ubuf__ float* e_pl2 = ws_eft + 14 * sse;
    __ubuf__ float* e_jl0 = ws_eft + 15 * sse;
    __ubuf__ float* e_jl1 = ws_eft + 16 * sse;
    __ubuf__ float* e_jl2 = ws_eft + 17 * sse;
    va_gath(ub_as<uint32_t>(e_jl0), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(192192))), 8, rke);
    va_gath(ub_as<uint32_t>(e_jl1), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(192704))), 8, rke);
    va_gath(ub_as<uint32_t>(e_jl2), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(193216))), 8, rke);
    Alu62::sync_v();
    v3_sub(e_pl0, e_pl0, e_jl0, e_pl1, e_pl1, e_jl1, e_pl2, e_pl2, e_jl2, rke);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_lean_gen_scatter(
    int32_t r0, int32_t nr, uint8_t rke, const int32_t* sp_cnt) {
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(185664ULL);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(185920ULL);
  for (int32_t w = 0; w < int32_t(rke); ++w) {
    const int32_t t0 = w * 2;
    const int32_t t1 = w * 2 + 1;
    const int32_t c0 = (t0 < nr) ? sp_cnt[r0 + t0] : 0;
    const int32_t c1 = (t1 < nr) ? sp_cnt[r0 + t1] : 0;
    uint64_t m0 = (c0 >= 32) ? 0xFFFFFFFFULL : ((c0 > 0) ? ((1ULL << c0) - 1ULL) : 0ULL);
    uint64_t m1 = (c1 >= 32) ? 0xFFFFFFFFULL : ((c1 > 0) ? ((1ULL << c1) - 1ULL) : 0ULL);
    ub_tmask[w] = m0 | (m1 << 32);
  }
  Alu62::mf();
  Alu62::sc(rke, -1.0f, ws_eft, ws_eft);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(ub_vmask), ub_as<uint16_t>(ub_vmask), ub_as<uint16_t>(ub_tmask), 1);
  Alu62::mf();
  Alu62::sync_v();
  m_cmp(UBF(195264));
  va_sel_s(ws_eft, ws_eft, ub_as<uint8_t>(ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(ub_as<float>(UBI(195392)));
  va_sel_s(ub_as<float>(b_ji), ub_as<float>(b_ji), ub_as<uint8_t>(ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_or(ub_as<uint16_t>(UBF(118464) + r0 * 32), ub_as<uint16_t>(ws_eft), ub_as<uint16_t>(ws_eft), rke);
  va_or_b(ub_as<uint16_t>(UBU(122624) + r0 * 32), ub_as<uint16_t>(b_ji), ub_as<uint16_t>(b_ji), rke);
}

__aicore__ static void slab_lean_general_path(int32_t Ni, int32_t row_lo, int32_t n_rows, const int32_t* sp_cnt,
                                              uint8_t repS, bool did_wrap, const float* L_lc, bool is_diag_l,
                                              bool is_ltri_l, bool fast_col, bool exact_prod, float rc2_h,
                                              float rc2_l) {
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  Alu62::dp(repS, -1e38f, UBF(118464));
  va_dup(ub_as<int32_t>(UBU(122624)), int32_t(-1), repS);
  for (int32_t r0 = 0; r0 < n_rows; r0 += 12) {
    const int32_t nr = ((n_rows - r0) < 12) ? (n_rows - r0) : 12;
    const uint8_t rke = uint8_t((nr + 1) >> 1);
    slaba_lean_gen_gather(Ni, row_lo, r0, nr, rke, sp_cnt, did_wrap);
    slaba_lean_gen_gath_pj(rke, did_wrap);
    if (did_wrap) {
      slab_lean_eft_path(L_lc[0], L_lc[3], L_lc[4], L_lc[6], L_lc[7], L_lc[8], rc2_h, rc2_l, rke,
                         1u | (fast_col ? 2u : 0u));
    } else {
      slab_eft_ltri_core(L_lc, is_diag_l, is_ltri_l, fast_col, exact_prod, rc2_h, rc2_l, rke);
    }
    slaba_lean_gen_scatter(r0, nr, rke, sp_cnt);
  }
  Alu62::mf();
}

__aicore__ static bool slab_lean_half_check(int32_t row_lo, int32_t n_rows, uint8_t repT, uint64_t vm0, uint64_t vm1,
                                            float half_thr) {
  __ubuf__ float* v_t0 = UBF(118464);
  __ubuf__ float* v_t1 = UBF(130816);
  __ubuf__ float* v_t2 = UBF(143168);
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(111168ULL);
  v3_abs_b(v_t0, UBF(74112), v_t1, UBF(86464), v_t2, UBF(98816), repT);
  va_max_b(v_t0, v_t0, v_t1, repT);
  va_max_b(v_t0, v_t0, v_t2, repT);
  va_gt(ub_as<uint8_t>(ub_mask), v_t0, half_thr, repT);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  uint64_t any_h = 0ULL;
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t ii = row_lo + t;
    uint64_t h0 = ub_mask[2 * t] & vm0;
    uint64_t h1 = ub_mask[2 * t + 1] & vm1;
    if (ii < 64) {
      h0 &= ~(1ULL << ii);
    } else {
      h1 &= ~(1ULL << (ii - 64));
    }
    any_h |= (h0 | h1);
  }
  return (any_h != 0ULL);
}

__aicore__ static void slab_lean_skew_d2(const float* L_lc, uint8_t repT) {
  __ubuf__ float* v_dx = UBF(74112);
  __ubuf__ float* v_dy = UBF(86464);
  __ubuf__ float* v_dz = UBF(98816);
  __ubuf__ float* v_t0 = UBF(118464);
  __ubuf__ float* v_t1 = UBF(130816);
  __ubuf__ float* v_t2 = UBF(143168);
  v3_scale_b(v_t0, v_dx, L_lc[0], v_t1, v_dx, L_lc[1], v_t2, v_dx, L_lc[2], repT);
  if (L_lc[3] != 0.0f) { va_axpy(v_t0, v_dy, L_lc[3], repT); }
  if (L_lc[4] != 0.0f) { va_axpy(v_t1, v_dy, L_lc[4], repT); }
  if (L_lc[5] != 0.0f) { va_axpy(v_t2, v_dy, L_lc[5], repT); }
  Alu62::sync_v();
  if (L_lc[6] != 0.0f) { va_axpy(v_t0, v_dz, L_lc[6], repT); }
  if (L_lc[7] != 0.0f) { va_axpy(v_t1, v_dz, L_lc[7], repT); }
  if (L_lc[8] != 0.0f) { va_axpy(v_t2, v_dz, L_lc[8], repT); }
  Alu62::sync_v();
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_SLABA_EFT_H_

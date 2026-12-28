/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_EFT15_H_
#define PBC_FIXEDK_SLABB_EFT15_H_

#include "pbc_fixedk_slabb_fast.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline __ubuf__ float* slabb_eft15_buf(int k) {
  constexpr uint64_t kS15 = 6144ULL;
  if (k < 15) { return ub_at<float>(uint64_t(4608ULL + uint64_t(k) * kS15)); }
  return ub_at<float>(uint64_t(129792ULL + uint64_t(k - 15) * kS15));
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_ts3(uint8_t ds_rep) {
  v3_add_b(slabb_eft15_buf(12), slabb_eft15_buf(15), slabb_eft15_buf(0), slabb_eft15_buf(13), slabb_eft15_buf(16),
           slabb_eft15_buf(1), slabb_eft15_buf(14), slabb_eft15_buf(17), slabb_eft15_buf(2), ds_rep);
  va_sub(slabb_eft15_buf(18), slabb_eft15_buf(12), slabb_eft15_buf(15), ds_rep);
  va_sub(slabb_eft15_buf(19), slabb_eft15_buf(13), slabb_eft15_buf(16), ds_rep);
  va_sub_b(slabb_eft15_buf(20), slabb_eft15_buf(14), slabb_eft15_buf(17), ds_rep);
  va_sub(slabb_eft15_buf(9), slabb_eft15_buf(12), slabb_eft15_buf(18), ds_rep);
  v3_sub(slabb_eft15_buf(10), slabb_eft15_buf(13), slabb_eft15_buf(19), slabb_eft15_buf(11), slabb_eft15_buf(14),
         slabb_eft15_buf(20), slabb_eft15_buf(0), slabb_eft15_buf(0), slabb_eft15_buf(18), ds_rep);
  va_sub(slabb_eft15_buf(1), slabb_eft15_buf(1), slabb_eft15_buf(19), ds_rep);
  va_sub_b(slabb_eft15_buf(2), slabb_eft15_buf(2), slabb_eft15_buf(20), ds_rep);
  va_sub(slabb_eft15_buf(9), slabb_eft15_buf(15), slabb_eft15_buf(9), ds_rep);
  va_sub(slabb_eft15_buf(10), slabb_eft15_buf(16), slabb_eft15_buf(10), ds_rep);
  va_sub(slabb_eft15_buf(11), slabb_eft15_buf(17), slabb_eft15_buf(11), ds_rep);
  v3_add_b(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(0), slabb_eft15_buf(7), slabb_eft15_buf(7),
           slabb_eft15_buf(1), slabb_eft15_buf(8), slabb_eft15_buf(8), slabb_eft15_buf(2), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(9), ds_rep);
  va_add(slabb_eft15_buf(7), slabb_eft15_buf(7), slabb_eft15_buf(10), ds_rep);
  va_add(slabb_eft15_buf(8), slabb_eft15_buf(8), slabb_eft15_buf(11), ds_rep);
  va_bias(slabb_eft15_buf(15), slabb_eft15_buf(12), 0.0f, ds_rep);
  va_bias(slabb_eft15_buf(16), slabb_eft15_buf(13), 0.0f, ds_rep);
  va_bias(slabb_eft15_buf(17), slabb_eft15_buf(14), 0.0f, ds_rep);
  bar_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_tp3(__ubuf__ float* s0, __ubuf__ float* s1,
                                                                      __ubuf__ float* s2, float c0, float c1, float c2,
                                                                      uint8_t ds_rep) {
  float k0 = 4097.0f * c0;
  float h0 = k0 - (k0 - c0);
  float l0 = c0 - h0;
  float k1 = 4097.0f * c1;
  float h1 = k1 - (k1 - c1);
  float l1 = c1 - h1;
  float k2 = 4097.0f * c2;
  float h2 = k2 - (k2 - c2);
  float l2 = c2 - h2;
  va_scale(slabb_eft15_buf(0), s0, c0, ds_rep);
  va_scale(slabb_eft15_buf(12), s0, h0, ds_rep);
  va_scale(slabb_eft15_buf(18), s0, l0, ds_rep);
  va_scale(slabb_eft15_buf(1), s1, c1, ds_rep);
  va_scale(slabb_eft15_buf(13), s1, h1, ds_rep);
  va_scale(slabb_eft15_buf(19), s1, l1, ds_rep);
  va_scale(slabb_eft15_buf(2), s2, c2, ds_rep);
  va_scale(slabb_eft15_buf(14), s2, h2, ds_rep);
  va_scale(slabb_eft15_buf(20), s2, l2, ds_rep);
  bar_v();
  v3_sub_b(slabb_eft15_buf(12), slabb_eft15_buf(12), slabb_eft15_buf(0), slabb_eft15_buf(13), slabb_eft15_buf(13),
           slabb_eft15_buf(1), slabb_eft15_buf(14), slabb_eft15_buf(14), slabb_eft15_buf(2), ds_rep);
  va_add(slabb_eft15_buf(12), slabb_eft15_buf(12), slabb_eft15_buf(18), ds_rep);
  va_add(slabb_eft15_buf(13), slabb_eft15_buf(13), slabb_eft15_buf(19), ds_rep);
  va_add_b(slabb_eft15_buf(14), slabb_eft15_buf(14), slabb_eft15_buf(20), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(12), ds_rep);
  va_add(slabb_eft15_buf(7), slabb_eft15_buf(7), slabb_eft15_buf(13), ds_rep);
  va_add_b(slabb_eft15_buf(8), slabb_eft15_buf(8), slabb_eft15_buf(14), ds_rep);
  slabb_eft15_ts3(ds_rep);
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_tp1(int rh, int rl, __ubuf__ float* sv, float cv,
                                                                      bool fast_col, uint8_t ds_rep) {
  va_scale(slabb_eft15_buf(0), sv, cv, ds_rep);
  if (!fast_col) {
    float ks = 4097.0f * cv;
    float hh = ks - (ks - cv);
    float ll = cv - hh;
    va_scale(slabb_eft15_buf(12), sv, hh, ds_rep);
    va_scale_b(slabb_eft15_buf(18), sv, ll, ds_rep);
    va_sub(slabb_eft15_buf(12), slabb_eft15_buf(12), slabb_eft15_buf(0), ds_rep);
    bar_v();
    va_add_b(slabb_eft15_buf(12), slabb_eft15_buf(12), slabb_eft15_buf(18), ds_rep);
    va_add(slabb_eft15_buf(rl), slabb_eft15_buf(rl), slabb_eft15_buf(12), ds_rep);
    bar_v();
  } else {
    bar_v();
  }
  va_add(slabb_eft15_buf(12), slabb_eft15_buf(rh), slabb_eft15_buf(0), ds_rep);
  bar_v();
  va_sub_b(slabb_eft15_buf(18), slabb_eft15_buf(12), slabb_eft15_buf(rh), ds_rep);
  va_sub(slabb_eft15_buf(9), slabb_eft15_buf(12), slabb_eft15_buf(18), ds_rep);
  va_sub_b(slabb_eft15_buf(0), slabb_eft15_buf(0), slabb_eft15_buf(18), ds_rep);
  va_sub(slabb_eft15_buf(9), slabb_eft15_buf(rh), slabb_eft15_buf(9), ds_rep);
  va_add_b(slabb_eft15_buf(rl), slabb_eft15_buf(rl), slabb_eft15_buf(0), ds_rep);
  va_add(slabb_eft15_buf(rl), slabb_eft15_buf(rl), slabb_eft15_buf(9), ds_rep);
  va_bias_b(slabb_eft15_buf(rh), slabb_eft15_buf(12), 0.0f, ds_rep);
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_tp2_fast(__ubuf__ float* e_sy, __ubuf__ float* e_sz,
                                                                           float c3, float c7, uint8_t ds_rep) {
  va_scale(slabb_eft15_buf(0), e_sy, c3, ds_rep);
  va_scale_b(slabb_eft15_buf(1), e_sz, c7, ds_rep);
  va_add(slabb_eft15_buf(12), slabb_eft15_buf(15), slabb_eft15_buf(0), ds_rep);
  va_add_b(slabb_eft15_buf(13), slabb_eft15_buf(16), slabb_eft15_buf(1), ds_rep);
  va_sub(slabb_eft15_buf(18), slabb_eft15_buf(12), slabb_eft15_buf(15), ds_rep);
  va_sub_b(slabb_eft15_buf(19), slabb_eft15_buf(13), slabb_eft15_buf(16), ds_rep);
  v3_sub(slabb_eft15_buf(9), slabb_eft15_buf(12), slabb_eft15_buf(18), slabb_eft15_buf(10), slabb_eft15_buf(13),
         slabb_eft15_buf(19), slabb_eft15_buf(0), slabb_eft15_buf(0), slabb_eft15_buf(18), ds_rep);
  va_sub_b(slabb_eft15_buf(1), slabb_eft15_buf(1), slabb_eft15_buf(19), ds_rep);
  va_sub(slabb_eft15_buf(9), slabb_eft15_buf(15), slabb_eft15_buf(9), ds_rep);
  va_sub(slabb_eft15_buf(10), slabb_eft15_buf(16), slabb_eft15_buf(10), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(0), ds_rep);
  va_add_b(slabb_eft15_buf(7), slabb_eft15_buf(7), slabb_eft15_buf(1), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(9), ds_rep);
  va_add(slabb_eft15_buf(7), slabb_eft15_buf(7), slabb_eft15_buf(10), ds_rep);
  va_bias(slabb_eft15_buf(15), slabb_eft15_buf(12), 0.0f, ds_rep);
  va_bias_b(slabb_eft15_buf(16), slabb_eft15_buf(13), 0.0f, ds_rep);
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_shift(const float* L, bool is_diag, bool is_ltri_l,
                                                                        bool fast_col, uint8_t ds_rep) {
  __ubuf__ float* e_sx = UBF(99072ULL);
  __ubuf__ float* e_sy = UBF(105216ULL);
  __ubuf__ float* e_sz = UBF(111360ULL);
  if (!(is_diag || is_ltri_l)) {
    __ubuf__ float* sh_a[3] = {e_sx, e_sy, e_sz};
    for (int r = 0; r < 3; ++r) {
      float c0 = -L[r * 3 + 0];
      float c1 = -L[r * 3 + 1];
      float c2 = -L[r * 3 + 2];
      if (c0 == 0.0f && c1 == 0.0f && c2 == 0.0f) { continue; }
      if (fast_col) {
        v3_scale_b(slabb_eft15_buf(0), sh_a[r], c0, slabb_eft15_buf(1), sh_a[r], c1, slabb_eft15_buf(2), sh_a[r], c2,
                   ds_rep);
        slabb_eft15_ts3(ds_rep);
      } else {
        slabb_eft15_tp3(sh_a[r], sh_a[r], sh_a[r], c0, c1, c2, ds_rep);
      }
    }
    return;
  }
  if (fast_col) {
    v3_scale_b(slabb_eft15_buf(0), e_sx, -L[0], slabb_eft15_buf(1), e_sy, -L[4], slabb_eft15_buf(2), e_sz, -L[8],
               ds_rep);
    slabb_eft15_ts3(ds_rep);
  } else {
    slabb_eft15_tp3(e_sx, e_sy, e_sz, -L[0], -L[4], -L[8], ds_rep);
  }
  if (is_diag) { return; }
  if (L[3] != 0.0f && L[7] != 0.0f) {
    if (fast_col) {
      slabb_eft15_tp2_fast(e_sy, e_sz, -L[3], -L[7], ds_rep);
    } else {
      slabb_eft15_tp3(e_sy, e_sz, e_sz, -L[3], -L[7], 0.0f, ds_rep);
    }
  } else {
    if (L[3] != 0.0f) { slabb_eft15_tp1(15, 6, e_sy, -L[3], fast_col, ds_rep); }
    if (L[7] != 0.0f) { slabb_eft15_tp1(16, 7, e_sz, -L[7], fast_col, ds_rep); }
  }
  if (L[6] != 0.0f) { slabb_eft15_tp1(15, 6, e_sz, -L[6], fast_col, ds_rep); }
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_renorm_sq3(uint8_t ds_rep) {
  __ubuf__ uint32_t* p_splitm = UBU(180480);
  v3_add_b(slabb_eft15_buf(0), slabb_eft15_buf(15), slabb_eft15_buf(6), slabb_eft15_buf(1), slabb_eft15_buf(16),
           slabb_eft15_buf(7), slabb_eft15_buf(2), slabb_eft15_buf(17), slabb_eft15_buf(8), ds_rep);
  v3_sub_b(slabb_eft15_buf(3), slabb_eft15_buf(0), slabb_eft15_buf(15), slabb_eft15_buf(4), slabb_eft15_buf(1),
           slabb_eft15_buf(16), slabb_eft15_buf(5), slabb_eft15_buf(2), slabb_eft15_buf(17), ds_rep);
  v3_sub_b(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(3), slabb_eft15_buf(7), slabb_eft15_buf(7),
           slabb_eft15_buf(4), slabb_eft15_buf(8), slabb_eft15_buf(8), slabb_eft15_buf(5), ds_rep);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_and_s(ub_as<uint16_t>(slabb_eft15_buf(9)), ub_as<uint16_t>(slabb_eft15_buf(0)), ub_as<uint16_t>(p_splitm), ds_rep,
           1, 1, 1, 8, 8, 0);
  va_and_s(ub_as<uint16_t>(slabb_eft15_buf(10)), ub_as<uint16_t>(slabb_eft15_buf(1)), ub_as<uint16_t>(p_splitm), ds_rep,
           1, 1, 1, 8, 8, 0);
  va_and_s(ub_as<uint16_t>(slabb_eft15_buf(11)), ub_as<uint16_t>(slabb_eft15_buf(2)), ub_as<uint16_t>(p_splitm), ds_rep,
           1, 1, 1, 8, 8, 0);
  Alu62::mf();
  v3_mul(slabb_eft15_buf(15), slabb_eft15_buf(0), slabb_eft15_buf(0), slabb_eft15_buf(16), slabb_eft15_buf(1),
         slabb_eft15_buf(1), slabb_eft15_buf(17), slabb_eft15_buf(2), slabb_eft15_buf(2), ds_rep);
  v3_mul_b(slabb_eft15_buf(18), slabb_eft15_buf(0), slabb_eft15_buf(6), slabb_eft15_buf(19), slabb_eft15_buf(1),
           slabb_eft15_buf(7), slabb_eft15_buf(20), slabb_eft15_buf(2), slabb_eft15_buf(8), ds_rep);
  v3_sub(slabb_eft15_buf(12), slabb_eft15_buf(0), slabb_eft15_buf(9), slabb_eft15_buf(13), slabb_eft15_buf(1),
         slabb_eft15_buf(10), slabb_eft15_buf(14), slabb_eft15_buf(2), slabb_eft15_buf(11), ds_rep);
  v3_add_b(slabb_eft15_buf(18), slabb_eft15_buf(18), slabb_eft15_buf(18), slabb_eft15_buf(19), slabb_eft15_buf(19),
           slabb_eft15_buf(19), slabb_eft15_buf(20), slabb_eft15_buf(20), slabb_eft15_buf(20), ds_rep);
  v3_mul(slabb_eft15_buf(0), slabb_eft15_buf(9), slabb_eft15_buf(9), slabb_eft15_buf(1), slabb_eft15_buf(10),
         slabb_eft15_buf(10), slabb_eft15_buf(2), slabb_eft15_buf(11), slabb_eft15_buf(11), ds_rep);
  v3_mul(slabb_eft15_buf(3), slabb_eft15_buf(9), slabb_eft15_buf(12), slabb_eft15_buf(4), slabb_eft15_buf(10),
         slabb_eft15_buf(13), slabb_eft15_buf(5), slabb_eft15_buf(11), slabb_eft15_buf(14), ds_rep);
  v3_mul_b(slabb_eft15_buf(6), slabb_eft15_buf(12), slabb_eft15_buf(12), slabb_eft15_buf(7), slabb_eft15_buf(13),
           slabb_eft15_buf(13), slabb_eft15_buf(8), slabb_eft15_buf(14), slabb_eft15_buf(14), ds_rep);
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_sum_d2(uint8_t ds_rep) {
  v3_sub(slabb_eft15_buf(0), slabb_eft15_buf(0), slabb_eft15_buf(15), slabb_eft15_buf(1), slabb_eft15_buf(1),
         slabb_eft15_buf(16), slabb_eft15_buf(2), slabb_eft15_buf(2), slabb_eft15_buf(17), ds_rep);
  v3_add(slabb_eft15_buf(3), slabb_eft15_buf(3), slabb_eft15_buf(3), slabb_eft15_buf(4), slabb_eft15_buf(4),
         slabb_eft15_buf(4), slabb_eft15_buf(5), slabb_eft15_buf(5), slabb_eft15_buf(5), ds_rep);
  v3_add_b(slabb_eft15_buf(18), slabb_eft15_buf(18), slabb_eft15_buf(6), slabb_eft15_buf(19), slabb_eft15_buf(19),
           slabb_eft15_buf(7), slabb_eft15_buf(20), slabb_eft15_buf(20), slabb_eft15_buf(8), ds_rep);
  v3_add(slabb_eft15_buf(0), slabb_eft15_buf(0), slabb_eft15_buf(3), slabb_eft15_buf(1), slabb_eft15_buf(1),
         slabb_eft15_buf(4), slabb_eft15_buf(2), slabb_eft15_buf(2), slabb_eft15_buf(5), ds_rep);
  va_add_b(slabb_eft15_buf(9), slabb_eft15_buf(15), slabb_eft15_buf(16), ds_rep);
  v3_add(slabb_eft15_buf(18), slabb_eft15_buf(18), slabb_eft15_buf(0), slabb_eft15_buf(19), slabb_eft15_buf(19),
         slabb_eft15_buf(1), slabb_eft15_buf(20), slabb_eft15_buf(20), slabb_eft15_buf(2), ds_rep);
  va_sub_b(slabb_eft15_buf(10), slabb_eft15_buf(9), slabb_eft15_buf(15), ds_rep);
  va_sub(slabb_eft15_buf(11), slabb_eft15_buf(9), slabb_eft15_buf(10), ds_rep);
  va_sub(slabb_eft15_buf(12), slabb_eft15_buf(16), slabb_eft15_buf(10), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(18), slabb_eft15_buf(19), ds_rep);
  va_add_b(slabb_eft15_buf(13), slabb_eft15_buf(9), slabb_eft15_buf(17), ds_rep);
  va_sub(slabb_eft15_buf(11), slabb_eft15_buf(15), slabb_eft15_buf(11), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(20), ds_rep);
  va_sub_b(slabb_eft15_buf(14), slabb_eft15_buf(13), slabb_eft15_buf(9), ds_rep);
  va_add(slabb_eft15_buf(11), slabb_eft15_buf(11), slabb_eft15_buf(12), ds_rep);
  va_sub(slabb_eft15_buf(15), slabb_eft15_buf(13), slabb_eft15_buf(14), ds_rep);
  va_sub_b(slabb_eft15_buf(16), slabb_eft15_buf(17), slabb_eft15_buf(14), ds_rep);
  va_add(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(11), ds_rep);
  va_sub_b(slabb_eft15_buf(15), slabb_eft15_buf(9), slabb_eft15_buf(15), ds_rep);
  va_add_b(slabb_eft15_buf(15), slabb_eft15_buf(15), slabb_eft15_buf(16), ds_rep);
  va_add_b(slabb_eft15_buf(6), slabb_eft15_buf(6), slabb_eft15_buf(15), ds_rep);
}

__aicore__ __attribute__((always_inline)) inline void slabb_eft15_sqrt_mask(float rc2_h, float rc2_l, uint8_t ds_rep) {
  __ubuf__ uint32_t* p_splitm = UBU(180480);
  __ubuf__ uint64_t* lc_ub_vmask = ub_at<uint64_t>(uint64_t(185664));
  va_add_b(slabb_eft15_buf(0), slabb_eft15_buf(13), slabb_eft15_buf(6), ds_rep);
  va_sub(slabb_eft15_buf(1), slabb_eft15_buf(0), slabb_eft15_buf(13), ds_rep);
  va_sqrt(slabb_eft15_buf(2), slabb_eft15_buf(0), ds_rep);
  va_bias_b(slabb_eft15_buf(19), slabb_eft15_buf(0), -rc2_h, ds_rep);
  va_sub(slabb_eft15_buf(1), slabb_eft15_buf(6), slabb_eft15_buf(1), ds_rep);
  va_mul(slabb_eft15_buf(16), slabb_eft15_buf(2), slabb_eft15_buf(2), ds_rep);
  va_maxs(slabb_eft15_buf(18), slabb_eft15_buf(2), 1e-15f, ds_rep);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_and_s(ub_as<uint16_t>(slabb_eft15_buf(9)), ub_as<uint16_t>(slabb_eft15_buf(2)), ub_as<uint16_t>(p_splitm), ds_rep,
           1, 1, 1, 8, 8, 0);
  Alu62::mf();
  Alu62::sync_v();
  va_bias(slabb_eft15_buf(12), slabb_eft15_buf(1), -rc2_l, ds_rep);
  va_sub(slabb_eft15_buf(11), slabb_eft15_buf(2), slabb_eft15_buf(9), ds_rep);
  va_sub(slabb_eft15_buf(20), slabb_eft15_buf(0), slabb_eft15_buf(16), ds_rep);
  va_add_b(slabb_eft15_buf(18), slabb_eft15_buf(18), slabb_eft15_buf(18), ds_rep);
  va_add(slabb_eft15_buf(19), slabb_eft15_buf(19), slabb_eft15_buf(12), ds_rep);
  va_add(slabb_eft15_buf(20), slabb_eft15_buf(20), slabb_eft15_buf(1), ds_rep);
  v3_mul_b(slabb_eft15_buf(17), slabb_eft15_buf(9), slabb_eft15_buf(9), slabb_eft15_buf(13), slabb_eft15_buf(9),
           slabb_eft15_buf(11), slabb_eft15_buf(14), slabb_eft15_buf(11), slabb_eft15_buf(11), ds_rep);
  va_lt(ub_as<uint8_t>(lc_ub_vmask), slabb_eft15_buf(19), 0.0f, ds_rep);
  va_sub(slabb_eft15_buf(17), slabb_eft15_buf(17), slabb_eft15_buf(16), ds_rep);
  va_add(slabb_eft15_buf(13), slabb_eft15_buf(13), slabb_eft15_buf(13), ds_rep);
  va_sub_b(slabb_eft15_buf(20), slabb_eft15_buf(20), slabb_eft15_buf(14), ds_rep);
  va_add_b(slabb_eft15_buf(17), slabb_eft15_buf(17), slabb_eft15_buf(13), ds_rep);
  va_sub_b(slabb_eft15_buf(20), slabb_eft15_buf(20), slabb_eft15_buf(17), ds_rep);
  va_div_s(slabb_eft15_buf(17), slabb_eft15_buf(20), slabb_eft15_buf(18), ds_rep, 1, 1, 1, 8, 8, 8);
  Alu62::sync_v();
  va_add_b(slabb_eft15_buf(2), slabb_eft15_buf(2), slabb_eft15_buf(17), ds_rep);
  va_scale(slabb_eft15_buf(2), slabb_eft15_buf(2), -1.0f, ds_rep);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_EFT15_H_

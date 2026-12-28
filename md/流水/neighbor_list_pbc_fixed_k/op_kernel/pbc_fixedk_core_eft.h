/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_EFT_H_
#define PBC_FIXEDK_CORE_EFT_H_

#include "pbc_fixedk_core_dsmm.h"

namespace pbc_fusion_v62 {

struct EftPairsCtx {
  __ubuf__ float* d_out;
  __ubuf__ float* dph0;
  __ubuf__ float* dpl0;
  __ubuf__ float* dph1;
  __ubuf__ float* dpl1;
  __ubuf__ float* dph2;
  __ubuf__ float* dpl2;
  __ubuf__ float* vh;
  __ubuf__ float* vl;
  __ubuf__ float* ph0;
  __ubuf__ float* pl0;
  __ubuf__ float* ph1;
  __ubuf__ float* pl1;
  __ubuf__ float* ph2;
  __ubuf__ float* pl2;
  __ubuf__ float* t0;
  __ubuf__ float* t1;
  __ubuf__ float* t2;
  __ubuf__ float* t3;
  __ubuf__ float* t4;
  __ubuf__ float* t5;
  __ubuf__ float* u0;
  __ubuf__ float* u1;
  __ubuf__ float* u2;
  uint8_t rep;
};

__aicore__ __attribute__((always_inline)) inline void eft_init_ctx(EftPairsCtx& c, __ubuf__ float* ws, uint8_t rep) {
  int32_t s_base = int32_t(rep) * 64;
  int32_t ss = ((s_base & 127) == 0) ? (s_base + 16) : s_base;
  c.d_out = ws;
  c.dph0 = ws + 1 * ss;
  c.dpl0 = ws + 2 * ss;
  c.dph1 = ws + 3 * ss;
  c.dpl1 = ws + 4 * ss;
  c.dph2 = ws + 5 * ss;
  c.dpl2 = ws + 6 * ss;
  c.vh = ws + 7 * ss;
  c.vl = ws + 8 * ss;
  c.ph0 = ws + 9 * ss;
  c.pl0 = ws + 10 * ss;
  c.ph1 = ws + 11 * ss;
  c.pl1 = ws + 12 * ss;
  c.ph2 = ws + 13 * ss;
  c.pl2 = ws + 14 * ss;
  c.t0 = ws + 15 * ss;
  c.t1 = ws + 16 * ss;
  c.t2 = ws + 17 * ss;
  c.t3 = ws + 18 * ss;
  c.t4 = ws + 19 * ss;
  c.t5 = ws + 20 * ss;
  c.u0 = c.vh;
  c.u1 = c.vl;
  c.u2 = c.d_out;
  c.rep = rep;
}

__aicore__ __attribute__((always_inline)) inline void eft_swap_ptr(__ubuf__ float*& a, __ubuf__ float*& b) {
  __ubuf__ float* sw = a;
  a = b;
  b = sw;
}

__aicore__ __attribute__((always_inline)) inline void eft_fast_col_shift(EftPairsCtx& c, __ubuf__ float* sx,
                                                                         __ubuf__ float* sy, __ubuf__ float* sz,
                                                                         const float* mat) {
  uint8_t rep = c.rep;
  bool is_lt = (mat[1] == 0.0f && mat[2] == 0.0f && mat[5] == 0.0f);
  if (is_lt) {
    v3_scale_b(c.ph0, sx, -mat[0], c.ph1, sy, -mat[4], c.ph2, sz, -mat[8], rep);
    if (mat[3] != 0.0f) { va_axpy(c.ph0, sy, -mat[3], rep); }
    if (mat[7] != 0.0f) { va_axpy(c.ph1, sz, -mat[7], rep); }
    if (mat[3] != 0.0f || mat[7] != 0.0f) { Alu62::sync_v(); }
    if (mat[6] != 0.0f) { va_axpy_b(c.ph0, sz, -mat[6], rep); }
  } else {
    v3_scale_b(c.ph0, sx, -mat[0], c.ph1, sx, -mat[1], c.ph2, sx, -mat[2], rep);
    if (mat[3] != 0.0f) { va_axpy(c.ph0, sy, -mat[3], rep); }
    if (mat[4] != 0.0f) { va_axpy(c.ph1, sy, -mat[4], rep); }
    if (mat[5] != 0.0f) { va_axpy(c.ph2, sy, -mat[5], rep); }
    Alu62::sync_v();
    if (mat[6] != 0.0f) { va_axpy(c.ph0, sz, -mat[6], rep); }
    if (mat[7] != 0.0f) { va_axpy(c.ph1, sz, -mat[7], rep); }
    if (mat[8] != 0.0f) { va_axpy(c.ph2, sz, -mat[8], rep); }
    Alu62::sync_v();
  }
  v3_add_b(c.t0, c.dph0, c.ph0, c.t1, c.dph1, c.ph1, c.t2, c.dph2, c.ph2, rep);
  v3_sub_b(c.t3, c.t0, c.dph0, c.t4, c.t1, c.dph1, c.t5, c.t2, c.dph2, rep);
  v3_sub(c.u0, c.t0, c.t3, c.u1, c.t1, c.t4, c.u2, c.t2, c.t5, rep);
  v3_sub_b(c.ph0, c.ph0, c.t3, c.ph1, c.ph1, c.t4, c.ph2, c.ph2, c.t5, rep);
  Alu62::s3(rep, c.dph0, c.u0, c.u0);
  Alu62::a3(rep, c.dpl0, c.ph0, c.dpl0);
  eft_swap_ptr(c.dph0, c.t0);
  Alu62::s3(rep, c.dph1, c.u1, c.u1);
  Alu62::a3(rep, c.dpl1, c.ph1, c.dpl1);
  eft_swap_ptr(c.dph1, c.t1);
  Alu62::s3(rep, c.dph2, c.u2, c.u2);
  Alu62::a3(rep, c.dpl2, c.ph2, c.dpl2);
  eft_swap_ptr(c.dph2, c.t2);
  Alu62::sync_v();
  v3_add_b(c.dpl0, c.dpl0, c.u0, c.dpl1, c.dpl1, c.u1, c.dpl2, c.dpl2, c.u2, rep);
}

__aicore__ __attribute__((always_inline)) inline void eft_row_smode1(EftPairsCtx& c, __ubuf__ float* sr, float k0,
                                                                     float k1, float k2) {
  uint8_t rep = c.rep;
  bool z0 = (k0 != 0.0f);
  bool z1 = (k1 != 0.0f);
  bool z2 = (k2 != 0.0f);
  F64Pair s0 = z0 ? fp_split(k0) : F64Pair{0.0f, 0.0f};
  F64Pair s1 = z1 ? fp_split(k1) : F64Pair{0.0f, 0.0f};
  F64Pair s2 = z2 ? fp_split(k2) : F64Pair{0.0f, 0.0f};
  if (z0) {
    Alu62::sc(rep, k0, sr, c.ph0);
    Alu62::sc(rep, s0.h, sr, c.t0);
    Alu62::sc(rep, s0.l, sr, c.t3);
  }
  if (z1) {
    Alu62::sc(rep, k1, sr, c.ph1);
    Alu62::sc(rep, s1.h, sr, c.t1);
    Alu62::sc(rep, s1.l, sr, c.t4);
  }
  if (z2) {
    Alu62::sc(rep, k2, sr, c.ph2);
    Alu62::sc(rep, s2.h, sr, c.t2);
    Alu62::sc(rep, s2.l, sr, c.t5);
  }
  Alu62::sync_v();
  if (z0) { Alu62::s3(rep, c.t0, c.ph0, c.t0); }
  if (z1) { Alu62::s3(rep, c.t1, c.ph1, c.t1); }
  if (z2) { Alu62::s3b(rep, c.t2, c.ph2, c.t2); }
  if (z0) { Alu62::a3(rep, c.t0, c.t3, c.pl0); }
  if (z1) { Alu62::a3(rep, c.t1, c.t4, c.pl1); }
  if (z2) { Alu62::a3b(rep, c.t2, c.t5, c.pl2); }
}

__aicore__ __attribute__((always_inline)) inline void eft_row_smode2(EftPairsCtx& c, __ubuf__ float* sr, float k0,
                                                                     float k1, float k2) {
  uint8_t rep = c.rep;
  va_scale_b(c.u0, sr, 4097.0f, rep);
  Alu62::s3b(rep, c.u0, sr, c.u1);
  Alu62::s3b(rep, c.u0, c.u1, c.u0);
  Alu62::s3b(rep, sr, c.u0, c.u1);
  float kv[3] = {k0, k1, k2};
  __ubuf__ float* pha[3] = {c.ph0, c.ph1, c.ph2};
  __ubuf__ float* pla[3] = {c.pl0, c.pl1, c.pl2};
  for (int ax = 0; ax < 3; ++ax) {
    if (kv[ax] != 0.0f) { vec_two_prod_sp(pha[ax], pla[ax], sr, c.u0, c.u1, kv[ax], c.t0, c.t1, c.t4, c.t5, rep); }
  }
}

__aicore__ __attribute__((always_inline)) inline void eft_row_accum_a(EftPairsCtx& c, bool z0, bool z1, bool z2,
                                                                      int32_t smode) {
  uint8_t rep = c.rep;
  if (z0) {
    Alu62::a3(rep, c.dph0, c.ph0, c.t0);
    if (smode != 0) { Alu62::a3(rep, c.dpl0, c.pl0, c.dpl0); }
  }
  if (z1) {
    Alu62::a3(rep, c.dph1, c.ph1, c.t1);
    if (smode != 0) { Alu62::a3(rep, c.dpl1, c.pl1, c.dpl1); }
  }
  if (z2) {
    Alu62::a3(rep, c.dph2, c.ph2, c.t2);
    if (smode != 0) { Alu62::a3(rep, c.dpl2, c.pl2, c.dpl2); }
  }
  Alu62::sync_v();
  if (z0) { Alu62::s3(rep, c.t0, c.dph0, c.t3); }
  if (z1) { Alu62::s3(rep, c.t1, c.dph1, c.t4); }
  if (z2) { Alu62::s3b(rep, c.t2, c.dph2, c.t5); }
  if (z0) {
    Alu62::s3(rep, c.t0, c.t3, c.u0);
    Alu62::s3(rep, c.ph0, c.t3, c.ph0);
  }
  if (z1) {
    Alu62::s3(rep, c.t1, c.t4, c.u1);
    Alu62::s3(rep, c.ph1, c.t4, c.ph1);
  }
  if (z2) {
    Alu62::s3(rep, c.t2, c.t5, c.u2);
    Alu62::s3(rep, c.ph2, c.t5, c.ph2);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void eft_row_accum_b(EftPairsCtx& c, bool z0, bool z1, bool z2) {
  uint8_t rep = c.rep;
  if (z0) {
    Alu62::s3(rep, c.dph0, c.u0, c.u0);
    Alu62::a3(rep, c.dpl0, c.ph0, c.dpl0);
    eft_swap_ptr(c.dph0, c.t0);
  }
  if (z1) {
    Alu62::s3(rep, c.dph1, c.u1, c.u1);
    Alu62::a3(rep, c.dpl1, c.ph1, c.dpl1);
    eft_swap_ptr(c.dph1, c.t1);
  }
  if (z2) {
    Alu62::s3(rep, c.dph2, c.u2, c.u2);
    Alu62::a3(rep, c.dpl2, c.ph2, c.dpl2);
    eft_swap_ptr(c.dph2, c.t2);
  }
  Alu62::sync_v();
  if (z0) { Alu62::a3(rep, c.dpl0, c.u0, c.dpl0); }
  if (z1) { Alu62::a3(rep, c.dpl1, c.u1, c.dpl1); }
  if (z2) { Alu62::a3(rep, c.dpl2, c.u2, c.dpl2); }
}

__aicore__ __attribute__((always_inline)) inline void eft_prefetch_next(EftPairsCtx& c, __ubuf__ float* sn,
                                                                        const float* mat, int next_row, bool sync_b) {
  uint8_t rep = c.rep;
  float n0 = -mat[next_row * 3 + 0];
  float n1 = -mat[next_row * 3 + 1];
  float n2 = -mat[next_row * 3 + 2];
  if (n0 != 0.0f) { Alu62::sc(rep, n0, sn, c.ph0); }
  if (n1 != 0.0f) { Alu62::sc(rep, n1, sn, c.ph1); }
  if (n2 != 0.0f) {
    if (sync_b) {
      Alu62::scb(rep, n2, sn, c.ph2);
    } else {
      Alu62::sc(rep, n2, sn, c.ph2);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void eft_row_loop(EftPairsCtx& c, __ubuf__ float* sx,
                                                                   __ubuf__ float* sy, __ubuf__ float* sz,
                                                                   const float* mat, int32_t smode) {
  if (smode == 0) { eft_prefetch_next(c, sx, mat, 0, false); }
  Alu62::sync_v();
  __ubuf__ float* svec[3] = {sx, sy, sz};
  int row = 0;
#pragma nounroll
  while (row < 3) {
    float k0 = -mat[row * 3 + 0];
    float k1 = -mat[row * 3 + 1];
    float k2 = -mat[row * 3 + 2];
    bool z0 = (k0 != 0.0f);
    bool z1 = (k1 != 0.0f);
    bool z2 = (k2 != 0.0f);
    if (!z0 && !z1 && !z2) {
      if (smode == 0 && row < 2) { eft_prefetch_next(c, svec[row + 1], mat, row + 1, true); }
      ++row;
      continue;
    }
    if (smode == 1) {
      eft_row_smode1(c, svec[row], k0, k1, k2);
    } else if (smode != 0) {
      eft_row_smode2(c, svec[row], k0, k1, k2);
    }
    eft_row_accum_a(c, z0, z1, z2, smode);
    eft_row_accum_b(c, z0, z1, z2);
    if (smode == 0 && row < 2) { eft_prefetch_next(c, svec[row + 1], mat, row + 1, false); }
    Alu62::sync_v();
    ++row;
  }
}

__aicore__ __attribute__((always_inline)) inline void eft_sqr_sum(EftPairsCtx& c) {
  uint8_t rep = c.rep;
  v3_mul(c.ph0, c.dph0, c.dph0, c.ph1, c.dph1, c.dph1, c.ph2, c.dph2, c.dph2, rep);
  v3_scale(c.t0, c.dph0, 4097.0f, c.t1, c.dph1, 4097.0f, c.t2, c.dph2, 4097.0f, rep);
  v3_mul_b(c.pl0, c.dph0, c.dpl0, c.pl1, c.dph1, c.dpl1, c.pl2, c.dph2, c.dpl2, rep);
  v3_sub(c.t3, c.t0, c.dph0, c.t4, c.t1, c.dph1, c.t5, c.t2, c.dph2, rep);
  v3_scale_b(c.pl0, c.pl0, 2.0f, c.pl1, c.pl1, 2.0f, c.pl2, c.pl2, 2.0f, rep);
  v3_sub_b(c.u0, c.t0, c.t3, c.u1, c.t1, c.t4, c.u2, c.t2, c.t5, rep);
  v3_sub_b(c.t3, c.dph0, c.u0, c.t4, c.dph1, c.u1, c.t5, c.dph2, c.u2, rep);
  v3_mul(c.t0, c.u0, c.u0, c.t1, c.u1, c.u1, c.t2, c.u2, c.u2, rep);
  v3_mul(c.u0, c.u0, c.t3, c.u1, c.u1, c.t4, c.u2, c.u2, c.t5, rep);
  v3_mul_b(c.dph0, c.dpl0, c.dpl0, c.dph1, c.dpl1, c.dpl1, c.dph2, c.dpl2, c.dpl2, rep);
  v3_mla(c.pl0, c.t3, c.t3, c.pl1, c.t4, c.t4, c.pl2, c.t5, c.t5, rep);
  v3_sub(c.t0, c.t0, c.ph0, c.t1, c.t1, c.ph1, c.t2, c.t2, c.ph2, rep);
  v3_scale_b(c.u0, c.u0, 2.0f, c.u1, c.u1, 2.0f, c.u2, c.u2, 2.0f, rep);
  v3_add(c.t0, c.t0, c.u0, c.t1, c.t1, c.u1, c.t2, c.t2, c.u2, rep);
  v3_add_b(c.pl0, c.pl0, c.dph0, c.pl1, c.pl1, c.dph1, c.pl2, c.pl2, c.dph2, rep);
  v3_add_b(c.pl0, c.t0, c.pl0, c.pl1, c.t1, c.pl1, c.pl2, c.t2, c.pl2, rep);
  Alu62::mx3(rep, c.ph0, c.ph1, c.t1);
  Alu62::mn3(rep, c.ph0, c.ph1, c.t2);
  Alu62::a3(rep, c.ph0, c.ph1, c.t0);
  Alu62::a3b(rep, c.pl0, c.pl1, c.vl);
  Alu62::s3(rep, c.t0, c.t1, c.t3);
  Alu62::mx3(rep, c.t0, c.ph2, c.t4);
  Alu62::mn3(rep, c.t0, c.ph2, c.t5);
  Alu62::a3(rep, c.t0, c.ph2, c.vh);
  Alu62::a3b(rep, c.vl, c.pl2, c.vl);
  Alu62::s3(rep, c.t2, c.t3, c.t2);
  Alu62::s3b(rep, c.vh, c.t4, c.t1);
  Alu62::a3(rep, c.vl, c.t2, c.vl);
  Alu62::s3b(rep, c.t5, c.t1, c.t5);
  Alu62::a3b(rep, c.vl, c.t5, c.vl);
}

__aicore__ __attribute__((always_inline)) inline void eft_sqrt_newton(EftPairsCtx& c, __ubuf__ uint64_t* mask_out,
                                                                      float rc2_h, float rc2_l) {
  uint8_t rep = c.rep;
  va_bias(c.ph0, c.vh, -rc2_h, rep);
  va_bias(c.pl0, c.vl, -rc2_l, rep);
  va_sqrt_b(c.t5, c.vh, rep);
  Alu62::a3(rep, c.ph0, c.pl0, c.ph0);
  va_maxs(c.dph0, c.t5, 1e-30f, rep);
  Alu62::m3b(rep, c.t5, c.t5, c.ph1);
  va_lt(ub_as<uint8_t>(mask_out), c.ph0, 0.0f, rep);
  Alu62::sc(rep, 2.0f, c.dph0, c.dph0);
  Alu62::s3b(rep, c.vh, c.ph1, c.t3);
  Alu62::a3b(rep, c.t3, c.vl, c.t0);
  va_rec_sb(c.t1, c.dph0, rep, 1, 1, 8, 8);
  Alu62::m3b(rep, c.dph0, c.t1, c.t2);
  va_scale_b(c.t2, c.t2, -1.0f, rep);
  va_bias_b(c.t2, c.t2, 2.0f, rep);
  Alu62::m3b(rep, c.t1, c.t2, c.t1);
  Alu62::m3b(rep, c.t0, c.t1, c.t2);
  Alu62::a3b(rep, c.t5, c.t2, c.d_out);
}

__aicore__ __attribute__((always_inline)) inline void eft_sqrt_ulp_prep(EftPairsCtx& c) {
  uint8_t rep = c.rep;
  va_dup(ub_as<int32_t>(c.dpl0), int32_t(1), rep);
  va_dup(ub_as<int32_t>(c.dpl1), int32_t(0), 1);
  Alu62::m3(rep, c.d_out, c.d_out, c.ph1);
  Alu62::sc(rep, 4097.0f, c.d_out, c.t0);
  va_gt_b(ub_as<uint8_t>(c.dpl2), c.d_out, 0.0f, rep);
  va_add(ub_as<int32_t>(c.ph0), ub_as<int32_t>(c.d_out), ub_as<int32_t>(c.dpl0), rep);
  va_sub(ub_as<int32_t>(c.pl0), ub_as<int32_t>(c.d_out), ub_as<int32_t>(c.dpl0), rep);
  Alu62::s3(rep, c.t0, c.d_out, c.t1);
  Alu62::s3(rep, c.vh, c.ph1, c.dph1);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_and(ub_as<uint16_t>(c.t5), ub_as<uint16_t>(c.d_out), ub_as<uint16_t>(c.dpl0), rep);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep, c.ph0, c.d_out, c.ph2);
  Alu62::s3(rep, c.d_out, c.pl0, c.pl2);
  Alu62::s3(rep, c.t0, c.t1, c.t2);
  va_i2f_b(c.t5, ub_as<int32_t>(c.t5), rep);
  Alu62::s3(rep, c.d_out, c.t2, c.t3);
  va_gt(ub_as<uint8_t>(c.dph0), c.t5, 0.5f, rep);
  Alu62::m3(rep, c.d_out, c.ph2, c.ph0);
  Alu62::m3(rep, c.d_out, c.pl2, c.pl0);
  Alu62::m3(rep, c.ph2, c.ph2, c.ph2);
  Alu62::m3b(rep, c.pl2, c.pl2, c.pl2);
  Alu62::m3(rep, c.t2, c.t2, c.t0);
  Alu62::m3(rep, c.t2, c.t3, c.t1);
  Alu62::m3(rep, c.t3, c.t3, c.t4);
  Alu62::sc(rep, -0.25f, c.ph2, c.ph2);
  va_scale_b(c.pl2, c.pl2, -0.25f, rep);
}

__aicore__ __attribute__((always_inline)) inline void eft_sqrt_ulp_apply(EftPairsCtx& c) {
  uint8_t rep = c.rep;
  __ubuf__ uint8_t* m_pos = ub_as<uint8_t>(c.dpl2);
  __ubuf__ uint8_t* m_odd = ub_as<uint8_t>(c.dph0);
  __ubuf__ uint8_t* m_ugt = ub_as<uint8_t>(c.t2);
  __ubuf__ uint8_t* m_uge = ub_as<uint8_t>(c.t3);
  __ubuf__ uint8_t* m_dlt = ub_as<uint8_t>(c.t4);
  __ubuf__ uint8_t* m_dle = ub_as<uint8_t>(c.t5);
  Alu62::s3(rep, c.t0, c.ph1, c.t0);
  Alu62::sc(rep, 2.0f, c.t1, c.t1);
  Alu62::s3(rep, c.dph1, c.ph0, c.ph0);
  Alu62::a3b(rep, c.dph1, c.pl0, c.pl0);
  Alu62::a3b(rep, c.t0, c.t4, c.t0);
  Alu62::a3b(rep, c.t0, c.t1, c.pl1);
  Alu62::s3b(rep, c.vl, c.pl1, c.dph2);
  Alu62::a3(rep, c.dph2, c.ph2, c.ph2);
  Alu62::a3b(rep, c.dph2, c.pl2, c.pl2);
  Alu62::a3(rep, c.ph0, c.ph2, c.ph0);
  Alu62::a3b(rep, c.pl0, c.pl2, c.pl0);
  va_gt(m_ugt, c.ph0, 0.0f, rep);
  va_ge(m_uge, c.ph0, 0.0f, rep);
  va_lt(m_dlt, c.pl0, 0.0f, rep);
  va_le_b(m_dle, c.pl0, 0.0f, rep);
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(m_uge), ub_as<uint16_t>(m_uge), ub_as<uint16_t>(m_odd), 1);
  va_and_b(ub_as<uint16_t>(m_dle), ub_as<uint16_t>(m_dle), ub_as<uint16_t>(m_odd), 1);
  va_or(ub_as<uint16_t>(m_ugt), ub_as<uint16_t>(m_ugt), ub_as<uint16_t>(m_uge), 1);
  va_or_b(ub_as<uint16_t>(m_dlt), ub_as<uint16_t>(m_dlt), ub_as<uint16_t>(m_dle), 1);
  va_and(ub_as<uint16_t>(m_ugt), ub_as<uint16_t>(m_ugt), ub_as<uint16_t>(m_pos), 1);
  va_and(ub_as<uint16_t>(m_dlt), ub_as<uint16_t>(m_dlt), ub_as<uint16_t>(m_pos), 1);
  Alu62::mf();
  Alu62::sync_v();
  m_cmp(c.dpl1);
  va_sel_s(c.t0, c.dpl0, m_ugt, rep, 1, 1, 1, 8, 8, 1, 1);
  va_sel_s(c.t1, c.dpl0, m_dlt, rep, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_add_b(ub_as<int32_t>(c.d_out), ub_as<int32_t>(c.d_out), ub_as<int32_t>(c.t0), rep);
  va_sub(ub_as<int32_t>(c.d_out), ub_as<int32_t>(c.d_out), ub_as<int32_t>(c.t1), rep);
}

__aicore__ __attribute__((always_inline)) inline void
eft_pairs_engine(__ubuf__ float* ws, __ubuf__ uint64_t* mask_out, __ubuf__ float* pix, __ubuf__ float* piy,
                 __ubuf__ float* piz, __ubuf__ float* pjx, __ubuf__ float* pjy, __ubuf__ float* pjz,
                 __ubuf__ float* sx, __ubuf__ float* sy, __ubuf__ float* sz, const float* mat, float rc2_h,
                 float rc2_l, uint8_t rep, int32_t smode, bool add_pl = false, bool fast_col = false) {
  EftPairsCtx c;
  eft_init_ctx(c, ws, rep);
  Alu62::mf();
  v3_sub_b(c.dph0, pix, pjx, c.dph1, piy, pjy, c.dph2, piz, pjz, rep);
  v3_sub_b(c.t3, c.dph0, pix, c.t4, c.dph1, piy, c.t5, c.dph2, piz, rep);
  v3_sub(c.u0, c.dph0, c.t3, c.u1, c.dph1, c.t4, c.u2, c.dph2, c.t5, rep);
  v3_add_b(c.t0, pjx, c.t3, c.t1, pjy, c.t4, c.t2, pjz, c.t5, rep);
  v3_sub_b(c.u0, pix, c.u0, c.u1, piy, c.u1, c.u2, piz, c.u2, rep);
  v3_sub(c.dpl0, c.u0, c.t0, c.dpl1, c.u1, c.t1, c.dpl2, c.u2, c.t2, rep);
  if (add_pl) {
    Alu62::sync_v();
    v3_add(c.dpl0, c.dpl0, c.pl0, c.dpl1, c.dpl1, c.pl1, c.dpl2, c.dpl2, c.pl2, rep);
  }
  if (smode == 0 && fast_col) {
    eft_fast_col_shift(c, sx, sy, sz, mat);
  } else {
    eft_row_loop(c, sx, sy, sz, mat, smode);
  }
  eft_sqr_sum(c);
  eft_sqrt_newton(c, mask_out, rc2_h, rc2_l);
  eft_sqrt_ulp_prep(c);
  eft_sqrt_ulp_apply(c);
}

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_EFT_H_

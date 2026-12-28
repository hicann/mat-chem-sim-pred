/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_V3_H_
#define PBC_FIXEDK_CORE_V3_H_

#include "pbc_fixedk_core_isa2.h"

namespace pbc_fusion_v62 {

template <typename R>
__aicore__ __attribute__((always_inline)) inline void va_rintf(__ubuf__ float* d, __ubuf__ float* x, R r) {
  vconv_f322f32r(d, x, uint8_t(r), 1, 1, 8, 8);
}
template <typename R>
__aicore__ __attribute__((always_inline)) inline void va_rintf_b(__ubuf__ float* d, __ubuf__ float* x, R r) {
  vconv_f322f32r(d, x, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_rintf_s(__ubuf__ float* d, __ubuf__ float* x, R r, D db,
                                                                 S sb, DR dr, SR sr) {
  vconv_f322f32r(d, x, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename D, typename S, typename R>
__aicore__ __attribute__((always_inline)) inline void va_rints(D d, S x, R r) {
  vconv_f322s32r(d, x, uint8_t(r), 1, 1, 8, 8);
}
template <typename D, typename S, typename R>
__aicore__ __attribute__((always_inline)) inline void va_rints_b(D d, S x, R r) {
  vconv_f322s32r(d, x, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename D, typename S, typename R, typename DB, typename SB, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_rints_s(D d, S x, R r, DB db, SB sb, DR dr, SR sr) {
  vconv_f322s32r(d, x, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename D, typename S, typename R>
__aicore__ __attribute__((always_inline)) inline void va_floors(D d, S x, R r) {
  vconv_f322s32f(d, x, uint8_t(r), 1, 1, 8, 8);
}
template <typename D, typename S, typename R, typename DB, typename SB, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_floors_s(D d, S x, R r, DB db, SB sb, DR dr, SR sr) {
  vconv_f322s32f(d, x, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename D, typename S, typename R>
__aicore__ __attribute__((always_inline)) inline void va_i2f(D d, S x, R r) {
  vconv_s322f32(d, x, uint8_t(r), 1, 1, 8, 8);
}
template <typename D, typename S, typename R>
__aicore__ __attribute__((always_inline)) inline void va_i2f_b(D d, S x, R r) {
  vconv_s322f32(d, x, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename D, typename S, typename R, typename DB, typename SB, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_i2f_s(D d, S x, R r, DB db, SB sb, DR dr, SR sr) {
  vconv_s322f32(d, x, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <Order_t O, typename D, typename S>
__aicore__ __attribute__((always_inline)) inline void va_cmax(D d, S x, uint8_t r, uint16_t db, uint16_t sb,
                                                              uint8_t sr) {
  vcmax(d, x, r, db, sb, sr, O);
}
template <typename D, typename A>
__aicore__ __attribute__((always_inline)) inline void va_mrg4(D d, A a, uint64_t l, uint64_t c) {
  vmrgsort4(d, a, l, c);
}
__aicore__ __attribute__((always_inline)) inline void va_brcb(__ubuf__ uint32_t* d, __ubuf__ uint32_t* x, uint16_t db,
                                                              uint16_t dr, uint8_t r) {
  vbrcb(d, x, db, dr, r);
}
__aicore__ __attribute__((always_inline)) inline void va_gath(__ubuf__ uint32_t* d, __ubuf__ uint32_t* o, uint32_t b,
                                                              uint8_t dr, uint8_t r) {
  vgather(d, o, b, dr, r);
}
__aicore__ __attribute__((always_inline)) inline void va_red(__ubuf__ uint32_t* d, __ubuf__ uint32_t* a,
                                                             __ubuf__ uint32_t* b, uint8_t r, uint16_t sb, uint8_t p,
                                                             uint8_t s0, uint8_t s1) {
  vreducev2(d, a, b, r, sb, p, s0, s1);
}
__aicore__ __attribute__((always_inline)) inline void va_sort(__ubuf__ float* d, __ubuf__ float* k,
                                                              __ubuf__ uint32_t* v, uint8_t r) {
  vbitsort(d, k, v, r);
}

template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_add(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                             __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                             __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  Alu62::a3(r, a0, b0, d0);
  Alu62::a3(r, a1, b1, d1);
  Alu62::a3(r, a2, b2, d2);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_add_b(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                               __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                               __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  v3_add(d0, a0, b0, d1, a1, b1, d2, a2, b2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_sub(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                             __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                             __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  Alu62::s3(r, a0, b0, d0);
  Alu62::s3(r, a1, b1, d1);
  Alu62::s3(r, a2, b2, d2);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_sub_b(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                               __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                               __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  v3_sub(d0, a0, b0, d1, a1, b1, d2, a2, b2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_mul(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                             __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                             __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  Alu62::m3(r, a0, b0, d0);
  Alu62::m3(r, a1, b1, d1);
  Alu62::m3(r, a2, b2, d2);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_mul_b(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                               __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                               __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  v3_mul(d0, a0, b0, d1, a1, b1, d2, a2, b2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_mla(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                             __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                             __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  Alu62::f3(r, a0, b0, d0);
  Alu62::f3(r, a1, b1, d1);
  Alu62::f3(r, a2, b2, d2);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_mla_b(__ubuf__ T* d0, __ubuf__ T* a0, __ubuf__ T* b0,
                                                               __ubuf__ T* d1, __ubuf__ T* a1, __ubuf__ T* b1,
                                                               __ubuf__ T* d2, __ubuf__ T* a2, __ubuf__ T* b2, R r) {
  v3_mla(d0, a0, b0, d1, a1, b1, d2, a2, b2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_scale(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                               __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                               T c2, R r) {
  Alu62::sc(r, c0, x0, d0);
  Alu62::sc(r, c1, x1, d1);
  Alu62::sc(r, c2, x2, d2);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_scale_b(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                                 __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                                 T c2, R r) {
  v3_scale(d0, x0, c0, d1, x1, c1, d2, x2, c2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_bias(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                              __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                              T c2, R r) {
  va_bias(d0, x0, c0, r);
  va_bias(d1, x1, c1, r);
  va_bias(d2, x2, c2, r);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_bias_b(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                                __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                                T c2, R r) {
  v3_bias(d0, x0, c0, d1, x1, c1, d2, x2, c2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_axpy(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                              __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                              T c2, R r) {
  va_axpy(d0, x0, c0, r);
  va_axpy(d1, x1, c1, r);
  va_axpy(d2, x2, c2, r);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_axpy_b(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                                __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                                T c2, R r) {
  v3_axpy(d0, x0, c0, d1, x1, c1, d2, x2, c2, r);
  pipe_barrier(PIPE_V);
}
template <typename T0, typename T1, typename T2, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_dup(__ubuf__ T0* d0, T0 c0, __ubuf__ T1* d1, T1 c1,
                                                             __ubuf__ T2* d2, T2 c2, R r) {
  Alu62::dp(r, c0, d0);
  Alu62::dp(r, c1, d1);
  Alu62::dp(r, c2, d2);
}
template <typename T0, typename T1, typename T2, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_dup_b(__ubuf__ T0* d0, T0 c0, __ubuf__ T1* d1, T1 c1,
                                                               __ubuf__ T2* d2, T2 c2, R r) {
  v3_dup(d0, c0, d1, c1, d2, c2, r);
  pipe_barrier(PIPE_V);
}
template <typename R>
__aicore__ __attribute__((always_inline)) inline void v3_rintf(__ubuf__ float* d0, __ubuf__ float* x0,
                                                               __ubuf__ float* d1, __ubuf__ float* x1,
                                                               __ubuf__ float* d2, __ubuf__ float* x2, R r) {
  va_rintf(d0, x0, r);
  va_rintf(d1, x1, r);
  va_rintf(d2, x2, r);
}
template <typename R>
__aicore__ __attribute__((always_inline)) inline void v3_rintf_b(__ubuf__ float* d0, __ubuf__ float* x0,
                                                                 __ubuf__ float* d1, __ubuf__ float* x1,
                                                                 __ubuf__ float* d2, __ubuf__ float* x2, R r) {
  v3_rintf(d0, x0, d1, x1, d2, x2, r);
  pipe_barrier(PIPE_V);
}
template <typename D0, typename S0, typename D1, typename S1, typename D2, typename S2, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_rints(D0 d0, S0 x0, D1 d1, S1 x1, D2 d2, S2 x2, R r) {
  va_rints(d0, x0, r);
  va_rints(d1, x1, r);
  va_rints(d2, x2, r);
}
template <typename D0, typename S0, typename D1, typename S1, typename D2, typename S2, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_rints_b(D0 d0, S0 x0, D1 d1, S1 x1, D2 d2, S2 x2, R r) {
  v3_rints(d0, x0, d1, x1, d2, x2, r);
  pipe_barrier(PIPE_V);
}
template <typename D0, typename S0, typename D1, typename S1, typename D2, typename S2, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_i2f(D0 d0, S0 x0, D1 d1, S1 x1, D2 d2, S2 x2, R r) {
  va_i2f(d0, x0, r);
  va_i2f(d1, x1, r);
  va_i2f(d2, x2, r);
}
template <typename D0, typename S0, typename D1, typename S1, typename D2, typename S2, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_i2f_b(D0 d0, S0 x0, D1 d1, S1 x1, D2 d2, S2 x2, R r) {
  v3_i2f(d0, x0, d1, x1, d2, x2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_abs(__ubuf__ T* d0, __ubuf__ T* x0, __ubuf__ T* d1,
                                                             __ubuf__ T* x1, __ubuf__ T* d2, __ubuf__ T* x2, R r) {
  va_abs(d0, x0, r);
  va_abs(d1, x1, r);
  va_abs(d2, x2, r);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_abs_b(__ubuf__ T* d0, __ubuf__ T* x0, __ubuf__ T* d1,
                                                               __ubuf__ T* x1, __ubuf__ T* d2, __ubuf__ T* x2, R r) {
  v3_abs(d0, x0, d1, x1, d2, x2, r);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_maxs(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                              __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                              T c2, R r) {
  va_maxs(d0, x0, c0, r);
  va_maxs(d1, x1, c1, r);
  va_maxs(d2, x2, c2, r);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void v3_mins(__ubuf__ T* d0, __ubuf__ T* x0, T c0, __ubuf__ T* d1,
                                                              __ubuf__ T* x1, T c1, __ubuf__ T* d2, __ubuf__ T* x2,
                                                              T c2, R r) {
  va_mins(d0, x0, c0, r);
  va_mins(d1, x1, c1, r);
  va_mins(d2, x2, c2, r);
}
template <typename R>
__aicore__ __attribute__((always_inline)) inline void v3_copy_f32(__ubuf__ float* d0, __ubuf__ float* s0,
                                                                  __ubuf__ float* d1, __ubuf__ float* s1,
                                                                  __ubuf__ float* d2, __ubuf__ float* s2, R r) {
  va_or(ub_as<uint16_t>(d0), ub_as<uint16_t>(s0), ub_as<uint16_t>(s0), r);
  va_or(ub_as<uint16_t>(d1), ub_as<uint16_t>(s1), ub_as<uint16_t>(s1), r);
  va_or(ub_as<uint16_t>(d2), ub_as<uint16_t>(s2), ub_as<uint16_t>(s2), r);
}
__aicore__ static constexpr uint64_t pack_mrg_cfg(uint8_t rep, uint8_t valid_bits) {
  return uint64_t(rep) | (uint64_t(valid_bits) << 8);
}
__aicore__ static constexpr uint64_t pack_mrg_lens(uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3) {
  return uint64_t(l0) | (uint64_t(l1) << 16) | (uint64_t(l2) << 32) | (uint64_t(l3) << 48);
}

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_V3_H_

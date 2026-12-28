/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_ISA2_H_
#define PBC_FIXEDK_CORE_ISA2_H_

#include "pbc_fixedk_core_isa1.h"

namespace pbc_fusion_v62 {

struct Alu62 {
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void a3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_add(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void a3b(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_add_b(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void s3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_sub(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void s3b(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_sub_b(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void m3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_mul(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void m3b(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_mul_b(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void f3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_mla(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void f3b(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_mla_b(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void sc(R r, T k, __ubuf__ T* a, __ubuf__ T* d) {
    va_scale(d, a, k, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void scb(R r, T k, __ubuf__ T* a, __ubuf__ T* d) {
    va_scale(d, a, k, r);
    bar_v();
  }
  static __aicore__ __attribute__((always_inline)) inline void rd(uint32_t nb, __gm__ const void* s,
                                                                  __ubuf__ void* d) {
    gm_read_a(d, s, nb);
  }
  static __aicore__ __attribute__((always_inline)) inline void wr(uint32_t nb, __ubuf__ void* s, __gm__ void* d) {
    gm_write_a(d, s, nb);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void mn3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_min(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void mx3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_max(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void an3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_and(d, a, b, r);
  }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void or3(R r, __ubuf__ T* a, __ubuf__ T* b, __ubuf__ T* d) {
    va_or(d, a, b, r);
  }
  static __aicore__ __attribute__((always_inline)) inline void sync_v() { bar_v(); }
  static __aicore__ __attribute__((always_inline)) inline void mf() { m_full(); }
  static __aicore__ __attribute__((always_inline)) inline void mn() { m_norm(); }
  static __aicore__ __attribute__((always_inline)) inline void mc() { m_cnt(); }
  static __aicore__ __attribute__((always_inline)) inline void ms(uint64_t lo, uint64_t hi) { m_set(hi, lo); }
  template <typename T, typename R>
  static __aicore__ __attribute__((always_inline)) inline void dp(R r, T v, __ubuf__ T* d) {
    T cv = v;
    vector_dup(d, cv, uint8_t(r), 1, 1, 8, 0);
  }
  template <typename T> static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* ptr(uint64_t o) {
    return reinterpret_cast<__ubuf__ T*>(o);
  }
  static __aicore__ __attribute__((always_inline)) inline __ubuf__ float* pf(uint64_t o) {
    return reinterpret_cast<__ubuf__ float*>(o);
  }
  static __aicore__ __attribute__((always_inline)) inline __ubuf__ int32_t* pi(uint64_t o) {
    return reinterpret_cast<__ubuf__ int32_t*>(o);
  }
  static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint32_t* pu(uint64_t o) {
    return reinterpret_cast<__ubuf__ uint32_t*>(o);
  }
  static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint16_t* ph(uint64_t o) {
    return reinterpret_cast<__ubuf__ uint16_t*>(o);
  }
  static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint8_t* pb(uint64_t o) {
    return reinterpret_cast<__ubuf__ uint8_t*>(o);
  }
};

template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_scale_b(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vmuls(d, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_scale_s(__ubuf__ T* d, __ubuf__ T* x, T c, R r, D db, S sb,
                                                                 DR dr, SR sr) {
  T cv = c;
  vmuls(d, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_bias(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vadds(d, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_bias_b(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vadds(d, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_bias_s(__ubuf__ T* d, __ubuf__ T* x, T c, R r, D db, S sb,
                                                                DR dr, SR sr) {
  T cv = c;
  vadds(d, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_axpy(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vaxpy(d, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_axpy_b(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vaxpy(d, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_axpy_s(__ubuf__ T* d, __ubuf__ T* x, T c, R r, D db, S sb,
                                                                DR dr, SR sr) {
  T cv = c;
  vaxpy(d, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_maxs(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vmaxs(d, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_maxs_s(__ubuf__ T* d, __ubuf__ T* x, T c, R r, D db, S sb,
                                                                DR dr, SR sr) {
  T cv = c;
  vmaxs(d, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void va_maxs_ext(__ubuf__ T* d, __ubuf__ T* x, T c, uint8_t r,
                                                                  uint16_t db, uint16_t sb, uint8_t dr, uint8_t sr,
                                                                  bool f0, bool f1) {
  T cv = c;
  vmaxs(d, x, cv, r, db, sb, dr, sr, f0, f1);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_mins(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vmins(d, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_mins_s(__ubuf__ T* d, __ubuf__ T* x, T c, R r, D db, S sb,
                                                                DR dr, SR sr) {
  T cv = c;
  vmins(d, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void va_mins_ext(__ubuf__ T* d, __ubuf__ T* x, T c, uint8_t r,
                                                                  uint16_t db, uint16_t sb, uint8_t dr, uint8_t sr,
                                                                  bool f0, bool f1) {
  T cv = c;
  vmins(d, x, cv, r, db, sb, dr, sr, f0, f1);
}
template <typename D, typename S, typename H, typename R>
__aicore__ __attribute__((always_inline)) inline void va_shl(D d, S x, H h, R r) {
  vshl(d, x, h, uint8_t(r), 1, 1, 8, 8);
}
template <typename D, typename S, typename H, typename R, typename DB, typename SB, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_shl_s(D d, S x, H h, R r, DB db, SB sb, DR dr, SR sr) {
  vshl(d, x, h, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_dup(__ubuf__ T* d, T c, R r) {
  T cv = c;
  vector_dup(d, cv, uint8_t(r), 1, 1, 8, 0);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_dup_b(__ubuf__ T* d, T c, R r) {
  T cv = c;
  vector_dup(d, cv, uint8_t(r), 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_dup_s(__ubuf__ T* d, T c, R r, D db, S sb, DR dr, SR sr) {
  T cv = c;
  vector_dup(d, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_abs(__ubuf__ T* d, __ubuf__ T* x, R r) {
  vabs(d, x, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_abs_b(__ubuf__ T* d, __ubuf__ T* x, R r) {
  vabs(d, x, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_abs_s(__ubuf__ T* d, __ubuf__ T* x, R r, D db, S sb, DR dr,
                                                               SR sr) {
  vabs(d, x, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_sqrt(__ubuf__ T* d, __ubuf__ T* x, R r) {
  vsqrt(d, x, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_sqrt_b(__ubuf__ T* d, __ubuf__ T* x, R r) {
  vsqrt(d, x, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_sqrt_s(__ubuf__ T* d, __ubuf__ T* x, R r, D db, S sb, DR dr,
                                                                SR sr) {
  vsqrt(d, x, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void va_rec_s(__ubuf__ T* d, __ubuf__ T* x, uint8_t r, uint16_t db,
                                                               uint16_t sb, uint8_t dr, uint8_t sr) {
  vrec(d, x, r, db, sb, dr, sr);
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void va_rec_sb(__ubuf__ T* d, __ubuf__ T* x, uint8_t r, uint16_t db,
                                                                uint16_t sb, uint8_t dr, uint8_t sr) {
  vrec(d, x, r, db, sb, dr, sr);
  pipe_barrier(PIPE_V);
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void va_div_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, uint8_t r,
                                                               uint16_t db, uint16_t ab, uint16_t bb, uint8_t dr,
                                                               uint8_t ar, uint8_t br) {
  vdiv(d, a, b, r, db, ab, bb, dr, ar, br);
}
template <typename D, typename S>
__aicore__ __attribute__((always_inline)) inline void va_f2h_s(D d, S x, uint8_t r, uint16_t db, uint16_t sb,
                                                               uint8_t dr, uint8_t sr) {
  vconv_f322f16(d, x, r, db, sb, dr, sr);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_lt(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_lt(m, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_lt_b(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_lt(m, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_lt_s(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r, D db,
                                                              S sb, DR dr, SR sr) {
  T cv = c;
  vcmpvs_lt(m, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_le(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_le(m, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_le_b(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_le(m, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_le_s(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r, D db,
                                                              S sb, DR dr, SR sr) {
  T cv = c;
  vcmpvs_le(m, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_gt(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_gt(m, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_gt_b(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_gt(m, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_gt_s(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r, D db,
                                                              S sb, DR dr, SR sr) {
  T cv = c;
  vcmpvs_gt(m, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_ge(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_ge(m, x, cv, uint8_t(r), 1, 1, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_ge_b(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vcmpvs_ge(m, x, cv, uint8_t(r), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename S, typename DR, typename SR>
__aicore__ __attribute__((always_inline)) inline void va_ge_s(__ubuf__ uint8_t* m, __ubuf__ T* x, T c, R r, D db,
                                                              S sb, DR dr, SR sr) {
  T cv = c;
  vcmpvs_ge(m, x, cv, uint8_t(r), uint16_t(db), uint16_t(sb), uint8_t(dr), uint8_t(sr));
}

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_ISA2_H_

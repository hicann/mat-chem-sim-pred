/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_TOPK_H_
#define PBC_FIXEDK_CORE_TOPK_H_

#include "pbc_fixedk_core_fp.h"

namespace pbc_fusion_v62 {

struct TopKOps {
  __aicore__ inline static void push_cand(float d, int32_t j, int32_t lim, float* best_d, int32_t* best_j,
                                          int32_t& cnt) {
    int32_t slot = -1;
    if (cnt < lim) {
      slot = cnt;
      ++cnt;
    } else if (d < best_d[lim - 1] || (d == best_d[lim - 1] && j < best_j[lim - 1])) {
      slot = lim - 1;
    }
    if (slot < 0) { return; }
    while (slot > 0) {
      float pd = best_d[slot - 1];
      int32_t pj = best_j[slot - 1];
      if (pd < d || (pd == d && pj <= j)) { break; }
      best_d[slot] = pd;
      best_j[slot] = pj;
      --slot;
    }
    best_d[slot] = d;
    best_j[slot] = j;
  }

  template <typename PD> __aicore__ inline static bool has_near_tie(PD best_d, int32_t n, float tol) {
    for (int32_t k = 1; k < n; ++k) {
      if ((best_d[k] - best_d[k - 1]) < tol) { return true; }
    }
    return false;
  }

  __aicore__ __attribute__((always_inline)) static inline void swap_u32(uint32_t& a, uint32_t& b) {
    if (a > b) {
      uint32_t t = a;
      a = b;
      b = t;
    }
  }

  __aicore__ __attribute__((always_inline)) static inline void sort_run2(__ubuf__ uint32_t* out_j, int32_t p) {
    if ((p & 1) == 0) {
      __ubuf__ uint64_t* wptr = ub_as<uint64_t>(out_j + p);
      uint64_t w = wptr[0];
      uint32_t a = uint32_t(w);
      uint32_t b = uint32_t(w >> 32);
      if (a > b) { wptr[0] = uint64_t(b) | (uint64_t(a) << 32); }
      return;
    }
    uint32_t a = out_j[p];
    uint32_t b = out_j[p + 1];
    if (a > b) {
      out_j[p] = b;
      out_j[p + 1] = a;
    }
  }

  __aicore__ __attribute__((always_inline)) static inline void sort_run3(__ubuf__ uint32_t* out_j, int32_t p) {
    uint32_t a = out_j[p];
    uint32_t b = out_j[p + 1];
    uint32_t c = out_j[p + 2];
    if (a > b || b > c) {
      swap_u32(a, b);
      swap_u32(b, c);
      swap_u32(a, b);
      out_j[p] = a;
      out_j[p + 1] = b;
      out_j[p + 2] = c;
    }
  }

  __aicore__ __attribute__((always_inline)) static inline void sort_run4(__ubuf__ uint32_t* out_j, int32_t p) {
    uint32_t a = out_j[p];
    uint32_t b = out_j[p + 1];
    uint32_t c = out_j[p + 2];
    uint32_t d = out_j[p + 3];
    if (a > b || b > c || c > d) {
      swap_u32(a, b);
      swap_u32(c, d);
      swap_u32(a, c);
      swap_u32(b, d);
      swap_u32(b, c);
      out_j[p] = a;
      out_j[p + 1] = b;
      out_j[p + 2] = c;
      out_j[p + 3] = d;
    }
  }

  __aicore__ __attribute__((always_inline)) static inline void sort_run_ins(__ubuf__ uint32_t* out_j, int32_t p,
                                                                            int32_t hi) {
    for (int32_t i = p + 1; i < hi; ++i) {
      uint32_t key = out_j[i];
      int32_t q = i - 1;
      while (q >= p && out_j[q] > key) {
        out_j[q + 1] = out_j[q];
        --q;
      }
      out_j[q + 1] = key;
    }
  }

  __aicore__ __attribute__((always_inline)) static inline int32_t find_run_end(int32_t p, int32_t cnt, uint64_t m0,
                                                                               uint64_t m1) {
    int32_t hi = cnt;
    if (p < 64) {
      uint64_t inv0 = ~(m0 >> p);
      if (inv0 != 0ULL) {
        hi = p + ctz64(inv0) + 1;
      } else {
        uint64_t inv1 = ~m1;
        hi = (inv1 != 0ULL) ? (64 + ctz64(inv1) + 1) : cnt;
      }
    } else {
      uint64_t inv1 = ~(m1 >> (p - 64));
      hi = (inv1 != 0ULL) ? (p + ctz64(inv1) + 1) : cnt;
    }
    return (hi > cnt) ? cnt : hi;
  }

  __aicore__ static void sort_tied_runs(__ubuf__ float* out_d, __ubuf__ uint32_t* out_j, int32_t cnt, int32_t lim,
                                        uint64_t m0, uint64_t m1) {
    (void)out_d;
    int32_t take = (lim > cnt) ? cnt : lim;
    while ((m0 | m1) != 0ULL) {
      int32_t p = (m0 != 0ULL) ? ctz64(m0) : (64 + ctz64(m1));
      if (p >= take) { break; }
      int32_t hi = find_run_end(p, cnt, m0, m1);
      int32_t span = hi - p;
      if (span == 2) {
        sort_run2(out_j, p);
      } else if (span == 3) {
        sort_run3(out_j, p);
      } else if (span == 4) {
        sort_run4(out_j, p);
      } else {
        sort_run_ins(out_j, p, hi);
      }
      if (hi >= 64) {
        m0 = 0ULL;
        int32_t rem = hi - 64;
        if (rem >= 64) {
          m1 = 0ULL;
        } else if (rem > 0) {
          m1 &= ~((1ULL << rem) - 1ULL);
        }
      } else {
        m0 &= ~((1ULL << hi) - 1ULL);
      }
    }
  }
};

__aicore__ static void build_index_lut(__ubuf__ uint32_t* idx_out, __ubuf__ uint32_t* off3_out,
                                       __ubuf__ uint32_t* off1_out, __ubuf__ float* tmp_a, __ubuf__ float* tmp_b,
                                       uint8_t rep_n) {
  for (int32_t k = 0; k < 8; ++k) { tmp_a[k] = float(k); }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(0xFFULL, 0ULL);
  va_bias_b(tmp_a + 8, tmp_a, 8.0f, 1);
  Alu62::ms(0xFFFFULL, 0ULL);
  va_bias_b(tmp_a + 16, tmp_a, 16.0f, 1);
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_bias_b(tmp_a + 32, tmp_a, 32.0f, 1);
  Alu62::mf();
  if (rep_n > 1u) { va_bias_b(tmp_a + 64, tmp_a, 64.0f, 1); }
  va_rints(ub_as<int32_t>(idx_out), tmp_a, rep_n);
  Alu62::sc(rep_n, 12.0f, tmp_a, tmp_b);
  va_scale_b(tmp_b + 128, tmp_a, 4.0f, rep_n);
  va_rints(ub_as<int32_t>(off3_out), tmp_b, rep_n);
  va_bias_b(tmp_b + 128, tmp_b + 128, 4.0f, rep_n);
  va_rints_b(ub_as<int32_t>(off1_out), tmp_b + 128, rep_n);
}

__aicore__ __attribute__((always_inline)) inline void sterbenz_shift_vec(__ubuf__ float* ws, int32_t st,
                                                                         const float* mat, const float* inv,
                                                                         bool is_diag, uint8_t rep) {
  __ubuf__ float* sx = ws + 2 * st;
  __ubuf__ float* sy = ws + 3 * st;
  __ubuf__ float* sz = ws + 4 * st;
  __ubuf__ float* dpx = ws + 5 * st;
  __ubuf__ float* dpy = ws + 6 * st;
  __ubuf__ float* dpz = ws + 7 * st;
  __ubuf__ float* t0 = ws + 8 * st;
  __ubuf__ float* t1 = ws + 9 * st;
  __ubuf__ float* t2 = ws + 10 * st;
  __ubuf__ float* t3 = ws + 11 * st;
  __ubuf__ float* t4 = ws + 12 * st;
  __ubuf__ float* t5 = ws + 13 * st;
  __ubuf__ int32_t* six = ub_as<int32_t>(ws + 14 * st);
  if (is_diag) {
    v3_scale_b(t0, dpx, inv[0], t1, dpy, inv[4], t2, dpz, inv[8], rep);
    v3_rints_b(six, t0, ub_as<int32_t>(t3), t1, ub_as<int32_t>(t4), t2, rep);
    v3_i2f_b(sx, six, sy, ub_as<int32_t>(t3), sz, ub_as<int32_t>(t4), rep);
    v3_scale_b(t0, sx, mat[0], t1, sy, mat[4], t2, sz, mat[8], rep);
    return;
  }
  v3_scale(t0, dpx, inv[0], t1, dpx, inv[1], t2, dpx, inv[2], rep);
  v3_scale_b(t3, dpy, inv[3], t4, dpy, inv[4], t5, dpy, inv[5], rep);
  v3_add_b(t0, t0, t3, t1, t1, t4, t2, t2, t5, rep);
  v3_scale_b(t3, dpz, inv[6], t4, dpz, inv[7], t5, dpz, inv[8], rep);
  v3_add_b(t0, t0, t3, t1, t1, t4, t2, t2, t5, rep);
  v3_rints_b(six, t0, ub_as<int32_t>(t3), t1, ub_as<int32_t>(t4), t2, rep);
  v3_i2f_b(sx, six, sy, ub_as<int32_t>(t3), sz, ub_as<int32_t>(t4), rep);
  v3_scale(t0, sx, mat[0], t1, sx, mat[1], t2, sx, mat[2], rep);
  v3_scale_b(t3, sy, mat[3], t4, sy, mat[4], t5, sy, mat[5], rep);
  v3_add_b(t0, t0, t3, t1, t1, t4, t2, t2, t5, rep);
  v3_scale_b(t3, sz, mat[6], t4, sz, mat[7], t5, sz, mat[8], rep);
  v3_add_b(t0, t0, t3, t1, t1, t4, t2, t2, t5, rep);
}

__aicore__ static bool sterbenz_eval_1vn(__ubuf__ float* ws, __ubuf__ uint64_t* mask_out, float pix, float piy,
                                         float piz, __ubuf__ float* pjx, __ubuf__ float* pjy, __ubuf__ float* pjz,
                                         __ubuf__ float* neg_pjx, __ubuf__ float* neg_pjy, __ubuf__ float* neg_pjz,
                                         const float* mat, const float* inv, bool is_diag, float rc_hi, uint8_t rep,
                                         bool do_sqrt) {
  int32_t st = int32_t(rep) * 64;
  __ubuf__ float* d_out = ws;
  __ubuf__ float* d2 = ws + st;
  __ubuf__ float* dpx = ws + 5 * st;
  __ubuf__ float* dpy = ws + 6 * st;
  __ubuf__ float* dpz = ws + 7 * st;
  __ubuf__ float* t0 = ws + 8 * st;
  __ubuf__ float* t1 = ws + 9 * st;
  __ubuf__ float* t2 = ws + 10 * st;
  __ubuf__ float* t3 = ws + 11 * st;
  __ubuf__ float* t4 = ws + 12 * st;
  __ubuf__ float* t5 = ws + 13 * st;
  v3_bias_b(dpx, neg_pjx, pix, dpy, neg_pjy, piy, dpz, neg_pjz, piz, rep);
  sterbenz_shift_vec(ws, st, mat, inv, is_diag, rep);
  v3_maxs(dpx, t0, 0.0f, dpy, t1, 0.0f, dpz, t2, 0.0f, rep);
  v3_mins(t3, t0, 0.0f, t4, t1, 0.0f, t5, t2, 0.0f, rep);
  Alu62::sync_v();
  v3_scale(t0, dpx, -1.0f, t1, dpy, -1.0f, t2, dpz, -1.0f, rep);
  v3_add_b(t3, pjx, t3, t4, pjy, t4, t5, pjz, t5, rep);
  v3_bias_b(t0, t0, pix, t1, t1, piy, t2, t2, piz, rep);
  v3_sub_b(t0, t0, t3, t1, t1, t4, t2, t2, t5, rep);
  v3_mul_b(t0, t0, t0, t1, t1, t1, t2, t2, t2, rep);
  Alu62::a3b(rep, t0, t1, d2);
  Alu62::a3b(rep, d2, t2, d2);
  if (do_sqrt) { va_sqrt(d_out, d2, rep); }
  va_lt(ub_as<uint8_t>(mask_out), d2, rc_hi, rep);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  uint64_t any = 0ULL;
  for (uint8_t r = 0; r < rep; ++r) { any |= mask_out[r]; }
  return any != 0ULL;
}

__aicore__ inline void vec_two_sum_f(__ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* b,
                                     __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, uint8_t rep) {
  Alu62::a3b(rep, a, b, s);
  Alu62::s3b(rep, s, a, t0);
  Alu62::s3b(rep, s, t0, t1);
  Alu62::s3b(rep, a, t1, t2);
  Alu62::s3b(rep, b, t0, t1);
  Alu62::a3b(rep, t2, t1, e);
}

__aicore__ inline void vec_two_sum_sc(__ubuf__ float* s, __ubuf__ float* e, __ubuf__ float* a, float b,
                                      __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2, uint8_t rep) {
  va_bias_b(s, a, b, rep);
  Alu62::s3b(rep, s, a, t0);
  Alu62::s3(rep, s, t0, t1);
  va_scale_b(t2, t0, -1.0f, rep);
  Alu62::s3(rep, a, t1, t0);
  va_bias_b(t2, t2, b, rep);
  Alu62::a3b(rep, t0, t2, e);
}

__aicore__ inline void vec_two_sqr_f(__ubuf__ float* p, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* t0,
                                     __ubuf__ float* t1, __ubuf__ float* t2, __ubuf__ float* t3, __ubuf__ float* t4,
                                     uint8_t rep) {
  Alu62::m3(rep, a, a, p);
  va_scale_b(t0, a, 4097.0f, rep);
  Alu62::s3b(rep, t0, a, t1);
  Alu62::s3b(rep, t0, t1, t2);
  Alu62::s3b(rep, a, t2, t3);
  Alu62::m3(rep, t2, t2, t0);
  Alu62::m3(rep, t2, t3, t1);
  Alu62::m3b(rep, t3, t3, t4);
  Alu62::s3(rep, t0, p, t0);
  va_scale_b(t1, t1, 2.0f, rep);
  Alu62::a3b(rep, t0, t1, t0);
  Alu62::a3b(rep, t0, t4, e);
}

__aicore__ inline void vec_two_prod_sp(__ubuf__ float* p, __ubuf__ float* e, __ubuf__ float* a, __ubuf__ float* a_hi,
                                       __ubuf__ float* a_lo, float b, __ubuf__ float* t0, __ubuf__ float* t1,
                                       __ubuf__ float* t4, __ubuf__ float* t5, uint8_t rep) {
  F64Pair sb = fp_split(b);
  Alu62::sc(rep, b, a, p);
  Alu62::sc(rep, sb.h, a_hi, t4);
  Alu62::sc(rep, sb.l, a_hi, t5);
  Alu62::sc(rep, sb.h, a_lo, t0);
  va_scale_b(t1, a_lo, sb.l, rep);
  Alu62::s3(rep, t4, p, t4);
  Alu62::a3b(rep, t0, t5, t0);
  Alu62::a3b(rep, t4, t0, t4);
  Alu62::a3b(rep, t4, t1, e);
}

__aicore__ inline void knuth_twosum3_v(__ubuf__ float* a0, __ubuf__ float* b0, __ubuf__ float* a1, __ubuf__ float* b1,
                                       __ubuf__ float* a2, __ubuf__ float* b2, __ubuf__ float* s, __ubuf__ float* t,
                                       __ubuf__ float* q, uint8_t rep) {
  __ubuf__ float* s0 = s;
  __ubuf__ float* s1 = s + 144;
  __ubuf__ float* s2 = s + 288;
  __ubuf__ float* t0 = t;
  __ubuf__ float* t1 = t + 144;
  __ubuf__ float* t2 = t + 288;
  __ubuf__ float* q0 = q;
  __ubuf__ float* q1 = q + 144;
  __ubuf__ float* q2 = q + 288;
  v3_add_b(s0, a0, b0, s1, a1, b1, s2, a2, b2, rep);
  v3_sub_b(t0, s0, a0, t1, s1, a1, t2, s2, a2, rep);
  v3_sub(q0, s0, t0, q1, s1, t1, q2, s2, t2, rep);
  v3_sub_b(t0, b0, t0, t1, b1, t1, t2, b2, t2, rep);
  v3_sub_b(q0, a0, q0, q1, a1, q1, q2, a2, q2, rep);
  v3_add(b0, q0, t0, b1, q1, t1, b2, q2, t2, rep);
  v3_copy_f32(a0, s0, a1, s1, a2, s2, rep);
  Alu62::sync_v();
}

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_TOPK_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_ISA1_H_
#define PBC_FIXEDK_CORE_ISA1_H_

#include <cstdint>
#include "kernel_operator.h"
#ifndef NEIGHBOR_LIST_PBC_FIXED_K_OPP
#include "neighbor_list_pbc_fixed_k_tiling.h"
#endif

#define UBF(o) (reinterpret_cast<__ubuf__ float*>(uint64_t(o)))
#define UBI(o) (reinterpret_cast<__ubuf__ int32_t*>(uint64_t(o)))
#define UBU(o) (reinterpret_cast<__ubuf__ uint32_t*>(uint64_t(o)))
#define UBH(o) (reinterpret_cast<__ubuf__ uint16_t*>(uint64_t(o)))
#define UBB(o) (reinterpret_cast<__ubuf__ uint8_t*>(uint64_t(o)))

namespace pbc_fusion_v62 {

struct LimitSpec {
  static constexpr int64_t kMaxK = 128;
  static constexpr int64_t kMicroN = 16;
  static constexpr int64_t kDirectN = 2048;
  static constexpr int32_t kHashSlots = 1 << 15;
  static constexpr int32_t kMaxWorkers = 40;
  static constexpr int32_t kPassChunk = 3072;
  static constexpr int32_t kCsrScratch = 6144;
  static constexpr int32_t kCsrAlign = 6144;
  static constexpr int32_t kPencilCap = 2048;
  static constexpr int32_t kCandCap = 480;
  static constexpr int32_t kCandAlign = 640;
};

struct UbMapAtom {
  static constexpr uint64_t kNum = 0;
  static constexpr uint64_t kDist = 4096;
  static constexpr uint64_t kIdx = 12288;
};

struct UbMapMicro {
  static constexpr uint64_t kNum = 16384;
  static constexpr uint64_t kDist = 20480;
  static constexpr uint64_t kIdx = 36864;
};

struct UbMapFlat {
  static constexpr uint64_t kNum = 512;
  static constexpr uint64_t kDist = 4608;
  static constexpr uint64_t kIdx = 70144;
};

struct UbMapMed {
  static constexpr uint64_t kBox = 0;
  static constexpr uint64_t kNum = 512;
  static constexpr uint64_t kDist = 1024;
  static constexpr uint64_t kIdx = 9216;
  static constexpr uint64_t kPos = 17408;
};

using EvId = decltype(EVENT_ID0);

__aicore__ __attribute__((always_inline)) inline float safe_rcp_f32(float d) {
  if (d == 0.0f) { return 0.0f; }
  return 1.0f / d;
}

__aicore__ __attribute__((always_inline)) inline float safe_div_f32(float a, float b) {
  if (b == 0.0f) { return 0.0f; }
  return a / b;
}

__aicore__ __attribute__((always_inline)) inline int32_t safe_div_i32(int32_t a, int32_t b) {
  if (b == 0) { return 0; }
  return a / b;
}

__aicore__ __attribute__((always_inline)) inline int64_t safe_div_i64(int64_t a, int64_t b) {
  if (b == 0) { return 0; }
  return a / b;
}

__aicore__ __attribute__((always_inline)) inline int32_t safe_mod_i32(int32_t a, int32_t b) {
  if (b == 0) { return 0; }
  return a % b;
}

__aicore__ __attribute__((always_inline)) inline uint64_t pack_bnk(int64_t b, int64_t n, int64_t k) {
  return (uint64_t(uint32_t(b)) << 32) | (uint64_t(uint32_t(n)) << 16) | uint64_t(uint32_t(k));
}

template <typename T> __aicore__ __attribute__((always_inline)) inline __ubuf__ T* ub_at(uint64_t off) {
  return reinterpret_cast<__ubuf__ T*>(off);
}

template <typename T, typename U> __aicore__ __attribute__((always_inline)) inline __ubuf__ T* ub_as(__ubuf__ U* p) {
  return reinterpret_cast<__ubuf__ T*>(p);
}

template <typename T, typename U>
__aicore__ __attribute__((always_inline)) inline const __ubuf__ T* ub_cas(const __ubuf__ U* p) {
  return reinterpret_cast<const __ubuf__ T*>(p);
}

__aicore__ __attribute__((always_inline)) inline void bar_v() { pipe_barrier(PIPE_V); }
__aicore__ __attribute__((always_inline)) inline void bar_all() { pipe_barrier(PIPE_ALL); }
__aicore__ __attribute__((always_inline)) inline void bar_s() { pipe_barrier(PIPE_S); }
__aicore__ __attribute__((always_inline)) inline void bar_m2() { pipe_barrier(PIPE_MTE2); }
__aicore__ __attribute__((always_inline)) inline void bar_m3() { pipe_barrier(PIPE_MTE3); }

template <pipe_t S, pipe_t D, EvId E> __aicore__ __attribute__((always_inline)) inline void sig_p() {
  set_flag(S, D, E);
}

template <pipe_t S, pipe_t D, EvId E> __aicore__ __attribute__((always_inline)) inline void wait_p() {
  wait_flag(S, D, E);
}

template <pipe_t S, pipe_t D, EvId E> __aicore__ __attribute__((always_inline)) inline void xfer_p() {
  set_flag(S, D, E);
  wait_flag(S, D, E);
}

__aicore__ __attribute__((always_inline)) inline void sync_cores() {
  pipe_barrier(PIPE_ALL);
  ffts_cross_core_sync(PIPE_MTE3, uint16_t(0x0801u));
  wait_flag_dev(8);
  pipe_barrier(PIPE_ALL);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void gm_ld_blk(__ubuf__ T* d, __gm__ T* s, int8_t sid, uint16_t nb,
                                                                uint16_t len, uint16_t sg, uint16_t dg) {
  copy_gm_to_ubuf(d, s, sid, nb, len, sg, dg);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void gm_ld_b32(__ubuf__ T* d, __gm__ T* s, int8_t sid, uint16_t nb,
                                                                uint32_t len, uint8_t lp, uint8_t rp, uint32_t sg,
                                                                uint32_t dg) {
  copy_gm_to_ubuf_align_b32(d, s, sid, nb, len, lp, rp, sg, dg);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void gm_st_blk(__gm__ T* d, __ubuf__ T* s, int8_t sid, uint16_t nb,
                                                                uint16_t len, uint16_t sg, uint16_t dg) {
  copy_ubuf_to_gm(d, s, sid, nb, len, sg, dg);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void gm_st_b32(__gm__ T* d, __ubuf__ T* s, int8_t sid, uint16_t nb,
                                                                uint32_t len, uint8_t lp, uint8_t rp, uint32_t sg,
                                                                uint32_t dg) {
  copy_ubuf_to_gm_align_b32(d, s, sid, nb, len, lp, rp, sg, dg);
}

__aicore__ __attribute__((always_inline)) inline void gm_read_a(__ubuf__ void* dst, __gm__ const void* src,
                                                                uint32_t nbytes) {
  if (nbytes == 0u) { return; }
  uint64_t p = reinterpret_cast<uint64_t>(src);
  __gm__ void* sp = const_cast<__gm__ void*>(src);
  if (((p | uint64_t(nbytes)) & 31ULL) != 0ULL) {
    gm_ld_b32(dst, sp, 0, 1, nbytes, 0, 0, 0, 0);
  } else {
    gm_ld_blk(dst, sp, 0, 1, uint16_t(nbytes >> 5), 0, 0);
  }
}

__aicore__ __attribute__((always_inline)) inline void gm_write_a(__gm__ void* dst, __ubuf__ void* src,
                                                                 uint32_t nbytes) {
  if (nbytes == 0u) { return; }
  uint64_t p = reinterpret_cast<uint64_t>(dst);
  if (((p | uint64_t(nbytes)) & 31ULL) != 0ULL) {
    gm_st_b32(dst, src, 0, 1, nbytes, 0, 0, 0, 0);
  } else {
    gm_st_blk(dst, src, 0, 1, uint16_t(nbytes >> 5), 0, 0);
  }
}

__aicore__ __attribute__((always_inline)) inline void m_norm() { set_mask_norm(); }
__aicore__ __attribute__((always_inline)) inline void m_cnt() { set_mask_count(); }
__aicore__ __attribute__((always_inline)) inline void m_set(uint64_t hi, uint64_t lo) { set_vector_mask(hi, lo); }
__aicore__ __attribute__((always_inline)) inline void m_full() {
  set_mask_norm();
  set_vector_mask(~0ULL, ~0ULL);
}
template <typename T> __aicore__ __attribute__((always_inline)) inline void m_cmp(__ubuf__ T* p) { set_cmpmask(p); }
__aicore__ __attribute__((always_inline)) inline uint64_t popcnt64(uint64_t x) { return bcnt1(x); }
__aicore__ __attribute__((always_inline)) inline int32_t ctz32(uint32_t x) {
  uint64_t u = uint64_t(x);
  return int32_t(bcnt1((u & (0ULL - u)) - 1ULL));
}
__aicore__ __attribute__((always_inline)) inline int32_t ctz64(uint64_t x) {
  return int32_t(bcnt1((x & (0ULL - x)) - 1ULL));
}
__aicore__ __attribute__((always_inline)) inline uint64_t pick_word10(uint8_t lane, uint64_t w0, uint64_t w1,
                                                                      uint64_t w2, uint64_t w3, uint64_t w4,
                                                                      uint64_t w5, uint64_t w6, uint64_t w7,
                                                                      uint64_t w8, uint64_t w9) {
  uint64_t arr[10] = {w0, w1, w2, w3, w4, w5, w6, w7, w8, w9};
  return (lane < 9u) ? arr[lane] : w9;
}

template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_add(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vadd(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_add_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vadd(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_add_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vadd(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_sub(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vsub(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_sub_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vsub(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_sub_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vsub(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_mul(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmul(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_mul_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmul(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_mul_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vmul(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_mla(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmla(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_mla_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmla(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_mla_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vmla(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_max(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmax(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_max_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmax(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_max_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vmax(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_min(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmin(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_min_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vmin(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_min_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vmin(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_and(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vand(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_and_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vand(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_and_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                               A ab, B bb, DR dr, AR ar, BR br) {
  vand(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_or(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vor(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_or_b(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r) {
  vor(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}
template <typename T, typename R, typename D, typename A, typename B, typename DR, typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_or_s(__ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, R r, D db,
                                                              A ab, B bb, DR dr, AR ar, BR br) {
  vor(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br));
}
template <typename D, typename A, typename B, typename R>
__aicore__ __attribute__((always_inline)) inline void va_sel(D d, A a, B b, R r, uint8_t mode) {
  vsel(d, a, b, uint8_t(r), 1, 1, 1, 8, 8, 8, mode);
}
template <typename D, typename A, typename B, typename R, typename DB, typename AB, typename BB, typename DR,
          typename AR, typename BR>
__aicore__ __attribute__((always_inline)) inline void va_sel_s(D d, A a, B b, R r, DB db, AB ab, BB bb, DR dr, AR ar,
                                                               BR br, uint8_t mode) {
  vsel(d, a, b, uint8_t(r), uint16_t(db), uint16_t(ab), uint16_t(bb), uint8_t(dr), uint8_t(ar), uint8_t(br), mode);
}
template <typename T, typename R>
__aicore__ __attribute__((always_inline)) inline void va_scale(__ubuf__ T* d, __ubuf__ T* x, T c, R r) {
  T cv = c;
  vmuls(d, x, cv, uint8_t(r), 1, 1, 8, 8);
}

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_ISA1_H_

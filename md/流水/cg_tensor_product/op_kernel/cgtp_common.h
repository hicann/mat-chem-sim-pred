/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_COMMON_H_
#define CGTP_COMMON_H_

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"

using namespace AscendC;

#ifdef __DAV_C220_VEC__
#define V16_ALIGN4K __attribute__((aligned(4096)))
#else
#define V16_ALIGN4K
#endif

namespace cgtp_v4_ns {

struct CubeWsMap {
    static constexpr int32_t  kTileRows        = 256;
    static constexpr uint64_t kStageWBytes     = 65536ULL;
    static constexpr uint64_t kOffMeta         = 0ULL;
    static constexpr uint64_t kOffNorm         = 256ULL;
    static constexpr uint64_t kOffBHi          = 512ULL;
    static constexpr uint64_t kOffBLo          = 8704ULL;
    static constexpr uint64_t kOffB2           = 16896ULL;
    static constexpr uint64_t kOffAHi0         = 25088ULL;
    static constexpr uint64_t kOffALo0         = 57856ULL;
    static constexpr uint64_t kOffAHi1         = 90624ULL;
    static constexpr uint64_t kOffALo1         = 123392ULL;
    static constexpr uint64_t kSlotStride      = 156160ULL;
    static constexpr uint64_t kRescueRowOff    = 16384ULL;
    static constexpr uint64_t kRescueRowsBytes = 262144ULL;
    static constexpr uint64_t kRescueTailBytes = 278528ULL;

    __aicore__ static inline size_t total_bytes(int32_t num_blocks) {
        return static_cast<size_t>(kStageWBytes)
             + static_cast<size_t>(num_blocks) * static_cast<size_t>(kSlotStride)
             + static_cast<size_t>(kRescueTailBytes);
    }
};

struct PackedDims {
    int32_t w1;
    int32_t w2;
    int32_t P;
    int32_t lo;
    int32_t width;
};

struct GemmDesc {
    __gm__ const float*   a;
    __gm__ const float*   b;
    __gm__ const float*   W;
    __gm__ const int32_t* path;
    __gm__ float*         out;
    int64_t BN;
    int32_t w1;
    int32_t w2;
    int32_t K;
    int32_t P;
    int32_t lo;
    int32_t width;
    int32_t w_stride;
};

struct CubeSlotPtrs {
    __gm__ float*   stage_w;
    __gm__ int32_t* meta;
    __gm__ float*   wnorm;
    __gm__ half*    b_hi;
    __gm__ half*    b_lo;
    __gm__ half*    b_2;
    __gm__ half*    a_hi[2];
    __gm__ half*    a_lo[2];
    __gm__ int16_t* rescue_cnt;
    __gm__ int32_t* rescue_rows;

    __aicore__ inline void bind(__gm__ uint8_t* ws, int32_t blk_id, int32_t blk_cnt) {
        stage_w = reinterpret_cast<__gm__ float*>(ws);
        __gm__ uint8_t* slot = ws + CubeWsMap::kStageWBytes + static_cast<uint64_t>(blk_id) * CubeWsMap::kSlotStride;
        meta    = reinterpret_cast<__gm__ int32_t*>(slot + CubeWsMap::kOffMeta);
        wnorm   = reinterpret_cast<__gm__ float*>(slot + CubeWsMap::kOffNorm);
        b_hi    = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffBHi);
        b_lo    = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffBLo);
        b_2     = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffB2);
        a_hi[0] = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffAHi0);
        a_hi[1] = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffAHi1);
        a_lo[0] = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffALo0);
        a_lo[1] = reinterpret_cast<__gm__ half*>(slot + CubeWsMap::kOffALo1);
        __gm__ uint8_t* rbase = ws + CubeWsMap::kStageWBytes + static_cast<uint64_t>(blk_cnt) * CubeWsMap::kSlotStride;
        rescue_cnt  = reinterpret_cast<__gm__ int16_t*>(rbase);
        rescue_rows = reinterpret_cast<__gm__ int32_t*>(rbase + CubeWsMap::kRescueRowOff);
    }
};

__aicore__ static inline uint64_t encode_dims_wide(int32_t w1, int32_t w2, int32_t P, int32_t lo, int32_t width) {
    return (static_cast<uint64_t>(width) & 0xFFFFULL)
         | ((static_cast<uint64_t>(lo) & 0xFFFFULL) << 16)
         | ((static_cast<uint64_t>(P) & 0xFFFFULL) << 32)
         | ((static_cast<uint64_t>(w1) & 0xFFULL) << 48)
         | ((static_cast<uint64_t>(w2) & 0xFFULL) << 56);
}

__aicore__ inline PackedDims decode_dims_wide(uint64_t meta) {
    PackedDims d;
    d.width = static_cast<int32_t>(meta & 0xFFFFULL);
    d.lo    = static_cast<int32_t>((meta >> 16) & 0xFFFFULL);
    d.P     = static_cast<int32_t>((meta >> 32) & 0xFFFFULL);
    d.w1    = static_cast<int32_t>((meta >> 48) & 0xFFULL);
    d.w2    = static_cast<int32_t>((meta >> 56) & 0xFFULL);
    return d;
}

template <typename T>
__aicore__ inline __ubuf__ T* ub_ptr(uint64_t byte_off) {
    return reinterpret_cast<__ubuf__ T*>(byte_off);
}
template <typename T, typename U>
__aicore__ inline __ubuf__ T* ub_ptr(__ubuf__ U* p) {
    return reinterpret_cast<__ubuf__ T*>(p);
}
template <typename T, typename U>
__aicore__ inline const __ubuf__ T* ub_cptr(const __ubuf__ U* p) {
    return reinterpret_cast<const __ubuf__ T*>(p);
}
template <typename T>
__aicore__ inline uint32_t ub_addr(const __ubuf__ T* p) {
    return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
}

__aicore__ inline int32_t ceil8(int32_t n)  { return (n + 7) & ~7; }
__aicore__ inline int32_t ceil16(int32_t n) { return (n + 15) & ~15; }

__aicore__ inline int64_t safe_div_i64(int64_t num, int64_t den) {
    if (den == 0LL || den < 0LL) {
        return 0LL;
    }
    return num / den;
}

__aicore__ inline int32_t safe_div_i32(int32_t num, int32_t den) {
    if (den == 0 || den < 0) {
        return 0;
    }
    return num / den;
}

__aicore__ inline int64_t ceil_div_i64(int64_t num, int64_t den) {
    if (den == 0LL || den < 0LL) {
        return 0LL;
    }
    return (num + den - 1LL) / den;
}

__aicore__ inline uint32_t ceil_div_u32(uint32_t num, uint32_t den) {
    if (den == 0u) {
        return 0u;
    }
    return (num + den - 1u) / den;
}

__aicore__ inline float safe_inv_prod_f32(float a, float b) {
    const float prod = a * b;
    if (prod == 0.0f) {
        return 1.0f;
    }
    return 1.0f / prod;
}

static __aicore__ __attribute__((always_inline)) inline void all_fence() { pipe_barrier(PIPE_ALL); }

template <pipe_t Src, pipe_t Dst, event_t Ev>
static __aicore__ __attribute__((always_inline)) inline void pipe_sync() {
    set_flag(Src, Dst, Ev);
    wait_flag(Src, Dst, Ev);
}

#ifdef __DAV_C220_VEC__

__aicore__ inline void write_out_vec(__gm__ float* dst, __ubuf__ float* src, int32_t count) {
    if ((count & 7) == 0 && (reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(count >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, static_cast<uint32_t>(count * 4), 0, 0, 0u, 0u);
    }
}

__aicore__ inline void init_lane_mask(__ubuf__ uint32_t* u_msk, int32_t width, int32_t slot_w) {
    set_vector_mask(-1ULL, -1ULL);
    const uint32_t m = (1u << width) - 1u;
    if (slot_w == 8) {
        uint32_t m32 = m | (m << 8) | (m << 16) | (m << 24);
        vector_dup(u_msk, m32, 1, 1, 1, 8, 0);
    } else {
        uint32_t m32 = m | (m << 16);
        vector_dup(u_msk, m32, 1, 1, 1, 8, 0);
    }
}

template <bool PadTail, typename T>
__aicore__ inline void dma_load(__ubuf__ T* dst, __gm__ const T* src, int32_t elems) {
    if (elems <= 0) return;
    const bool ptr_al = (reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL;
    const bool len_ok = PadTail || ((elems & 7) == 0);
    if (ptr_al && len_ok) {
        const uint16_t blks = static_cast<uint16_t>(PadTail ? ((elems + 7) >> 3) : (elems >> 3));
        copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, blks, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ T*>(src), 0, 1,
                                  static_cast<uint32_t>(elems) * 4u, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void dma_store(__gm__ T* dst, __ubuf__ T* src, int32_t elems) {
    if (elems <= 0) return;
    const bool aligned = ((elems & 7) == 0) && ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL);
    if (aligned) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, static_cast<uint32_t>(elems) * 4u, 0, 0, 0, 0);
    }
}

__aicore__ inline void clear_ub_f32(__ubuf__ float* dst, int32_t elems) {
    for (int32_t pos = 0; pos < elems; ) {
        const int32_t rem = elems - pos;
        const int32_t chunk = (rem > 16320) ? 16320 : rem;
        const int32_t full = chunk >> 6;
        const int32_t tail = chunk & 63;
        if (full > 0) {
            vector_dup(dst + pos, 0.0f, static_cast<uint8_t>(full), 1, 1, 8, 0);
        }
        if (tail > 0) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(tail));
            vector_dup(dst + pos + (full << 6), 0.0f, 1, 1, 1, 8, 0);
            set_mask_norm();
            set_vector_mask(-1ULL, -1ULL);
        }
        pos += chunk;
    }
}

__aicore__ inline uint32_t f32_bits(float x) {
    union { float f; uint32_t u; } cvt;
    cvt.f = x;
    return cvt.u;
}

__aicore__ inline float bits_to_f32(uint32_t u) {
    union { float f; uint32_t u; } cvt;
    cvt.u = u;
    return cvt.f;
}

__aicore__ inline int32_t f32_exponent(float x) {
    const int32_t biased = static_cast<int32_t>((f32_bits(x) >> 23) & 0xFFu);
    return (biased != 0) ? (biased - 127) : -126;
}

__aicore__ inline float pow2_clamped(int32_t exp_val) {
    int32_t b = exp_val + 127;
    if (b < 1) b = 1;
    if (b > 254) b = 254;
    return bits_to_f32(static_cast<uint32_t>(b) << 23);
}

__aicore__ inline void dekker_split_f32(__ubuf__ float* hi, __ubuf__ float* lo, __ubuf__ float* src, uint8_t rep) {
    float split_scale = static_cast<float>((1u << 12) + 1u);
    vmuls(hi, src, split_scale, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(lo, hi, src, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(hi, hi, lo, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(lo, src, hi, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void dekker_split_trio(
    __ubuf__ float* h0, __ubuf__ float* l0, __ubuf__ float* s0, uint8_t r0,
    __ubuf__ float* h1, __ubuf__ float* l1, __ubuf__ float* s1, uint8_t r1,
    __ubuf__ float* h2, __ubuf__ float* l2, __ubuf__ float* s2, uint8_t r2)
{
    float sc = static_cast<float>((1u << 12) + 1u);
    if (r0) vmuls(h0, s0, sc, r0, 1, 1, 8, 8);
    if (r1) vmuls(h1, s1, sc, r1, 1, 1, 8, 8);
    if (r2) vmuls(h2, s2, sc, r2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (r0) vsub(l0, h0, s0, r0, 1, 1, 1, 8, 8, 8);
    if (r1) vsub(l1, h1, s1, r1, 1, 1, 1, 8, 8, 8);
    if (r2) vsub(l2, h2, s2, r2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (r0) vsub(h0, h0, l0, r0, 1, 1, 1, 8, 8, 8);
    if (r1) vsub(h1, h1, l1, r1, 1, 1, 1, 8, 8, 8);
    if (r2) vsub(h2, h2, l2, r2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (r0) vsub(l0, s0, h0, r0, 1, 1, 1, 8, 8, 8);
    if (r1) vsub(l1, s1, h1, r1, 1, 1, 1, 8, 8, 8);
    if (r2) vsub(l2, s2, h2, r2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void vec_fence() { pipe_barrier(PIPE_V); }

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_add(
    __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, uint8_t rep)
{
    vadd(d, a, b, rep, 1, 1, 1, 8, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_sub(
    __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, uint8_t rep)
{
    vsub(d, a, b, rep, 1, 1, 1, 8, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_mul(
    __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, uint8_t rep)
{
    vmul(d, a, b, rep, 1, 1, 1, 8, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_max(
    __ubuf__ T* d, __ubuf__ T* a, __ubuf__ T* b, uint8_t rep)
{
    vmax(d, a, b, rep, 1, 1, 1, 8, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void vec_or16(
    __ubuf__ uint16_t* d, __ubuf__ uint16_t* a, __ubuf__ uint16_t* b, uint8_t rep)
{
    vor(d, a, b, rep, 1, 1, 1, 8, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void vec_and16(
    __ubuf__ uint16_t* d, __ubuf__ uint16_t* a, __ubuf__ uint16_t* b, uint8_t rep)
{
    vand(d, a, b, rep, 1, 1, 1, 8, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_muls(
    __ubuf__ T* d, __ubuf__ T* a, T s, uint8_t rep)
{
    vmuls(d, a, s, rep, 1, 1, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_adds(
    __ubuf__ T* d, __ubuf__ T* a, T s, uint8_t rep)
{
    vadds(d, a, s, rep, 1, 1, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_abs(__ubuf__ T* d, __ubuf__ T* a, uint8_t rep) {
    vabs(d, a, rep, 1, 1, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_sqrt(__ubuf__ T* d, __ubuf__ T* a, uint8_t rep) {
    vsqrt(d, a, rep, 1, 1, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_fill(__ubuf__ T* d, T val, uint8_t rep) {
    vector_dup(d, val, rep, 1, 1, 8, 0);
}

static __aicore__ __attribute__((always_inline)) inline void vec_i2f(
    __ubuf__ float* d, __ubuf__ int32_t* a, uint8_t rep)
{
    vconv_s322f32(d, a, rep, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void vec_f32_to_f16(
    __ubuf__ half* d, __ubuf__ float* a, uint8_t rep)
{
    vconv_f322f16(d, a, rep, 1, 1, 4, 8);
}

static __aicore__ __attribute__((always_inline)) inline void vec_f16_to_f32(
    __ubuf__ float* d, __ubuf__ half* a, uint8_t rep)
{
    vconv_f162f32(d, a, rep, 1, 1, 8, 4);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_cmp_lt(
    __ubuf__ uint8_t* m, __ubuf__ T* a, T s, uint8_t rep)
{
    vcmpvs_lt(m, a, s, rep, 1, 1, 8, 8);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void vec_cmp_gt(
    __ubuf__ uint8_t* m, __ubuf__ T* a, T s, uint8_t rep)
{
    vcmpvs_gt(m, a, s, rep, 1, 1, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void vec_gather8(
    __ubuf__ uint32_t* d, __ubuf__ uint32_t* off, uint32_t base, uint8_t rep)
{
    vgather(d, off, base, 8, rep);
}

static __aicore__ __attribute__((always_inline)) inline void vec_max_val(__ubuf__ float* d, __ubuf__ float* a) {
    vcmax(d, a, 1, 1, 1, 8, ONLY_VALUE);
}

static __aicore__ __attribute__((always_inline)) inline void two_sum_vec(
    __ubuf__ float* sum_out, __ubuf__ float* comp_io,
    __ubuf__ float* a_in, __ubuf__ float* b_in,
    __ubuf__ float* c_in,
    __ubuf__ float* tmp_s, __ubuf__ float* tmp_v, __ubuf__ float* tmp_a, __ubuf__ float* tmp_b,
    uint8_t rep, bool has_c_in)
{
    vec_add(tmp_s, a_in, b_in, rep);
    vec_fence();
    vec_sub(tmp_v, tmp_s, a_in, rep);
    vec_fence();
    vec_sub(tmp_a, tmp_s, tmp_v, rep);
    vec_sub(tmp_b, b_in, tmp_v, rep);
    vec_fence();
    vec_sub(tmp_a, a_in, tmp_a, rep);
    vec_fence();
    vec_add(tmp_a, tmp_a, tmp_b, rep);
    if (has_c_in) {
        vec_add(comp_io, comp_io, c_in, rep);
    }
    vec_fence();
    vec_add(comp_io, comp_io, tmp_a, rep);
    vec_adds(sum_out, tmp_s, 0.0f, rep);
    vec_fence();
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_COMMON_H_

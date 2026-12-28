/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_VU_BASE_H
#define MESH_MP_VU_BASE_H

#include <cstdint>
#include "kernel_operator.h"

namespace m82_vu {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
template <pipe_t P>
static __aicore__ __attribute__((always_inline)) inline void pb() {
    pipe_barrier(P);
}
template <pipe_t A, pipe_t B>
static __aicore__ __attribute__((always_inline)) inline void sf(event_t e) {
    set_flag(A, B, e);
}
template <pipe_t A, pipe_t B>
static __aicore__ __attribute__((always_inline)) inline void wf(event_t e) {
    wait_flag(A, B, e);
}
template <pipe_t A, pipe_t B>
static __aicore__ __attribute__((always_inline)) inline void sy(event_t e) {
    set_flag(A, B, e);
    wait_flag(A, B, e);
}
template <uint8_t M, pipe_t P>
static __aicore__ __attribute__((always_inline)) inline void xs(uint16_t id) {
    AscendC::CrossCoreSetFlag<M, P>(id);
}
static __aicore__ __attribute__((always_inline)) inline void xw(uint16_t id) {
    AscendC::CrossCoreWaitFlag(id);
}
template <pipe_t P>
static __aicore__ __attribute__((always_inline)) inline void apb() {
    AscendC::PipeBarrier<P>();
}
#endif

#ifdef __DAV_C220_VEC__
static __aicore__ __attribute__((always_inline)) inline void bv() {
    pipe_barrier(PIPE_V);
}
static __aicore__ __attribute__((always_inline)) inline void vmk(uint64_t lo, uint64_t hi) {
    set_vector_mask(hi, lo);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void a3(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vadd(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void a3b(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vadd(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
    pipe_barrier(PIPE_V);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void s3(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vsub(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void s3b(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vsub(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
    pipe_barrier(PIPE_V);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void m3(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vmul(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void m3b(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vmul(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
    pipe_barrier(PIPE_V);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void f3(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vmla(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void f3b(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vmla(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
    pipe_barrier(PIPE_V);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void mx(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vmax(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void mn(
    uint8_t rep, uint16_t bd, uint16_t ba, uint16_t bb, uint8_t rd, uint8_t ra, uint8_t rb,
    const __ubuf__ T* a, const __ubuf__ T* b, __ubuf__ T* d) {
    vmin(d, const_cast<__ubuf__ T*>(a), const_cast<__ubuf__ T*>(b), rep, bd, ba, bb, rd, ra, rb);
}
template <typename T, typename S>
static __aicore__ __attribute__((always_inline)) inline void as(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra, S sc,
    const __ubuf__ T* a, __ubuf__ T* d) {
    T val = static_cast<T>(sc);
    vadds(d, const_cast<__ubuf__ T*>(a), val, rep, bd, ba, rd, ra);
}
template <typename T, typename S>
static __aicore__ __attribute__((always_inline)) inline void asb(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra, S sc,
    const __ubuf__ T* a, __ubuf__ T* d) {
    T val = static_cast<T>(sc);
    vadds(d, const_cast<__ubuf__ T*>(a), val, rep, bd, ba, rd, ra);
    pipe_barrier(PIPE_V);
}
template <typename T, typename S>
static __aicore__ __attribute__((always_inline)) inline void ms(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra, S sc,
    const __ubuf__ T* a, __ubuf__ T* d) {
    T val = static_cast<T>(sc);
    vmuls(d, const_cast<__ubuf__ T*>(a), val, rep, bd, ba, rd, ra);
}
template <typename T, typename S>
static __aicore__ __attribute__((always_inline)) inline void msb(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra, S sc,
    const __ubuf__ T* a, __ubuf__ T* d) {
    T val = static_cast<T>(sc);
    vmuls(d, const_cast<__ubuf__ T*>(a), val, rep, bd, ba, rd, ra);
    pipe_barrier(PIPE_V);
}
template <typename T, typename S>
static __aicore__ __attribute__((always_inline)) inline void ax(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra, S sc,
    const __ubuf__ T* a, __ubuf__ T* d) {
    T val = static_cast<T>(sc);
    vaxpy(d, const_cast<__ubuf__ T*>(a), val, rep, bd, ba, rd, ra);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void rl(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra,
    const __ubuf__ T* a, __ubuf__ T* d) {
    vrelu(d, const_cast<__ubuf__ T*>(a), rep, bd, ba, rd, ra);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void rlb(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra,
    const __ubuf__ T* a, __ubuf__ T* d) {
    vrelu(d, const_cast<__ubuf__ T*>(a), rep, bd, ba, rd, ra);
    pipe_barrier(PIPE_V);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void ab(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra,
    const __ubuf__ T* a, __ubuf__ T* d) {
    vabs(d, const_cast<__ubuf__ T*>(a), rep, bd, ba, rd, ra);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void abb(
    uint8_t rep, uint16_t bd, uint16_t ba, uint8_t rd, uint8_t ra,
    const __ubuf__ T* a, __ubuf__ T* d) {
    vabs(d, const_cast<__ubuf__ T*>(a), rep, bd, ba, rd, ra);
    pipe_barrier(PIPE_V);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void ld(
    uint16_t nb, uint16_t bl, uint16_t sg, uint16_t dg, uint8_t sid,
    const __gm__ T* s, __ubuf__ T* d) {
    copy_gm_to_ubuf(d, const_cast<__gm__ T*>(s), sid, nb, bl, sg, dg);
}
template <typename T>
static __aicore__ __attribute__((always_inline)) inline void st(
    uint16_t nb, uint16_t bl, uint16_t sg, uint16_t dg, uint8_t sid,
    const __ubuf__ T* s, __gm__ T* d) {
    copy_ubuf_to_gm(d, const_cast<__ubuf__ T*>(s), sid, nb, bl, sg, dg);
}
#endif

#ifdef __DAV_C220_CUBE__
template <pad_t PM, typename T>
static __aicore__ __attribute__((always_inline)) inline void ldc(
    uint16_t nb, uint16_t bl, uint16_t sg, uint16_t dg, uint8_t sid,
    const __gm__ T* s, __cbuf__ T* d) {
    copy_gm_to_cbuf(d, const_cast<__gm__ T*>(s), sid, nb, bl, sg, dg, PM);
}
template <bool TR, __cce_scalar::addr_cal_mode_t AM>
static __aicore__ __attribute__((always_inline)) inline void lca(
    uint8_t r, uint16_t ss, uint16_t ds, uint8_t sm, uint16_t b,
    __cbuf__ float* s, __ca__ float* d) {
    load_cbuf_to_ca(d, s, b, r, ss, ds, sm, TR, AM);
}
template <bool C0, bool BM, bool CM>
static __aicore__ __attribute__((always_inline)) inline void mm(
    uint16_t m, uint16_t k, uint16_t n, uint8_t uf,
    __ca__ float* a, __cb__ float* b, __cc__ float* c) {
    mad(c, a, b, m, k, n, uf, C0, BM, CM);
}
template <bool C0, bool BM>
static __aicore__ __attribute__((always_inline)) inline void mm_rt(
    uint16_t m, uint16_t k, uint16_t n, uint8_t uf, bool cm,
    __ca__ float* a, __cb__ float* b, __cc__ float* c) {
    mad(c, a, b, m, k, n, uf, C0, BM, cm);
}
#endif
}  // namespace m82_vu

namespace ls82_core {

static constexpr float kLs82FixThresh = 8.0f;

struct Ls82PlanStream {
    int64_t oSum;
    int64_t oPsum;
    int64_t oPsrc;
    int64_t oPdst;
    int64_t allBytes;
};

struct Ls82PlanLocal {
    int64_t offLoc;
    int64_t offEoEx;
    int64_t offAnz;
    int64_t oSum;
    int64_t oPsum;
    int64_t oPsrc;
    int64_t oPdst;
    int64_t allBytes;
};

static __aicore__ inline int64_t ls82_up64_d(int64_t x) {
    return (x + 63LL) & ~63LL;
}

static inline int64_t ls82_up64_h(int64_t x) {
    return (x + 63LL) & ~63LL;
}

static __aicore__ inline int32_t ls82_up8_d(int32_t x) {
    return (x + 7) & ~7;
}

static __aicore__ inline int32_t ls82_safe_div_i32(int32_t a, int32_t b) {
    if (b == 0) {
        return 0;
    }
    return a / b;
}

static __aicore__ inline int32_t ls82_safe_mod_i32(int32_t a, int32_t b) {
    if (b == 0) {
        return 0;
    }
    return a % b;
}

static __aicore__ inline Ls82PlanStream ls82_plan_stream_d(int64_t n) {
    Ls82PlanStream s{};
    int64_t pos = 0;
    s.oSum = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    s.oPsum = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    s.oPsrc = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    s.oPdst = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    s.allBytes = pos * static_cast<int64_t>(sizeof(float)) + 256LL;
    return s;
}

static inline Ls82PlanStream ls82_plan_stream_h(int64_t n) {
    Ls82PlanStream s{};
    int64_t pos = 0;
    s.oSum = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    s.oPsum = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    s.oPsrc = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    s.oPdst = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    s.allBytes = pos * static_cast<int64_t>(sizeof(float)) + 256LL;
    return s;
}

static __aicore__ inline Ls82PlanLocal ls82_plan_local_d(int64_t n, int32_t nCube) {
    Ls82PlanLocal d{};
    int64_t pos = 0;
    d.offLoc = pos;
    pos = ls82_up64_d(pos + static_cast<int64_t>(nCube) * 12800LL) + 256LL;
    d.offEoEx = pos;
    pos = ls82_up64_d(pos + static_cast<int64_t>(nCube) * 1024LL) + 256LL;
    d.offAnz = pos;
    pos = ls82_up64_d(pos + static_cast<int64_t>(nCube) * 24576LL) + 4096LL;
    d.oSum = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    d.oPsum = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    d.oPsrc = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    d.oPdst = pos;
    pos = ls82_up64_d(pos + n * 64LL) + 4096LL;
    d.allBytes = pos * static_cast<int64_t>(sizeof(float)) + 512LL;
    return d;
}

static inline Ls82PlanLocal ls82_plan_local_h(int64_t n, int32_t nCube) {
    Ls82PlanLocal d{};
    int64_t pos = 0;
    d.offLoc = pos;
    pos = ls82_up64_h(pos + static_cast<int64_t>(nCube) * 12800LL) + 256LL;
    d.offEoEx = pos;
    pos = ls82_up64_h(pos + static_cast<int64_t>(nCube) * 1024LL) + 256LL;
    d.offAnz = pos;
    pos = ls82_up64_h(pos + static_cast<int64_t>(nCube) * 24576LL) + 4096LL;
    d.oSum = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    d.oPsum = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    d.oPsrc = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    d.oPdst = pos;
    pos = ls82_up64_h(pos + n * 64LL) + 4096LL;
    d.allBytes = pos * static_cast<int64_t>(sizeof(float)) + 512LL;
    return d;
}

#ifdef __DAV_C220_VEC__

template <typename T>
static __aicore__ inline __ubuf__ T* ls82_ubp(int32_t wordOffset) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(wordOffset) << 2);
}

static __aicore__ inline int32_t ls82_tz64(uint64_t bits) {
    return static_cast<int32_t>(bcnt1((bits & (0ULL - bits)) - 1ULL));
}

static __aicore__ inline void ls82_lmask(int32_t lanes) {
    if (lanes >= 64) {
        m82_vu::vmk(~0ULL, ~0ULL);
    } else {
        m82_vu::vmk((1ULL << lanes) - 1ULL, 0ULL);
    }
}

template <typename T>
static __aicore__ inline void ls82_gm2ub_lin(__ubuf__ T* dst, __gm__ const T* src, int32_t n) {
    if (n <= 0) {
        return;
    }
    const bool misaligned = ((reinterpret_cast<uintptr_t>(src) & 31ULL) != 0ULL) || ((n & 7) != 0);
    if (misaligned) {
        copy_gm_to_ubuf_align_b32(
            dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint32_t>(n << 2), 0, 0, 0, 0);
        return;
    }
    m82_vu::ld(1, static_cast<uint16_t>(n >> 3), 0, 0, 0, const_cast<__gm__ T*>(src), dst);
}

static __aicore__ inline void ls82_zfill(__ubuf__ float* dst, int32_t n) {
    int32_t p = 0;
    for (; p + 64 <= n; ) {
        int32_t rep = (n - p) >> 6;
        if (rep > 255) {
            rep = 255;
        }
        vector_dup(dst + p, 0.0f, static_cast<uint8_t>(rep), 1, 1, 8, 0);
        p += rep * 64;
    }
    const int32_t tail = n - p;
    if (tail > 0) {
        ls82_lmask(tail);
        vector_dup(dst + p, 0.0f, 1, 1, 1, 8, 0);
        m82_vu::vmk(~0ULL, ~0ULL);
    }
}

static __aicore__ inline void ls82_vadd_lin(
    __ubuf__ float* dst, __ubuf__ const float* lhs, __ubuf__ const float* rhs, int32_t n) {
    int32_t p = 0;
    for (; p + 64 <= n; ) {
        int32_t rep = (n - p) >> 6;
        if (rep > 255) {
            rep = 255;
        }
        m82_vu::a3(static_cast<uint8_t>(rep), 1, 1, 1, 8, 8, 8,
                   const_cast<__ubuf__ float*>(lhs + p), const_cast<__ubuf__ float*>(rhs + p), dst + p);
        p += rep * 64;
    }
    const int32_t tail = n - p;
    if (tail > 0) {
        ls82_lmask(tail);
        m82_vu::a3(1, 1, 1, 1, 8, 8, 8,
                   const_cast<__ubuf__ float*>(lhs + p), const_cast<__ubuf__ float*>(rhs + p), dst + p);
        m82_vu::vmk(~0ULL, ~0ULL);
    }
}

#endif

}  // namespace ls82_core

using ls82_core::ls82_safe_div_i32;
using ls82_core::ls82_safe_mod_i32;

#endif  // MESH_MP_VU_BASE_H

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_S48_B_H
#define FFT3D_S48_B_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace Slab48Unit {
#ifdef __DAV_C220_VEC__


template <bool IsMla>
static __aicore__ __attribute__((always_inline)) inline void s48_p2_r8_tw_pass(
    __ubuf__ float* pr, __ubuf__ float* pi, __ubuf__ float* qr, __ubuf__ float* qi,
    __ubuf__ float* twc, __ubuf__ float* tws, __ubuf__ float* twns)
{
    constexpr int32_t span = 768;
    constexpr int32_t span_o = 896;
    constexpr uint8_t in_sp = 96;
    constexpr uint8_t out_sp = 112;
    #pragma nounroll
    for (int32_t j = 1; j < 6; ++j) {
        const bool hi = (j >= 3);
        const bool swap = IsMla ? !hi : hi;
        const int32_t io = span + j * 128;
        const int32_t oo = span_o + j * 128 + (hi ? 64 : 0);
        const int32_t b0 = ((io & 64) == 0) ? 64 : 0;
        const int32_t br = swap ? (b0 ^ 64) : b0;
        const int32_t bi = swap ? b0 : (b0 ^ 64);
        __ubuf__ float* sr = swap ? pi : pr;
        __ubuf__ float* si = swap ? pr : pi;
        __ubuf__ float* tr = swap ? twns : twc;
        __ubuf__ float* ti = swap ? tws : twc;
        if constexpr (IsMla) {
            vmla(qr + oo, sr + io, tr + br + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
            vmla(qr + oo + 64, sr + io + 64, tr + (br ^ 64) + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
            vmla(qi + oo, si + io, ti + bi + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
            vmla(qi + oo + 64, si + io + 64, ti + (bi ^ 64) + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
        } else {
            vmul(qr + oo, sr + io, tr + br + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
            vmul(qr + oo + 64, sr + io + 64, tr + (br ^ 64) + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
            vmul(qi + oo, si + io, ti + bi + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
            vmul(qi + oo + 64, si + io + 64, ti + (bi ^ 64) + j * 8, 7, 1, 1, 0, out_sp, in_sp, 16);
        }
    }
    vu::bv();
}

static __aicore__ __attribute__((always_inline)) inline void s48_p2_r8_tw(
    __ubuf__ float* pr, __ubuf__ float* pi, __ubuf__ float* qr, __ubuf__ float* qi,
    __ubuf__ float* twc, __ubuf__ float* tws, __ubuf__ float* twns)
{
    constexpr int32_t span = 768;
    constexpr int32_t span_o = 896;
    constexpr uint8_t in_sp = 96;
    constexpr uint8_t out_sp = 112;
    vu::ms(6, 8, 8, 1.0f, pr, qr);
    vu::ms(6, 8, 8, 1.0f, pr + 384, qr + 384 + 64);
    vu::ms(6, 8, 8, 1.0f, pi, qi);
    vu::ms(6, 8, 8, 1.0f, pi + 384, qi + 384 + 64);
    vu::ms(7, out_sp, in_sp, 1.0f, pr + span, qr + span_o);
    vu::ms(7, out_sp, in_sp, 1.0f, pr + span + 64, qr + span_o + 64);
    vu::ms(7, out_sp, in_sp, 1.0f, pi + span, qi + span_o);
    vu::ms(7, out_sp, in_sp, 1.0f, pi + span + 64, qi + span_o + 64);
    s48_p2_r8_tw_pass<false>(pr, pi, qr, qi, twc, tws, twns);
    s48_p2_r8_tw_pass<true>(pr, pi, qr, qi, twc, tws, twns);
}

static F156_SEC(".text.03_a159") F156_NOINL __aicore__ void s48_p2_r8(bool wait_mte3) {
    s48_p2_r8_s1(ub_f32(121344), ub_f32(146688), ub_f32(63488), ub_f32(92416), ub_f32(13824), wait_mte3);
    s48_p2_r8_s2(ub_f32(121344), ub_f32(146688), ub_f32(63488), ub_f32(92416), ub_f32(13824));
    s48_p2_r8_tw(ub_f32(121344), ub_f32(146688), ub_f32(63488), ub_f32(92416),
                 ub_f32(3072), ub_f32(6656), ub_f32(10240));
}

static __aicore__ __attribute__((always_inline)) inline void s48_p2_r6_s2(
    __ubuf__ float* pr, __ubuf__ float* pi, __ubuf__ float* qr, __ubuf__ float* qi, __ubuf__ float* ws)
{
    constexpr int32_t st = 1024;
    constexpr uint8_t reps = 16;
    __ubuf__ float* e0r = ws + 0 * st;       __ubuf__ float* e0i = ws + 1 * st;
    __ubuf__ float* e1r = ws + 2 * st;       __ubuf__ float* e1i = ws + 3 * st;
    __ubuf__ float* d0r = ws + 4 * st;       __ubuf__ float* d0i = ws + 5 * st;
    __ubuf__ float* d1r = ws + 6 * st;       __ubuf__ float* d1i = ws + 7 * st;
    __ubuf__ float* e2r = ws + 8 * st + 64;  __ubuf__ float* e2i = ws + 9 * st + 64;
    __ubuf__ float* d2r = ws + 10 * st + 64; __ubuf__ float* d2i = ws + 11 * st + 64;
    vu::a3(reps, 8, 8, 8, e1r, e2r, qi + 0 * st);
    vu::s3(reps, 8, 8, 8, e1r, e2r, qr + 0 * st);
    vu::s3(reps, 8, 8, 8, d1r, d2r, qi + 2 * st);
    vu::a3(reps, 8, 8, 8, d1r, d2r, qr + 2 * st);
    vu::a3(reps, 8, 8, 8, e1i, e2i, qi + 1 * st);
    vu::s3(reps, 8, 8, 8, e1i, e2i, qr + 1 * st);
    vu::s3(reps, 8, 8, 8, d1i, d2i, qi + 3 * st);
    vu::a3b(reps, 8, 8, 8, d1i, d2i, qr + 3 * st);
    float s60 = -K_S60_156;
    vu::a3(reps, 8, 8, 8, e0r, qi + 0 * st, pr + 0 * st);
    vu::s3(reps, 8, 8, 8, d0r, qi + 2 * st, pr + 3 * st);
    vu::a3(reps, 8, 8, 8, e0i, qi + 1 * st, pi + 0 * st);
    vu::s3(reps, 8, 8, 8, d0i, qi + 3 * st, pi + 3 * st);
    vu::ms(reps, 8, 8, s60, qr + 0 * st, e2r);
    vu::ms(reps, 8, 8, s60, qr + 2 * st, d2r);
    vu::ms(reps, 8, 8, s60, qr + 1 * st, e2i);
    vu::ms(reps, 8, 8, s60, qr + 3 * st, d2i);
    vu::ax(reps, 8, 8, -0.5f, qi + 0 * st, e0r);
    vu::ax(reps, 8, 8, 0.5f, qi + 2 * st, d0r);
    vu::ax(reps, 8, 8, -0.5f, qi + 1 * st, e0i);
    vu::ax(reps, 8, 8, 0.5f, qi + 3 * st, d0i);
    vu::bv();
    vu::s3(reps, 8, 8, 8, e0r, e2i, pr + 2 * st);
    vu::a3(reps, 8, 8, 8, e0r, e2i, pr + 4 * st);
    vu::s3(reps, 8, 8, 8, d0r, d2i, pr + 1 * st);
    vu::a3(reps, 8, 8, 8, d0r, d2i, pr + 5 * st);
    vu::a3(reps, 8, 8, 8, e0i, e2r, pi + 2 * st);
    vu::s3(reps, 8, 8, 8, e0i, e2r, pi + 4 * st);
    vu::a3(reps, 8, 8, 8, d0i, d2r, pi + 1 * st);
    vu::s3b(reps, 8, 8, 8, d0i, d2r, pi + 5 * st);
}

static F156_SEC(".text.03_a159") F156_NOINL __aicore__ void s48_p2_r6(
    __ubuf__ float* pr, __ubuf__ float* pi, __ubuf__ float* qr, __ubuf__ float* qi, __ubuf__ float* ws)
{
    constexpr uint8_t rb = 16;
    constexpr uint8_t rb6 = 112;
    constexpr int32_t st = 1024;
    vu::vmk(~0ULL, 0);
    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t sh = p * 64;
        vu::a3(8, rb, rb6, rb6, qr + 0 + sh, qr + 448 + sh, ws + 0 * st + sh);
        vu::s3(8, rb, rb6, rb6, qr + 0 + sh, qr + 448 + sh, ws + 4 * st + sh);
        vu::a3(8, rb, rb6, rb6, qr + 128 + sh, qr + 576 + sh, ws + 2 * st + sh);
        vu::s3(8, rb, rb6, rb6, qr + 128 + sh, qr + 576 + sh, ws + 6 * st + sh);
        vu::a3(8, rb, rb6, rb6, qr + 256 + sh, qr + 704 + sh, ws + 8 * st + 64 + sh);
        vu::s3(8, rb, rb6, rb6, qr + 256 + sh, qr + 704 + sh, ws + 10 * st + 64 + sh);
        vu::a3(8, rb, rb6, rb6, qi + 0 + sh, qi + 448 + sh, ws + 1 * st + sh);
        vu::s3(8, rb, rb6, rb6, qi + 0 + sh, qi + 448 + sh, ws + 5 * st + sh);
        vu::a3(8, rb, rb6, rb6, qi + 128 + sh, qi + 576 + sh, ws + 3 * st + sh);
        vu::s3(8, rb, rb6, rb6, qi + 128 + sh, qi + 576 + sh, ws + 7 * st + sh);
        vu::a3(8, rb, rb6, rb6, qi + 256 + sh, qi + 704 + sh, ws + 9 * st + 64 + sh);
        vu::s3(8, rb, rb6, rb6, qi + 256 + sh, qi + 704 + sh, ws + 11 * st + 64 + sh);
    }
    vu::bv();
    s48_p2_r6_s2(pr, pi, qr, qi, ws);
}

static __aicore__ inline void s48_unmix(
    __ubuf__ float* dr, __ubuf__ float* di, __ubuf__ float* src, __ubuf__ float* tmp)
{
    uint64_t s1[16];
    uint64_t d1[16];
    uint64_t s2[16];
    uint64_t d2[16];
    #pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        s1[k] = reinterpret_cast<uint64_t>(src + k * 16);
        s1[8 + k] = reinterpret_cast<uint64_t>(src + k * 16 + 8);
        d1[2 * k] = reinterpret_cast<uint64_t>(tmp + k * 16);
        d1[2 * k + 1] = reinterpret_cast<uint64_t>(tmp + k * 16 + 8);
    }
    #pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        s2[u] = reinterpret_cast<uint64_t>(tmp + (2 * u) * 16);
        s2[4 + u] = reinterpret_cast<uint64_t>(tmp + (2 * u) * 16 + 8);
        s2[8 + u] = reinterpret_cast<uint64_t>(tmp + (2 * u + 1) * 16);
        s2[12 + u] = reinterpret_cast<uint64_t>(tmp + (2 * u + 1) * 16 + 8);
    }
    #pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        d2[2 * k] = reinterpret_cast<uint64_t>(dr + k * 8);
        d2[2 * k + 1] = reinterpret_cast<uint64_t>(di + k * 8);
    }
    vu::sy<PIPE_V, PIPE_S>(EVENT_ID0);
    load_va_regs(d1, s1, true);
    scatter_vnchwconv_b32(VA4, VA6, 80, 16, 16);
    vu::sy<PIPE_V, PIPE_S>(EVENT_ID0);
    load_va_regs(d2, s2, true);
    scatter_vnchwconv_b32(VA4, VA6, 80, 8, 16);
}

static __aicore__ inline void s48_r8_stag(__ubuf__ float* rb, __ubuf__ float* ib, __ubuf__ float* ws) {
    constexpr int32_t stag = 648;
    constexpr uint8_t reps = 10;
    __ubuf__ float* ew = ws;
    __ubuf__ float* ow = ws + 5248;
    vu::a3(reps, 8, 8, 8, rb + 0 * stag, rb + 4 * stag + 32, ew + 0 * 640);
    vu::s3(reps, 8, 8, 8, rb + 0 * stag, rb + 4 * stag + 32, ew + 2 * 640);
    vu::a3(reps, 8, 8, 8, rb + 2 * stag, rb + 6 * stag + 32, ew + 4 * 640 + 64);
    vu::s3(reps, 8, 8, 8, rb + 2 * stag, rb + 6 * stag + 32, ew + 6 * 640 + 64);
    vu::a3(reps, 8, 8, 8, rb + 1 * stag, rb + 5 * stag + 32, ow + 0 * 640);
    vu::s3(reps, 8, 8, 8, rb + 1 * stag, rb + 5 * stag + 32, ow + 2 * 640);
    vu::a3(reps, 8, 8, 8, rb + 3 * stag, rb + 7 * stag + 32, ow + 4 * 640 + 64);
    vu::s3(reps, 8, 8, 8, rb + 3 * stag, rb + 7 * stag + 32, ow + 6 * 640 + 64);
    vu::a3(reps, 8, 8, 8, ib + 0 * stag + 32, ib + 4 * stag + 64, ew + 1 * 640);
    vu::s3(reps, 8, 8, 8, ib + 0 * stag + 32, ib + 4 * stag + 64, ew + 3 * 640);
    vu::a3(reps, 8, 8, 8, ib + 2 * stag + 32, ib + 6 * stag + 64, ew + 5 * 640 + 64);
    vu::s3(reps, 8, 8, 8, ib + 2 * stag + 32, ib + 6 * stag + 64, ew + 7 * 640 + 64);
    vu::a3(reps, 8, 8, 8, ib + 1 * stag + 32, ib + 5 * stag + 64, ow + 1 * 640);
    vu::s3(reps, 8, 8, 8, ib + 1 * stag + 32, ib + 5 * stag + 64, ow + 3 * 640);
    vu::a3(reps, 8, 8, 8, ib + 3 * stag + 32, ib + 7 * stag + 64, ow + 5 * 640 + 64);
    vu::s3b(reps, 8, 8, 8, ib + 3 * stag + 32, ib + 7 * stag + 64, ow + 7 * 640 + 64);
}

static __aicore__ __attribute__((always_inline)) inline void s48_p1_r10_s2(
    __ubuf__ float* re_a, __ubuf__ float* im_a,
    __ubuf__ float* re_b, __ubuf__ float* im_b, __ubuf__ float* ws)
{
    constexpr uint8_t rk = 8;
    constexpr int32_t ny8 = 512;
    __ubuf__ float* e0r = ws + 0 * 512;  __ubuf__ float* e0i = ws + 10 * 512 + 64;
    __ubuf__ float* e1r = ws + 1 * 512;  __ubuf__ float* e1i = ws + 11 * 512 + 64;
    __ubuf__ float* e2r = ws + 2 * 512;  __ubuf__ float* e2i = ws + 12 * 512 + 64;
    __ubuf__ float* od0r = ws + 3 * 512; __ubuf__ float* od0i = ws + 13 * 512 + 64;
    __ubuf__ float* od1r = ws + 4 * 512; __ubuf__ float* od1i = ws + 14 * 512 + 64;
    __ubuf__ float* od2r = ws + 5 * 512; __ubuf__ float* od2i = ws + 15 * 512 + 64;
    vu::a3(rk, 8, 8, 8, re_b + 0 * ny8, re_a + 5 * 512 + 64, re_b + 0 * ny8);
    vu::s3(rk, 8, 8, 8, re_b + 5 * ny8, re_a + 6 * 512 + 64, re_b + 5 * ny8);
    vu::a3(rk, 8, 8, 8, im_b + 0 * ny8, im_a + 5 * 512 + 64, im_b + 0 * ny8);
    vu::s3(rk, 8, 8, 8, im_b + 5 * ny8, im_a + 6 * 512 + 64, im_b + 5 * ny8);
    vu::ms(rk, 8, 8, -K_S72_156, re_a + 4 * 512 + 64, e1r);
    vu::ms(rk, 8, 8, -K_S144_156, re_a + 4 * 512 + 64, e2r);
    vu::ms(rk, 8, 8, -K_S144_156, re_a + 7 * 512 + 64, od1r);
    vu::ms(rk, 8, 8, -K_S72_156, re_a + 7 * 512 + 64, od2r);
    vu::ms(rk, 8, 8, -K_S72_156, im_a + 4 * 512 + 64, e1i);
    vu::ms(rk, 8, 8, -K_S144_156, im_a + 4 * 512 + 64, e2i);
    vu::ms(rk, 8, 8, -K_S144_156, im_a + 7 * 512 + 64, od1i);
    vu::ms(rk, 8, 8, -K_S72_156, im_a + 7 * 512 + 64, od2i);
    vu::ax(rk, 8, 8, K_C72_156, re_a + 5 * 512 + 64, e0r);
    vu::ax(rk, 8, 8, K_C144_156, re_a + 5 * 512 + 64, re_a + 0 * 512);
    vu::ax(rk, 8, 8, -K_C144_156, re_a + 6 * 512 + 64, od0r);
    vu::ax(rk, 8, 8, -K_C72_156, re_a + 6 * 512 + 64, re_a + 1 * 512);
    vu::ax(rk, 8, 8, K_C72_156, im_a + 5 * 512 + 64, e0i);
    vu::ax(rk, 8, 8, K_C144_156, im_a + 5 * 512 + 64, im_a + 0 * 512);
    vu::ax(rk, 8, 8, -K_C144_156, im_a + 6 * 512 + 64, od0i);
    vu::ax(rk, 8, 8, -K_C72_156, im_a + 6 * 512 + 64, im_a + 1 * 512);
    vu::bv();
}

static __aicore__ __attribute__((always_inline)) inline void s48_p1_r10_s3(
    __ubuf__ float* re_a, __ubuf__ float* im_a,
    __ubuf__ float* re_b, __ubuf__ float* im_b, __ubuf__ float* ws)
{
    constexpr uint8_t rk = 8;
    constexpr int32_t ny8 = 512;
    __ubuf__ float* m1r = ws + 0 * 512;  __ubuf__ float* m1i = ws + 10 * 512 + 64;
    __ubuf__ float* n1r = ws + 1 * 512;  __ubuf__ float* n1i = ws + 11 * 512 + 64;
    __ubuf__ float* n2r = ws + 2 * 512;  __ubuf__ float* n2i = ws + 12 * 512 + 64;
    __ubuf__ float* om1r = ws + 3 * 512; __ubuf__ float* om1i = ws + 13 * 512 + 64;
    __ubuf__ float* on1r = ws + 4 * 512; __ubuf__ float* on1i = ws + 14 * 512 + 64;
    __ubuf__ float* on2r = ws + 5 * 512; __ubuf__ float* on2i = ws + 15 * 512 + 64;
    vu::a3(rk, 8, 8, 8, re_b + 0 * ny8, re_a + 3 * 512 + 64, re_b + 0 * ny8);
    vu::a3(rk, 8, 8, 8, re_b + 5 * ny8, re_a + 8 * 512 + 64, re_b + 5 * ny8);
    vu::a3(rk, 8, 8, 8, im_b + 0 * ny8, im_a + 3 * 512 + 64, im_b + 0 * ny8);
    vu::a3(rk, 8, 8, 8, im_b + 5 * ny8, im_a + 8 * 512 + 64, im_b + 5 * ny8);
    vu::ax(rk, 8, 8, K_C144_156, re_a + 3 * 512 + 64, m1r);
    vu::ax(rk, 8, 8, K_C72_156, re_a + 3 * 512 + 64, re_a);
    vu::ax(rk, 8, 8, K_C72_156, re_a + 8 * 512 + 64, om1r);
    vu::ax(rk, 8, 8, K_C144_156, re_a + 8 * 512 + 64, re_a + 512);
    vu::ax(rk, 8, 8, -K_S144_156, re_a + 2 * 512 + 64, n1r);
    vu::ax(rk, 8, 8, K_S72_156, re_a + 2 * 512 + 64, n2r);
    vu::ax(rk, 8, 8, -K_S72_156, re_a + 9 * 512 + 64, on1r);
    vu::ax(rk, 8, 8, K_S144_156, re_a + 9 * 512 + 64, on2r);
    vu::ax(rk, 8, 8, K_C144_156, im_a + 3 * 512 + 64, m1i);
    vu::ax(rk, 8, 8, K_C72_156, im_a + 3 * 512 + 64, im_a);
    vu::ax(rk, 8, 8, K_C72_156, im_a + 8 * 512 + 64, om1i);
    vu::ax(rk, 8, 8, K_C144_156, im_a + 8 * 512 + 64, im_a + 512);
    vu::ax(rk, 8, 8, -K_S144_156, im_a + 2 * 512 + 64, n1i);
    vu::ax(rk, 8, 8, K_S72_156, im_a + 2 * 512 + 64, n2i);
    vu::ax(rk, 8, 8, -K_S72_156, im_a + 9 * 512 + 64, on1i);
    vu::ax(rk, 8, 8, K_S144_156, im_a + 9 * 512 + 64, on2i);
    vu::bv();
    vu::s3(rk, 8, 8, 8, m1r, n1i, re_b + 2 * ny8); vu::a3(rk, 8, 8, 8, m1r, n1i, re_b + 8 * ny8);
    vu::s3(rk, 8, 8, 8, re_a, n2i, re_b + 4 * ny8); vu::a3(rk, 8, 8, 8, re_a, n2i, re_b + 6 * ny8);
    vu::s3(rk, 8, 8, 8, om1r, on1i, re_b + 1 * ny8); vu::a3(rk, 8, 8, 8, om1r, on1i, re_b + 9 * ny8);
    vu::s3(rk, 8, 8, 8, re_a + 512, on2i, re_b + 3 * ny8); vu::a3(rk, 8, 8, 8, re_a + 512, on2i, re_b + 7 * ny8);
    vu::a3(rk, 8, 8, 8, m1i, n1r, im_b + 2 * ny8); vu::s3(rk, 8, 8, 8, m1i, n1r, im_b + 8 * ny8);
    vu::a3(rk, 8, 8, 8, im_a, n2r, im_b + 4 * ny8); vu::s3(rk, 8, 8, 8, im_a, n2r, im_b + 6 * ny8);
    vu::a3(rk, 8, 8, 8, om1i, on1r, im_b + 1 * ny8); vu::s3(rk, 8, 8, 8, om1i, on1r, im_b + 9 * ny8);
    vu::a3(rk, 8, 8, 8, im_a + 512, on2r, im_b + 3 * ny8); vu::s3b(rk, 8, 8, 8, im_a + 512, on2r, im_b + 7 * ny8);
}

static __aicore__ __attribute__((always_inline)) inline void s48_p1_r10_s1(
    __ubuf__ float* re_a, __ubuf__ float* im_a,
    __ubuf__ float* re_b, __ubuf__ float* im_b, __ubuf__ float* ws)
{
    constexpr uint8_t rk = 8;
    __ubuf__ float* e0r = ws + 0 * 512;  __ubuf__ float* e0i = ws + 10 * 512 + 64;
    __ubuf__ float* e1r = ws + 1 * 512;  __ubuf__ float* e1i = ws + 11 * 512 + 64;
    __ubuf__ float* e2r = ws + 2 * 512;  __ubuf__ float* e2i = ws + 12 * 512 + 64;
    __ubuf__ float* od0r = ws + 3 * 512; __ubuf__ float* od0i = ws + 13 * 512 + 64;
    __ubuf__ float* od1r = ws + 4 * 512; __ubuf__ float* od1i = ws + 14 * 512 + 64;
    __ubuf__ float* od2r = ws + 5 * 512; __ubuf__ float* od2i = ws + 15 * 512 + 64;
    __ubuf__ float* e3i = ws + 6 * 512;  __ubuf__ float* e3r = ws + 16 * 512 + 64;
    __ubuf__ float* a4i = ws + 7 * 512;  __ubuf__ float* a4r = ws + 17 * 512 + 64;
    __ubuf__ float* od3i = ws + 8 * 512; __ubuf__ float* od3r = ws + 18 * 512 + 64;
    __ubuf__ float* od4i = ws + 9 * 512; __ubuf__ float* od4r = ws + 19 * 512 + 64;
    vu::a3(rk, 8, 8, 8, e1r, a4r, re_a + 5 * 512 + 64); vu::s3(rk, 8, 8, 8, e1r, a4r, re_a + 4 * 512 + 64);
    vu::a3(rk, 8, 8, 8, e2r, e3r, re_a + 3 * 512 + 64); vu::s3(rk, 8, 8, 8, e2r, e3r, re_a + 2 * 512 + 64);
    vu::s3(rk, 8, 8, 8, od1r, od4r, re_a + 6 * 512 + 64); vu::a3(rk, 8, 8, 8, od1r, od4r, re_a + 7 * 512 + 64);
    vu::s3(rk, 8, 8, 8, od2r, od3r, re_a + 8 * 512 + 64); vu::a3(rk, 8, 8, 8, od2r, od3r, re_a + 9 * 512 + 64);
    vu::a3(rk, 8, 8, 8, e1i, a4i, im_a + 5 * 512 + 64); vu::s3(rk, 8, 8, 8, e1i, a4i, im_a + 4 * 512 + 64);
    vu::a3(rk, 8, 8, 8, e2i, e3i, im_a + 3 * 512 + 64); vu::s3(rk, 8, 8, 8, e2i, e3i, im_a + 2 * 512 + 64);
    vu::s3(rk, 8, 8, 8, od1i, od4i, im_a + 6 * 512 + 64); vu::a3(rk, 8, 8, 8, od1i, od4i, im_a + 7 * 512 + 64);
    vu::s3(rk, 8, 8, 8, od2i, od3i, im_a + 8 * 512 + 64); vu::a3(rk, 8, 8, 8, od2i, od3i, im_a + 9 * 512 + 64);
    vu::as(rk, 8, 8, 0.0f, e0r, re_a); vu::as(rk, 8, 8, 0.0f, od0r, re_a + 512);
    vu::as(rk, 8, 8, 0.0f, e0r, re_b); vu::as(rk, 8, 8, 0.0f, od0r, re_b + 5 * 512);
    vu::as(rk, 8, 8, 0.0f, e0i, im_a); vu::as(rk, 8, 8, 0.0f, od0i, im_a + 512);
    vu::as(rk, 8, 8, 0.0f, e0i, im_b); vu::as(rk, 8, 8, 0.0f, od0i, im_b + 5 * 512);
    vu::bv();
}

static __aicore__ inline void s48_p1_r10(
    __ubuf__ float* re_a, __ubuf__ float* im_a,
    __ubuf__ float* re_b, __ubuf__ float* im_b, __ubuf__ float* ws)
{
    constexpr uint8_t rk = 8;
    vu::vmk(~0ULL, 0);
    vadd(ws + 0 * 512, re_a + 0, re_a + 40, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 1 * 512, re_a + 8, re_a + 48, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 2 * 512, re_a + 16, re_a + 56, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 16 * 512 + 64, re_a + 24, re_a + 64, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 17 * 512 + 64, re_a + 32, re_a + 72, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 3 * 512, re_a + 0, re_a + 40, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 4 * 512, re_a + 8, re_a + 48, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 5 * 512, re_a + 16, re_a + 56, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 18 * 512 + 64, re_a + 24, re_a + 64, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 19 * 512 + 64, re_a + 32, re_a + 72, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 10 * 512 + 64, im_a + 0, im_a + 40, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 11 * 512 + 64, im_a + 8, im_a + 48, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 12 * 512 + 64, im_a + 16, im_a + 56, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 6 * 512, im_a + 24, im_a + 64, rk, 1, 10, 10, 8, 80, 80);
    vadd(ws + 7 * 512, im_a + 32, im_a + 72, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 13 * 512 + 64, im_a + 0, im_a + 40, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 14 * 512 + 64, im_a + 8, im_a + 48, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 15 * 512 + 64, im_a + 16, im_a + 56, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 8 * 512, im_a + 24, im_a + 64, rk, 1, 10, 10, 8, 80, 80);
    vsub(ws + 9 * 512, im_a + 32, im_a + 72, rk, 1, 10, 10, 8, 80, 80);
    vu::bv();
    s48_p1_r10_s1(re_a, im_a, re_b, im_b, ws);
    s48_p1_r10_s2(re_a, im_a, re_b, im_b, ws);
    s48_p1_r10_s3(re_a, im_a, re_b, im_b, ws);
}

static __aicore__ inline void s48_aiv_p1_init(__gm__ float* gIn, int32_t sl_beg, int64_t plane_f) {
    __ubuf__ float* tw_yz = ub_f32(0);
    __ubuf__ float* re_b = ub_f32(54784);
    __ubuf__ float* im_b = ub_f32(76032);
    __ubuf__ float* re_a = ub_f32(97280);
    __ubuf__ float* im_a = ub_f32(120576);
    __ubuf__ float* io_p1 = ub_f32(143872);
    vu::ld(1, 80, 0, 0, const_cast<__gm__ float*>(k_tab_rotslab.data), tw_yz);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    vu::ld(1, 1280, 0, 0, gIn + static_cast<int64_t>(sl_beg) * plane_f, io_p1);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    uint64_t vs[16];
    uint64_t vd[16];
    for (int32_t i = 0; i < 8; ++i) {
        vs[i] = reinterpret_cast<uint64_t>(re_a + i * 8);
        vs[8 + i] = reinterpret_cast<uint64_t>(im_a + i * 8);
        vd[2 * i] = reinterpret_cast<uint64_t>(re_b + i * 648 + ((i >= 4) ? 32 : 0));
        vd[2 * i + 1] = reinterpret_cast<uint64_t>(im_b + i * 648 + ((i >= 4) ? 64 : 32));
    }
    load_va_regs(vd, vs, false);
    vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    set_vector_mask(0, (1ULL << 56) - 1ULL);
    vu::ms(1, 8, 8, 1.0f, tw_yz + 0, ub_f32(2560));   vu::ms(1, 8, 8, 1.0f, tw_yz + 0, ub_f32(2816));
    vu::ms(1, 8, 8, 1.0f, tw_yz + 80, ub_f32(3072));  vu::ms(1, 8, 8, 1.0f, tw_yz + 80, ub_f32(3328));
    vu::ms(1, 8, 8, 1.0f, tw_yz + 160, ub_f32(3584)); vu::ms(1, 8, 8, 1.0f, tw_yz + 160, ub_f32(3840));
    vu::vmk(~0ULL, 0);
    vu::ms(1, 8, 8, 1.0f, tw_yz + 240, ub_f32(4096)); vu::ms(1, 8, 8, 1.0f, tw_yz + 240, ub_f32(4352));
    vu::ms(1, 8, 8, 1.0f, tw_yz + 320, ub_f32(4608)); vu::ms(1, 8, 8, 1.0f, tw_yz + 320, ub_f32(4864));
    vu::ms(1, 8, 8, 1.0f, tw_yz + 400, ub_f32(5120)); vu::ms(1, 8, 8, 1.0f, tw_yz + 400, ub_f32(5376));
    vu::vmk(0xFFULL, 0);
    vu::ms(1, 8, 8, 1.0f, tw_yz + 304, ub_f32(5632)); vu::ms(1, 8, 8, 1.0f, tw_yz + 304, ub_f32(5888));
    vu::ms(1, 8, 8, 1.0f, tw_yz + 384, ub_f32(5664)); vu::ms(1, 8, 8, 1.0f, tw_yz + 384, ub_f32(5920));
    vu::ms(1, 8, 8, 1.0f, tw_yz + 464, ub_f32(5696)); vu::ms(1, 8, 8, 1.0f, tw_yz + 464, ub_f32(5952));
}

#endif  // __DAV_C220_VEC__

}  // namespace Slab48Unit
}  // namespace ls_fft156

#endif  // FFT3D_S48_B_H

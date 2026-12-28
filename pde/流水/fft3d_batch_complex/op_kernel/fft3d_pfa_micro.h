/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT3D_PFA_MICRO_H_
#define FFT3D_PFA_MICRO_H_

#include "fft3d_common.h"

namespace ls_fft156 {

struct Pfa135Unit {
#ifdef __DAV_C220_VEC__
template<int32_t Lanes>
static __aicore__ __attribute__((always_inline)) inline void pfa_s9_s2(
    __ubuf__ float* mat_a, __ubuf__ float* ws, float dir_s)
{
    constexpr int32_t row_f = 32 * Lanes;
    constexpr int32_t half_f = 16 * Lanes;
    constexpr uint8_t row_b = static_cast<uint8_t>(4 * Lanes);
    constexpr uint64_t re_m = (Lanes == 1) ? 0xFFFFULL : 0xFFFFFFFFULL;
    float s3 = dir_s * K_S60_156;
    float c1 = 0.7660444431189780f;  float s1 = dir_s * 0.6427876096865393f;
    float c2 = 0.1736481776669304f;  float s4 = dir_s * 0.3420201433256687f;
    float c4 = -0.9396926207859084f;
    vu::a3(1, row_b, row_b, row_b, ws + 15 * row_f, ws + 3 * row_f, ws + 20 * row_f);
    vu::a3(1, row_b, row_b, row_b, ws + 19 * row_f, ws + 7 * row_f, ws + 21 * row_f);
    vu::ax(1, row_b, row_b, s1, ws + 16 * row_f, ws + 23 * row_f);
    vu::ax(1, row_b, row_b, s1, ws + 18 * row_f, ws + 24 * row_f);
    vu::ax(1, row_b, row_b, s4, ws + 18 * row_f, ws + 25 * row_f);
    vu::ax(1, row_b, row_b, c1, ws + 13 * row_f, ws + 8 * row_f);
    vu::ax(1, row_b, row_b, c2, ws + 13 * row_f, ws + 9 * row_f);
    vu::ax(1, row_b, row_b, c4, ws + 13 * row_f, ws + 10 * row_f);
    vu::bv();
    vu::a3(1, row_b, row_b, row_b, ws + 12 * row_f, ws + 20 * row_f, mat_a);
    vu::ax(1, row_b, row_b, -0.5f, ws + 20 * row_f, ws + 11 * row_f);
    vu::ms(1, row_b, row_b, s3, ws + 21 * row_f, ws + 26 * row_f);
    vu::ax(1, row_b, row_b, s4, ws + 17 * row_f, ws + 23 * row_f);
    vu::ax(1, row_b, row_b, s4, ws + 16 * row_f, ws + 24 * row_f);
    vu::ax(1, row_b, row_b, -s1, ws + 17 * row_f, ws + 25 * row_f);
    vu::ax(1, row_b, row_b, c2, ws + 14 * row_f, ws + 8 * row_f);
    vu::ax(1, row_b, row_b, c4, ws + 14 * row_f, ws + 9 * row_f);
    vu::ax(1, row_b, row_b, c1, ws + 14 * row_f, ws + 10 * row_f);
    vu::bv();
    vu::vmk(re_m, 0);
    vu::s3(4, row_b, row_b, row_b, ws + 8 * row_f, ws + 23 * row_f + half_f, mat_a + 1 * row_f);
    vu::a3(4, row_b, row_b, row_b, ws + 8 * row_f, ws + 23 * row_f + half_f, mat_a + 5 * row_f);
    vu::a3(4, row_b, row_b, row_b, ws + 8 * row_f + half_f, ws + 23 * row_f, mat_a + 1 * row_f + half_f);
    vu::s3b(4, row_b, row_b, row_b, ws + 8 * row_f + half_f, ws + 23 * row_f, mat_a + 5 * row_f + half_f);
}

template<int32_t Lanes>
static __aicore__ inline void pfa_s9(__ubuf__ float* mat_a, __ubuf__ float* ws, float dir_s) {
    constexpr int32_t row_f = 32 * Lanes;
    constexpr uint8_t row_b = static_cast<uint8_t>(4 * Lanes);
    constexpr uint64_t full_m = (Lanes == 1) ? 0xFFFFFFFFULL : ~0ULL;
    float s3 = dir_s * K_S60_156;
    if constexpr (Lanes == 1) {
        vu::a3(2, 8, 8, 8, mat_a + 1 * row_f, mat_a + 5 * row_f, ws + 0 * row_f);
        vu::s3(2, 8, 8, 8, mat_a + 1 * row_f, mat_a + 5 * row_f, ws + 4 * row_f);
        vu::vmk(full_m, 0);
    } else {
        vu::vmk(full_m, 0);
        vu::a3(4, row_b, row_b, row_b, mat_a + 1 * row_f, mat_a + 5 * row_f, ws + 0 * row_f);
        vu::s3(4, row_b, row_b, row_b, mat_a + 1 * row_f, mat_a + 5 * row_f, ws + 4 * row_f);
    }
    vu::as(3, row_b, 0, 0.0f, mat_a, ws + 8 * row_f);
    vu::bv();
    vu::a3(1, row_b, row_b, row_b, ws + 4 * row_f, ws + 5 * row_f, ws + 16 * row_f);
    vu::a3(1, row_b, row_b, row_b, ws + 5 * row_f, ws + 7 * row_f, ws + 17 * row_f);
    vu::s3(1, row_b, row_b, row_b, ws + 4 * row_f, ws + 7 * row_f, ws + 18 * row_f);
    vu::s3(1, row_b, row_b, row_b, ws + 4 * row_f, ws + 5 * row_f, ws + 19 * row_f);
    vu::a3(1, row_b, row_b, row_b, ws + 0 * row_f, ws + 1 * row_f, ws + 15 * row_f);
    vu::s3(2, row_b, row_b, 0, ws + 0 * row_f, ws + 3 * row_f, ws + 13 * row_f);
    vu::a3(2, row_b, 0, 0, mat_a, ws + 2 * row_f, ws + 11 * row_f);
    vu::ax(3, row_b, 0, -0.5f, ws + 2 * row_f, ws + 8 * row_f);
    vu::ms(2, static_cast<uint8_t>(2 * row_b), 0, s3, ws + 6 * row_f, ws + 23 * row_f);
    vu::ms(1, row_b, row_b, -s3, ws + 6 * row_f, ws + 24 * row_f);
    vu::bv();
    pfa_s9_s2<Lanes>(mat_a, ws, dir_s);
}

template<int32_t Lanes>
static __aicore__ inline void pfa_s5(
    __ubuf__ float* mat_a, __ubuf__ float* mat_b, __ubuf__ float* ws, float sc, float dir_s)
{
    constexpr int32_t row_f = 32 * Lanes;
    constexpr int32_t half_f = 16 * Lanes;
    constexpr uint8_t row_b = static_cast<uint8_t>(4 * Lanes);
    constexpr uint64_t full_m = (Lanes == 1) ? 0xFFFFFFFFULL : ~0ULL;
    constexpr uint64_t re_m = (Lanes == 1) ? 0xFFFFULL : 0xFFFFFFFFULL;
    float c5a = K_C72_156 * sc;
    float c5b = K_C144_156 * sc;
    float s5a = dir_s * K_S72_156 * sc;
    float s5b = dir_s * K_S144_156 * sc;
    __ubuf__ float* s1 = ws + 0 * row_f;  __ubuf__ float* s2 = ws + 3 * row_f;
    __ubuf__ float* d1 = ws + 6 * row_f;  __ubuf__ float* d2 = ws + 9 * row_f;
    __ubuf__ float* m1 = ws + 12 * row_f; __ubuf__ float* m2 = ws + 15 * row_f;
    __ubuf__ float* n1 = ws + 18 * row_f; __ubuf__ float* n2 = ws + 21 * row_f;
    __ubuf__ float* s0 = ws + 24 * row_f;
    vu::vmk(full_m, 0);
    vu::ms(3, row_b, row_b, sc, mat_b, mat_a);
    vu::ms(3, row_b, row_b, sc, mat_b, m1);
    vu::ms(3, row_b, row_b, sc, mat_b, m2);
    vu::a3(3, row_b, row_b, row_b, mat_b + 3 * row_f, mat_b + 12 * row_f, s1);
    vu::a3(3, row_b, row_b, row_b, mat_b + 6 * row_f, mat_b + 9 * row_f, s2);
    vu::s3(3, row_b, row_b, row_b, mat_b + 3 * row_f, mat_b + 12 * row_f, d1);
    vu::s3b(3, row_b, row_b, row_b, mat_b + 6 * row_f, mat_b + 9 * row_f, d2);
    vu::a3(3, row_b, row_b, row_b, s1, s2, s0);
    vu::ms(3, row_b, row_b, s5a, d1, n1);
    vu::ms(3, row_b, row_b, s5b, d1, n2);
    vu::ax(3, row_b, row_b, c5a, s1, m1);
    vu::ax(3, row_b, row_b, c5b, s1, m2);
    vu::bv();
    vu::ax(3, row_b, row_b, sc, s0, mat_a);
    vu::ax(3, row_b, row_b, s5b, d2, n1);
    vu::ax(3, row_b, row_b, -s5a, d2, n2);
    vu::ax(3, row_b, row_b, c5b, s2, m1);
    vu::ax(3, row_b, row_b, c5a, s2, m2);
    vu::bv();
    vu::vmk(re_m, 0);
    vu::s3(3, row_b, row_b, row_b, m1, n1 + half_f, mat_a + 3 * row_f);
    vu::a3(3, row_b, row_b, row_b, m1, n1 + half_f, mat_a + 12 * row_f);
    vu::s3(3, row_b, row_b, row_b, m2, n2 + half_f, mat_a + 6 * row_f);
    vu::a3(3, row_b, row_b, row_b, m2, n2 + half_f, mat_a + 9 * row_f);
    vu::a3(3, row_b, row_b, row_b, m1 + half_f, n1, mat_a + 3 * row_f + half_f);
    vu::s3(3, row_b, row_b, row_b, m1 + half_f, n1, mat_a + 12 * row_f + half_f);
    vu::a3(3, row_b, row_b, row_b, m2 + half_f, n2, mat_a + 6 * row_f + half_f);
    vu::s3b(3, row_b, row_b, row_b, m2 + half_f, n2, mat_a + 9 * row_f + half_f);
}

template<int32_t Lanes>
static __aicore__ inline void pfa_s3(
    __ubuf__ float* mat_b, __ubuf__ float* mat_a, __ubuf__ float* ws, float s3)
{
    constexpr int32_t row_f = 32 * Lanes;
    constexpr int32_t half_f = 16 * Lanes;
    constexpr uint8_t row_b = static_cast<uint8_t>(4 * Lanes);
    constexpr uint8_t str_b = static_cast<uint8_t>(12 * Lanes);
    constexpr uint64_t full_m = (Lanes == 1) ? 0xFFFFFFFFULL : ~0ULL;
    constexpr uint64_t re_m = (Lanes == 1) ? 0xFFFFULL : 0xFFFFFFFFULL;
    __ubuf__ float* s = ws;
    __ubuf__ float* d = ws + 5 * row_f;
    __ubuf__ float* m = ws + 10 * row_f;
    __ubuf__ float* o = ws + 15 * row_f;
    vu::vmk(full_m, 0);
    vu::as(5, row_b, str_b, 0.0f, mat_a, m);
    vu::a3(5, row_b, str_b, str_b, mat_a + 1 * row_f, mat_a + 2 * row_f, s);
    vu::s3b(5, row_b, str_b, str_b, mat_a + 1 * row_f, mat_a + 2 * row_f, d);
    vu::ms(5, row_b, row_b, s3, d, o);
    vu::a3(5, str_b, str_b, row_b, mat_a, s, mat_b);
    vu::ax(5, row_b, row_b, -0.5f, s, m);
    vu::bv();
    vu::vmk(re_m, 0);
    vu::s3(5, str_b, row_b, row_b, m, o + half_f, mat_b + 1 * row_f);
    vu::a3(5, str_b, row_b, row_b, m, o + half_f, mat_b + 2 * row_f);
    vu::a3(5, str_b, row_b, row_b, m + half_f, o, mat_b + 1 * row_f + half_f);
    vu::s3b(5, str_b, row_b, row_b, m + half_f, o, mat_b + 2 * row_f + half_f);
}

template<int32_t Lanes>
static __aicore__ inline void pfa_init(
    __gm__ float* gIn, int32_t cid, __ubuf__ uint32_t* pack_t, __ubuf__ uint32_t* zip_t,
    __ubuf__ float* ws, __ubuf__ float* mat_a, __ubuf__ float* mat_b, __ubuf__ float* mem_io)
{
    constexpr int32_t row_f = 32 * Lanes;
    constexpr uint32_t io_bytes = static_cast<uint32_t>(1080 * Lanes);
    constexpr int64_t io_floats = static_cast<int64_t>(270 * Lanes);
    copy_gm_to_ubuf_align_b32(mem_io, gIn + static_cast<int64_t>(cid) * io_floats, 0, 1, io_bytes, 0, 0, 0, 0);
    if constexpr (Lanes == 1) {
        vu::ld(1, 40, 0, 0, const_cast<__gm__ uint32_t*>(k_tab_pfa1.gather_in), pack_t);
        vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        vu::ld(1, 104, 0, 0, const_cast<__gm__ uint32_t*>(k_tab_pfa1.gather_out), zip_t);
        vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    } else {
        vu::ld(1, 72, 0, 0, const_cast<__gm__ uint32_t*>(k_tab_pfa2.gather_in), pack_t);
        vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        vu::ld(1, 200, 0, 0, const_cast<__gm__ uint32_t*>(k_tab_pfa2.gather_out), zip_t);
        vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    }
    uint64_t vd[16];
    uint64_t vs[16];
    constexpr int32_t ws_src_idx[8] = { 0, 1, 3, 2, 6, 7, 5, 4 };
    vs[0] = reinterpret_cast<uint64_t>(mat_a);
    for (int32_t k = 0; k < 8; ++k) { vs[1 + k] = reinterpret_cast<uint64_t>(ws + ws_src_idx[k] * row_f); }
    for (int32_t r = 9; r < 16; ++r) { vs[r] = reinterpret_cast<uint64_t>(mat_a); }
    for (int32_t c = 0; c < 8; ++c) {
        vd[2 * c] = reinterpret_cast<uint64_t>(mat_b + c * row_f);
        vd[2 * c + 1] = reinterpret_cast<uint64_t>(mat_b + c * row_f + 8);
    }
    load_va_regs(vd, vs, false);
    for (int32_t r = 0; r < 16; ++r) { vs[r] += 32ULL; }
    for (int32_t c = 0; c < 16; ++c) { vd[c] += static_cast<uint64_t>(8 * row_f * 4); }
    load_va_regs(vd, vs, true);
}

template<int32_t Lanes>
static __aicore__ inline void pfa_run_one(
    __gm__ float* gOut, int32_t idx, int32_t cid, int32_t work_n, int32_t ncores,
    __ubuf__ uint32_t* pack_t, __ubuf__ uint32_t* zip_t,
    __ubuf__ float* tw_c, __ubuf__ float* use_im, __ubuf__ float* use_nim,
    float sc, float dir_s)
{
    constexpr int32_t row_f = 32 * Lanes;
    constexpr int32_t half_f = 16 * Lanes;
    constexpr uint8_t row_b = static_cast<uint8_t>(4 * Lanes);
    constexpr uint8_t half_b = static_cast<uint8_t>(2 * Lanes);
    constexpr uint8_t gath_r = (Lanes == 1) ? 5 : 9;
    constexpr uint32_t io_bytes = static_cast<uint32_t>(1080 * Lanes);
    constexpr int64_t io_floats = static_cast<int64_t>(270 * Lanes);
    constexpr uint64_t full_m = (Lanes == 1) ? 0xFFFFFFFFULL : ~0ULL;
    constexpr uint64_t re_m = (Lanes == 1) ? 0xFFFFULL : 0xFFFFFFFFULL;
    __ubuf__ float* ws = ub_f32(9216);
    __ubuf__ float* mat_b = ub_f32(16384);
    __ubuf__ float* mat_a = ub_f32(20480);
    __ubuf__ float* mem_io = ub_f32(24576);
    vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    vu::vmk(~0ULL, 0);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(mat_a), pack_t, 24576u, 8, gath_r);
    vu::bv();
    pfa_s9<Lanes>(mat_a, ws, dir_s);
    if (idx == cid) { vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID1); }
    vu::vmk(full_m, 0);
    vu::m3b(8, row_b, row_b, row_b, mat_a + row_f, tw_c, ws);
    vu::vmk(re_m, 0);
    vu::f3(8, row_b, row_b, half_b, mat_a + row_f + half_f, use_nim, ws);
    vu::f3b(8, row_b, row_b, half_b, mat_a + row_f, use_im, ws + half_f);
    scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(2 * Lanes), 2, 2);
    scatter_vnchwconv_b32(VA4, VA6, static_cast<uint8_t>(2 * Lanes), 2, 2);
    vu::bv();
    pfa_s5<Lanes>(mat_a, mat_b, ws, sc, dir_s);
    pfa_s3<Lanes>(mat_b, mat_a, ws, dir_s * K_S60_156);
    vu::vmk(~0ULL, 0);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(mem_io), zip_t, 16384u, 8, gath_r);
    vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(gOut + static_cast<int64_t>(idx) * io_floats, mem_io, 0, 1, io_bytes, 0, 0, 0, 0);
    if (idx + ncores < work_n) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
}

template<int32_t Lanes>
static __aicore__ inline void do_pfa135(
    __gm__ float* gIn, __gm__ float* gOut, int32_t work_n, uint32_t cBits, float kNorm)
{
    const int32_t cid = static_cast<int32_t>(get_block_idx());
    const int32_t ncores = static_cast<int32_t>(get_block_num());
    if (cid >= work_n) { return; }
    constexpr uint32_t io_bytes = static_cast<uint32_t>(1080 * Lanes);
    constexpr int64_t io_floats = static_cast<int64_t>(270 * Lanes);
    float dir_s = ((cBits & 8u) != 0u) ? 1.0f : -1.0f;
    float sc = ((cBits & 16u) != 0u) ? kNorm : 1.0f;

    __ubuf__ uint32_t* pack_t = ub_u32(0);
    __ubuf__ uint32_t* zip_t = ub_u32(2560);
    __ubuf__ float* tw_c = reinterpret_cast<__ubuf__ float*>(zip_t + ((Lanes == 1) ? 320 : 576));
    __ubuf__ float* tw_s = tw_c + ((Lanes == 1) ? 256 : 512);
    __ubuf__ float* tw_ns = tw_s + ((Lanes == 1) ? 128 : 256);
    __ubuf__ float* mem_io = ub_f32(24576);
    pfa_init<Lanes>(gIn, cid, pack_t, zip_t, ub_f32(9216), ub_f32(20480), ub_f32(16384), mem_io);
    __ubuf__ float* use_im = (dir_s > 0.0f) ? tw_ns : tw_s;
    __ubuf__ float* use_nim = (dir_s > 0.0f) ? tw_s : tw_ns;

    for (int32_t idx = cid; idx < work_n; idx += ncores) {
        if (idx > cid) {
            copy_gm_to_ubuf_align_b32(mem_io, gIn + static_cast<int64_t>(idx) * io_floats, 0, 1, io_bytes, 0, 0, 0, 0);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        pfa_run_one<Lanes>(gOut, idx, cid, work_n, ncores, pack_t, zip_t, tw_c, use_im, use_nim, sc, dir_s);
    }
}
#endif
};

struct MicroUnit {
#ifdef __DAV_C220_VEC__
static __aicore__ inline void do_line4_fwd(__gm__ float* gIn, __gm__ float* gOut, int32_t nB) {
    __ubuf__ float* buf = ub_f32(0);
    for (int32_t b = 0; b < nB; ++b) {
        const int64_t off = static_cast<int64_t>(b) * 8;
        vu::ld(1, 1, 0, 0, gIn + off, buf);
        vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID0);
        float er0 = buf[0] + buf[4], ei0 = buf[1] + buf[5];
        float dr0 = buf[0] - buf[4], di0 = buf[1] - buf[5];
        float er1 = buf[2] + buf[6], ei1 = buf[3] + buf[7];
        float dr1 = buf[2] - buf[6], di1 = buf[3] - buf[7];
        buf[8] = er0 + er1;  buf[9] = ei0 + ei1;
        buf[10] = dr0 + di1; buf[11] = di0 - dr1;
        buf[12] = er0 - er1; buf[13] = ei0 - ei1;
        buf[14] = dr0 - di1; buf[15] = di0 + dr1;
        vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 1, 0, 0, buf + 8, gOut + off);
        if (b + 1 < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

static __aicore__ inline void do_grid2x2_fwd(__gm__ float* gIn, __gm__ float* gOut, int32_t nB) {
    __ubuf__ float* buf = ub_f32(0);
    for (int32_t b = 0; b < nB; ++b) {
        const int64_t off = static_cast<int64_t>(b) * 8;
        vu::ld(1, 1, 0, 0, gIn + off, buf);
        vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID0);
        float s0r = buf[0] + buf[4], s0i = buf[1] + buf[5];
        float d0r = buf[0] - buf[4], d0i = buf[1] - buf[5];
        float s1r = buf[2] + buf[6], s1i = buf[3] + buf[7];
        float d1r = buf[2] - buf[6], d1i = buf[3] - buf[7];
        buf[8] = s0r + s1r;  buf[9] = s0i + s1i;
        buf[10] = s0r - s1r; buf[11] = s0i - s1i;
        buf[12] = d0r + d1r; buf[13] = d0i + d1i;
        buf[14] = d0r - d1r; buf[15] = d0i - d1i;
        vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 1, 0, 0, buf + 8, gOut + off);
        if (b + 1 < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}

static __aicore__ inline void micro_line4(__ubuf__ float* buf, float j_sgn, bool do_scl, float kNorm) {
    float p0r = buf[0] + buf[4], p0i = buf[1] + buf[5];
    float p1r = buf[0] - buf[4], p1i = buf[1] - buf[5];
    float q0r = buf[2] + buf[6], q0i = buf[3] + buf[7];
    float q1r = (buf[2] - buf[6]) * j_sgn, q1i = (buf[3] - buf[7]) * j_sgn;
    float y[8] = { p0r + q0r, p0i + q0i, p1r + q1i, p1i - q1r, p0r - q0r, p0i - q0i, p1r - q1i, p1i + q1r };
    for (int32_t k = 0; k < 8; ++k) { buf[8 + k] = do_scl ? (y[k] * kNorm) : y[k]; }
}

static __aicore__ inline void micro_grid2x2(__ubuf__ float* buf, uint32_t cBits, bool do_scl, float kNorm) {
    float xr[4] = { buf[0], buf[2], buf[4], buf[6] };
    float xi[4] = { buf[1], buf[3], buf[5], buf[7] };
    if ((cBits & 1u) != 0u) {
        float r0 = xr[0] + xr[2], r2 = xr[0] - xr[2], r1 = xr[1] + xr[3], r3 = xr[1] - xr[3];
        float i0 = xi[0] + xi[2], i2 = xi[0] - xi[2], i1 = xi[1] + xi[3], i3 = xi[1] - xi[3];
        xr[0] = r0; xr[1] = r1; xr[2] = r2; xr[3] = r3;
        xi[0] = i0; xi[1] = i1; xi[2] = i2; xi[3] = i3;
    }
    if ((cBits & 2u) != 0u) {
        float r0 = xr[0] + xr[1], r1 = xr[0] - xr[1], r2 = xr[2] + xr[3], r3 = xr[2] - xr[3];
        float i0 = xi[0] + xi[1], i1 = xi[0] - xi[1], i2 = xi[2] + xi[3], i3 = xi[2] - xi[3];
        xr[0] = r0; xr[1] = r1; xr[2] = r2; xr[3] = r3;
        xi[0] = i0; xi[1] = i1; xi[2] = i2; xi[3] = i3;
    }
    for (int32_t k = 0; k < 4; ++k) {
        buf[8 + 2 * k] = do_scl ? (xr[k] * kNorm) : xr[k];
        buf[8 + 2 * k + 1] = do_scl ? (xi[k] * kNorm) : xi[k];
    }
}

static __aicore__ inline void do_micro_dft(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, int32_t layout_id, uint32_t cBits, float kNorm)
{
    if (get_subblockid() != 0) { return; }
    __ubuf__ float* buf = ub_f32(0);
    const bool do_scl = (cBits & 16u) != 0u;
    const float j_sgn = ((cBits & 8u) != 0u) ? -1.0f : 1.0f;
    const int64_t step_f = (layout_id == 2) ? 4 : 8;
    for (int32_t b = 0; b < nB; ++b) {
        const int64_t off = static_cast<int64_t>(b) * step_f;
        vu::ld(1, 1, 0, 0, gIn + off, buf);
        vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID0);
        if (layout_id == 0) {
            micro_line4(buf, j_sgn, do_scl, kNorm);
        } else if (layout_id == 1) {
            micro_grid2x2(buf, cBits, do_scl, kNorm);
        } else {
            const float s = do_scl ? kNorm : 1.0f;
            buf[8] = (buf[0] + buf[2]) * s;
            buf[9] = (buf[1] + buf[3]) * s;
            buf[10] = (buf[0] - buf[2]) * s;
            buf[11] = (buf[1] - buf[3]) * s;
        }
        vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID0);
        vu::st(1, 1, 0, 0, buf + 8, gOut + off);
        if (b + 1 < nB) { vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0); }
    }
}
#endif
};

}  // namespace ls_fft156

#endif  // FFT3D_PFA_MICRO_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_C64_B_H
#define FFT3D_C64_B_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace Cube64Unit {
#ifdef __DAV_C220_VEC__

static F156_SEC(".text.02_a159") F156_PAGE F156_NOINL __aicore__ void c64_col512(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* scr_r, __ubuf__ float* scr_i,
    __ubuf__ float* in_r, __ubuf__ float* ws, uint8_t in_rs)
{
    __ubuf__ float* tw_u = ub_f32(1536);
    __ubuf__ float* in_i = (in_rs == 8) ? scr_i : (in_r + 64);
    set_mask_norm();
    vu::vmk(~0ULL, 0);
    c64_col_r1(dst_r, dst_i, scr_r, scr_i, in_r, in_i, ws, in_rs);
    c64_col_tw(scr_r, scr_i, dst_r, dst_i, tw_u, tw_u + 896, tw_u + 1792);
    c64_col_r2(dst_r, dst_i, scr_r, scr_i, ws);
}

static F156_SEC(".text.02_a159") F156_NOINL __aicore__ void c64_r8_gap(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* in_r, __ubuf__ float* in_i, __ubuf__ float* ws_r)
{
    __ubuf__ float* ev = ws_r;
    __ubuf__ float* od = ws_r + 4224;
    vu::a3(8, 8, 8, 8, in_r + 0 * 520, in_r + 4 * 520 + 64, ev + 0 * 512);
    vu::s3(8, 8, 8, 8, in_r + 0 * 520, in_r + 4 * 520 + 64, ev + 2 * 512);
    vu::a3(8, 8, 8, 8, in_r + 2 * 520, in_r + 6 * 520 + 64, ev + 4 * 512 + 64);
    vu::s3(8, 8, 8, 8, in_r + 2 * 520, in_r + 6 * 520 + 64, ev + 6 * 512 + 64);
    vu::a3(8, 8, 8, 8, in_r + 1 * 520, in_r + 5 * 520 + 64, od + 0 * 512);
    vu::s3(8, 8, 8, 8, in_r + 1 * 520, in_r + 5 * 520 + 64, od + 2 * 512);
    vu::a3(8, 8, 8, 8, in_r + 3 * 520, in_r + 7 * 520 + 64, od + 4 * 512 + 64);
    vu::s3(8, 8, 8, 8, in_r + 3 * 520, in_r + 7 * 520 + 64, od + 6 * 512 + 64);
    vu::a3(8, 8, 8, 8, in_i + 0 * 520, in_i + 4 * 520 + 64, ev + 1 * 512);
    vu::s3(8, 8, 8, 8, in_i + 0 * 520, in_i + 4 * 520 + 64, ev + 3 * 512);
    vu::a3(8, 8, 8, 8, in_i + 2 * 520, in_i + 6 * 520 + 64, ev + 5 * 512 + 64);
    vu::s3(8, 8, 8, 8, in_i + 2 * 520, in_i + 6 * 520 + 64, ev + 7 * 512 + 64);
    vu::a3(8, 8, 8, 8, in_i + 1 * 520, in_i + 5 * 520 + 64, od + 1 * 512);
    vu::s3(8, 8, 8, 8, in_i + 1 * 520, in_i + 5 * 520 + 64, od + 3 * 512);
    vu::a3(8, 8, 8, 8, in_i + 3 * 520, in_i + 7 * 520 + 64, od + 5 * 512 + 64);
    vu::s3b(8, 8, 8, 8, in_i + 3 * 520, in_i + 7 * 520 + 64, od + 7 * 512 + 64);
    c64_r8_s2_s3(dst_r, dst_i, in_r, in_i, ws_r, 520);
    c64_r8_finish(dst_r, dst_i, in_r, in_i, ws_r, 520);
}

static __aicore__ __attribute__((always_inline)) inline void c64_slab_unpack(
    __ubuf__ float* io_slab, __ubuf__ float* re_a, __ubuf__ float* im_a)
{
    uint64_t vs[16];
    uint64_t vd[16];
    #pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        vs[k] = reinterpret_cast<uint64_t>(io_slab + k * 16);
        vs[8 + k] = reinterpret_cast<uint64_t>(io_slab + k * 16 + 8);
    }
    #pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        vd[4 * u + 0] = reinterpret_cast<uint64_t>(re_a + u * 8);
        vd[4 * u + 1] = reinterpret_cast<uint64_t>(re_a + (u + 4) * 8);
        vd[4 * u + 2] = reinterpret_cast<uint64_t>(im_a + u * 8);
        vd[4 * u + 3] = reinterpret_cast<uint64_t>(im_a + (u + 4) * 8);
    }
    load_va_regs(vd, vs, false);
    scatter_vnchwconv_b32(VA0, VA2, 32, 8, 16);
    #pragma unroll
    for (int32_t i = 0; i < 16; ++i) { vs[i] += 16384ULL; vd[i] += 8448ULL; }
    load_va_regs(vd, vs, true);
    scatter_vnchwconv_b32(VA4, VA6, 32, 8, 16);
    vu::bv();
}

static __aicore__ __attribute__((always_inline)) inline void c64_slab_twiddle(
    __ubuf__ float* re_a, __ubuf__ float* im_a, __ubuf__ float* re_b, __ubuf__ float* im_b,
    __ubuf__ float* ws_r, __ubuf__ float* tw_z)
{
    __ubuf__ float* tw64c = tw_z + 0;
    __ubuf__ float* tw64s = tw_z + 128;
    __ubuf__ float* tw64ns = tw_z + 256;
    __ubuf__ float* zr = ws_r + 64;
    __ubuf__ float* zi = ws_r + 3712;
    #pragma nounroll
    for (int32_t k0 = 1; k0 <= 7; ++k0) {
        const int32_t ko = k0 * 520;
        const int32_t zo = (k0 - 1) * 512;
        const int32_t to = (k0 - 1) * 8;
        vmul(re_a + ko, re_b + ko, tw64c + 64 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(re_a + ko + 64, re_b + ko + 64, tw64c + 0 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(im_a + ko, im_b + ko, tw64c + 0 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(im_a + ko + 64, im_b + ko + 64, tw64c + 64 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(zr + zo, im_b + ko, tw64ns + 0 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(zr + zo + 64, im_b + ko + 64, tw64ns + 64 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(zi + zo, re_b + ko, tw64s + 64 + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(zi + zo + 64, re_b + ko + 64, tw64s + 0 + to, 4, 1, 1, 0, 16, 16, 0);
    }
    vu::bv();
    #pragma nounroll
    for (int32_t k0 = 1; k0 <= 7; ++k0) {
        const int32_t ko = k0 * 520;
        const int32_t zo = (k0 - 1) * 512;
        vu::a3(4, 16, 16, 16, re_a + ko, zr + zo, re_b + ko);
        vu::a3(4, 16, 16, 16, re_a + ko + 64, zr + zo + 64, re_b + ko + 64);
        vu::a3(4, 16, 16, 16, im_a + ko, zi + zo, im_b + ko);
        vu::a3(4, 16, 16, 16, im_a + ko + 64, zi + zo + 64, im_b + ko + 64);
    }
    vu::bv();
}

static F156_SEC(".text.02_a159") F156_NOINL __aicore__ void c64_slab_yf(__ubuf__ float* io_slab) {
    __ubuf__ float* tw_z = ub_f32(0);
    __ubuf__ float* ws_r = ub_f32(12288);
    __ubuf__ float* re_b = ub_f32(49152);
    __ubuf__ float* im_b = ub_f32(66304);
    __ubuf__ float* re_a = ub_f32(83456);
    __ubuf__ float* im_a = ub_f32(104704);
    c64_slab_unpack(io_slab, re_a, im_a);
    c64_col512(re_b, im_b, re_a, im_a, re_a, ws_r, 8);
    uint64_t vs[16];
    uint64_t vd[16];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t go = i * 520 + ((i >= 4) ? 64 : 0);
        vs[i] = reinterpret_cast<uint64_t>(re_b + i * 8);
        vs[8 + i] = reinterpret_cast<uint64_t>(im_b + i * 8);
        vd[2 * i] = reinterpret_cast<uint64_t>(re_a + go);
        vd[2 * i + 1] = reinterpret_cast<uint64_t>(im_a + go);
    }
    load_va_regs(vd, vs, false);
    scatter_vnchwconv_b32(VA0, VA2, 64, 1, 8);
    vu::bv();
    vu::vmk(~0ULL, 0);
    c64_r8_gap(re_b, im_b, re_a, im_a, ws_r);
    c64_slab_twiddle(re_a, im_a, re_b, im_b, ws_r, tw_z);
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t go = i * 520 + ((i >= 4) ? 64 : 0);
        vs[i] = reinterpret_cast<uint64_t>(re_b + i * 520);
        vs[8 + i] = reinterpret_cast<uint64_t>(im_b + i * 520);
        vd[2 * i] = reinterpret_cast<uint64_t>(re_a + go);
        vd[2 * i + 1] = reinterpret_cast<uint64_t>(im_a + go);
    }
    load_va_regs(vd, vs, true);
    scatter_vnchwconv_b32(VA4, VA6, 64, 1, 1);
    vu::bv();
    c64_r8_gap(re_b, im_b, re_a, im_a, ws_r);
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        vs[i] = reinterpret_cast<uint64_t>(re_b + i * 520);
        vs[8 + i] = reinterpret_cast<uint64_t>(im_b + i * 520);
        vd[2 * i] = reinterpret_cast<uint64_t>(io_slab + i * 8);
        vd[2 * i + 1] = reinterpret_cast<uint64_t>(io_slab + 64 + i * 8);
    }
    load_va_regs(vd, vs, false);
    scatter_vnchwconv_b32(VA0, VA2, 64, 16, 1);
}

static __aicore__ inline void c64_aiv_p1_init_tw() {
    __ubuf__ float* tw_z = ub_f32(0);
    __ubuf__ float* tw_u = ub_f32(1536);
    uint64_t vt_s[16];
    uint64_t vt_d[16];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        vt_s[i] = reinterpret_cast<uint64_t>(tw_z);
        vt_s[8 + i] = reinterpret_cast<uint64_t>(tw_z + 128);
        vt_d[2 * i] = reinterpret_cast<uint64_t>(tw_u + i * 8);
        vt_d[2 * i + 1] = reinterpret_cast<uint64_t>(tw_u + 896 + i * 8);
    }
    load_va_regs(vt_d, vt_s, true);
    vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    set_mask_norm();
    scatter_vnchwconv_b32(VA4, VA6, 7, 16, 1);
    vu::vmk(~0ULL, 0);
    vu::ms(2, 8, 8, -1.0f, tw_z + 128, tw_z + 256);
    vu::bv();
    vu::ms(7, 16, 16, 1.0f, tw_u, tw_u + 64);
    vu::ms(7, 16, 16, 1.0f, tw_u + 896, tw_u + 960);
    vu::ms(7, 16, 16, -1.0f, tw_u + 896, tw_u + 1792);
    vu::ms(7, 16, 16, -1.0f, tw_u + 896, tw_u + 1856);
    vu::bv();
}

static __aicore__ inline void c64_aiv_p1(
    __gm__ float* gIn, __gm__ float* gOut,
    int32_t sl_beg, int32_t total_sl, int32_t ncores, int64_t slab_el)
{
    __ubuf__ float* io_b[2] = { ub_f32(126464), ub_f32(159232) };
    vu::ld(1, 32, 0, 0, const_cast<__gm__ float*>(k_tab_rot64.cos_pair), ub_f32(0));
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    if (sl_beg < total_sl) {
        vu::ld(1, 1024, 0, 0, gIn + static_cast<int64_t>(sl_beg) * slab_el, io_b[0]);
        vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        if (sl_beg + ncores < total_sl) {
            vu::ld(1, 1024, 0, 0, gIn + static_cast<int64_t>(sl_beg + ncores) * slab_el, io_b[1]);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
        }
    }
    c64_aiv_p1_init_tw();
    int32_t sel = 0;
    for (int32_t s = sl_beg; s < total_sl; s += ncores) {
        const int32_t ns = s + ncores;
        const int32_t nsel = sel ^ 1;
        const event_t ev = (sel != 0) ? EVENT_ID1 : EVENT_ID0;
        const event_t nev = (nsel != 0) ? EVENT_ID1 : EVENT_ID0;
        const event_t ev3 = (sel != 0) ? EVENT_ID3 : EVENT_ID2;
        if (s > sl_beg && ns < total_sl) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, nev);
            vu::ld(1, 1024, 0, 0, gIn + static_cast<int64_t>(ns) * slab_el, io_b[nsel]);
            set_flag(PIPE_MTE2, PIPE_V, nev);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        c64_slab_yf(io_b[sel]);
        set_flag(PIPE_V, PIPE_MTE3, ev3);
        wait_flag(PIPE_V, PIPE_MTE3, ev3);
        vu::st(1, 1024, 0, 0, io_b[sel], gOut + static_cast<int64_t>(s) * slab_el);
        if (s + 2 * ncores < total_sl) { set_flag(PIPE_MTE3, PIPE_MTE2, ev); }
        sel = nsel;
    }
}

static __aicore__ inline void c64_aiv_p2_load(__gm__ float* gOut, __ubuf__ float* dst, int32_t r,
                                              int64_t slab_el, int64_t batch_el, event_t ev)
{
    int32_t b = 0;
    int32_t yy = 0;
    c64_dec(r, b, yy);
    __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_el + static_cast<int64_t>(yy) * 128;
    vu::ld(32, 16, 1008, 0, base, dst);
    vu::ld(32, 16, 1008, 0, base + 32 * slab_el, dst + 4160);
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

static __aicore__ inline void c64_aiv_p2_init(
    __gm__ float* gOut, int32_t r_beg, int32_t total_y, int32_t ncores,
    int64_t slab_el, int64_t batch_el, __ubuf__ float* p2_io[2])
{
    __ubuf__ float* p2_ra = ub_f32(46080);
    __ubuf__ float* p2_ia = ub_f32(66816);
    c64_aiv_p2_load(gOut, p2_io[0], r_beg, slab_el, batch_el, EVENT_ID0);
    if (r_beg + ncores < total_y) {
        c64_aiv_p2_load(gOut, p2_io[1], r_beg + ncores, slab_el, batch_el, EVENT_ID1);
    }
    uint64_t vd0[16];
    uint64_t vd1[16];
    uint64_t vs[16];
    for (int32_t k = 0; k < 8; ++k) {
        vs[2 * k] = reinterpret_cast<uint64_t>(p2_ra + k * 8);
        vs[2 * k + 1] = reinterpret_cast<uint64_t>(p2_ia + k * 8);
        vd0[2 * k] = reinterpret_cast<uint64_t>(p2_io[0] + k * 16);
        vd0[2 * k + 1] = reinterpret_cast<uint64_t>(p2_io[0] + k * 16 + 8);
        vd1[2 * k] = reinterpret_cast<uint64_t>(p2_io[1] + k * 16);
        vd1[2 * k + 1] = reinterpret_cast<uint64_t>(p2_io[1] + k * 16 + 8);
    }
    set_va_reg_sb(VA0, vd1);
    set_va_reg_sb(VA1, vd1 + 8);
    load_va_regs(vd0, vs, true);
}

static __aicore__ inline void c64_aiv_p2_vec(
    __gm__ float* gOut, int32_t r_beg, int32_t total_y, int32_t ncores,
    int32_t bid, int32_t n_aic_p2, int64_t slab_el, int64_t batch_el,
    bool do_scl, float kNorm, bool p2_pend[2])
{
    __ubuf__ float* p2_ra = ub_f32(46080);
    __ubuf__ float* p2_ia = ub_f32(66816);
    __ubuf__ float* p2_io[2] = { ub_f32(129024), ub_f32(162304) };
    if (r_beg < total_y) { c64_aiv_p2_init(gOut, r_beg, total_y, ncores, slab_el, batch_el, p2_io); }
    int32_t ps = 0;
    for (int32_t r = r_beg; r < total_y; r += ncores) {
        const int32_t nr = r + ncores;
        const int32_t nps = ps ^ 1;
        const event_t ev = (ps != 0) ? EVENT_ID1 : EVENT_ID0;
        const event_t nev = (nps != 0) ? EVENT_ID1 : EVENT_ID0;
        const event_t ev3 = (ps != 0) ? EVENT_ID3 : EVENT_ID2;
        if (r > r_beg && nr < total_y) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, nev);
            p2_pend[nps] = false;
            c64_aiv_p2_load(gOut, p2_io[nps], nr, slab_el, batch_el, nev);
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        c64_col512(p2_ra, p2_ia, ub_f32(87552), ub_f32(108288), p2_io[ps], ub_f32(12288), 16);
        if (do_scl) {
            vu::vmk(~0ULL, 0);
            vu::ms(64, 8, 8, kNorm, p2_ra, p2_ra);
            vu::ms(64, 8, 8, kNorm, p2_ia, p2_ia);
            vu::bv();
        }
        if (ps == 0) { scatter_vnchwconv_b32(VA4, VA6, 64, 16, 8); }
        else { scatter_vnchwconv_b32(VA0, VA6, 64, 16, 8); }
        set_flag(PIPE_V, PIPE_MTE3, ev3);
        wait_flag(PIPE_V, PIPE_MTE3, ev3);
        int32_t b = 0;
        int32_t yy = 0;
        c64_dec(r, b, yy);
        vu::st(64, 16, 0, 1008, p2_io[ps], gOut + static_cast<int64_t>(b) * batch_el + static_cast<int64_t>(yy) * 128);
        if (r + 2 * ncores < total_y || bid < n_aic_p2) {
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            p2_pend[ps] = true;
        }
        ps = nps;
    }
}

static __aicore__ inline void c64_aiv_zip_init(
    __ubuf__ float* z_in[2], __ubuf__ float* z_out[2])
{
    uint64_t zs0[16];
    uint64_t zd0[16];
    uint64_t zs1[16];
    uint64_t zd1[16];
    for (int32_t k = 0; k < 8; ++k) {
        zs0[2 * k] = reinterpret_cast<uint64_t>(z_in[0] + k * 8);
        zs0[2 * k + 1] = reinterpret_cast<uint64_t>(z_in[0] + 64 + k * 8);
        zd0[2 * k] = reinterpret_cast<uint64_t>(z_out[0] + k * 16);
        zd0[2 * k + 1] = reinterpret_cast<uint64_t>(z_out[0] + k * 16 + 8);
        zs1[2 * k] = reinterpret_cast<uint64_t>(z_in[1] + k * 8);
        zs1[2 * k + 1] = reinterpret_cast<uint64_t>(z_in[1] + 64 + k * 8);
        zd1[2 * k] = reinterpret_cast<uint64_t>(z_out[1] + k * 16);
        zd1[2 * k + 1] = reinterpret_cast<uint64_t>(z_out[1] + k * 16 + 8);
    }
    vu::sy<PIPE_V, PIPE_S>(EVENT_ID0);
    load_va_regs(zd0, zs0, false);
    load_va_regs(zd1, zs1, true);
}

static __aicore__ inline void c64_aiv_zip_ld(
    __gm__ float* gOut, __ubuf__ float* dst, int32_t r, int64_t batch_el, event_t ev)
{
    int32_t b = 0;
    int32_t yy = 0;
    c64_dec(r, b, yy);
    vu::ld(64, 16, 1008, 0, gOut + static_cast<int64_t>(b) * batch_el + static_cast<int64_t>(yy) * 128, dst);
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

static __aicore__ inline void c64_aiv_p2_zip(
    __gm__ float* gOut, int32_t bid, int32_t bnum, int32_t sub,
    int32_t n_aic_p2, int64_t batch_el, bool do_scl, float kNorm, bool p2_pend[2])
{
    __ubuf__ float* z_in[2] = { ub_f32(129024), ub_f32(162304) };
    __ubuf__ float* z_out[2] = { ub_f32(46080) + 64, ub_f32(87552) + 64 };
    c64_aiv_zip_init(z_in, z_out);
    const int32_t n_k = (n_aic_p2 - 1 - bid) / bnum + 1;
    const int32_t my_n = (n_k > sub) ? ((n_k - 1 - sub) / 2 + 1) : 0;
    int32_t waited_k = 0;
    for (int32_t slot = 0; slot < 2; ++slot) {
        if (my_n >= slot + 1) {
            const int32_t target = sub + 2 * slot;
            while (waited_k <= target) { vu::wfd(CUBE_SYNC_P2ZIP); ++waited_k; }
            const event_t ev = (slot != 0) ? EVENT_ID1 : EVENT_ID0;
            if (p2_pend[slot]) { wait_flag(PIPE_MTE3, PIPE_MTE2, ev); p2_pend[slot] = false; }
            c64_aiv_zip_ld(gOut, z_in[slot], bid + target * bnum, batch_el, ev);
        } else if (p2_pend[slot]) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, (slot != 0) ? EVENT_ID1 : EVENT_ID0);
            p2_pend[slot] = false;
        }
    }
    for (int32_t j = 0; j < my_n; ++j) {
        const int32_t zs = j & 1;
        const event_t ev = (zs != 0) ? EVENT_ID1 : EVENT_ID0;
        const event_t ev3 = (zs != 0) ? EVENT_ID3 : EVENT_ID2;
        if (j >= 2) { wait_flag(PIPE_MTE3, PIPE_V, ev3); }
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (do_scl) { vu::vmk(~0ULL, 0); vu::ms(128, 8, 8, kNorm, z_in[zs], z_in[zs]); vu::bv(); }
        if (zs == 0) { scatter_vnchwconv_b32(VA0, VA2, 64, 16, 16); }
        else { scatter_vnchwconv_b32(VA4, VA6, 64, 16, 16); }
        set_flag(PIPE_V, PIPE_MTE3, ev3);
        if (j + 2 < my_n) { set_flag(PIPE_V, PIPE_MTE2, ev); }
        wait_flag(PIPE_V, PIPE_MTE3, ev3);
        int32_t bj = 0;
        int32_t yj = 0;
        c64_dec(bid + (sub + 2 * j) * bnum, bj, yj);
        vu::st(64, 16, 0, 1008, z_out[zs], gOut + static_cast<int64_t>(bj) * batch_el + static_cast<int64_t>(yj) * 128);
        if (j + 2 < my_n) {
            set_flag(PIPE_MTE3, PIPE_V, ev3);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            const int32_t kn = sub + 2 * (j + 2);
            while (waited_k <= kn) { vu::wfd(CUBE_SYNC_P2ZIP); ++waited_k; }
            c64_aiv_zip_ld(gOut, z_in[zs], bid + kn * bnum, batch_el, ev);
        }
    }
    while (waited_k < n_k) { vu::wfd(CUBE_SYNC_P2ZIP); ++waited_k; }
}

static __aicore__ inline void c64_aiv(
    __gm__ float* gIn, __gm__ float* gOut,
    int32_t nB, int32_t nx, int32_t ny, int32_t nz, uint32_t cBits, float kNorm)
{
    set_atomic_none();
    const int32_t bid = static_cast<int32_t>(get_block_idx());
    const int32_t bnum = static_cast<int32_t>(get_block_num());
    const int32_t sub = static_cast<int32_t>(get_subblockid());
    const int32_t sdim = static_cast<int32_t>(get_subblockdim());
    const int32_t cid = bid * sdim + sub;
    const int32_t ncores = bnum * sdim;
    const bool do_scl = (cBits & 16u) != 0u;
    int32_t n_aic_p1 = 0;
    int32_t n_aic_p2 = 0;
    c64_quota(nB * nx, nB * ny, bnum, n_aic_p1, n_aic_p2);
    const int64_t slab_el = static_cast<int64_t>(ny) * (static_cast<int64_t>(nz) << 1);
    const int64_t batch_el = static_cast<int64_t>(nx) * slab_el;

    c64_aiv_p1(gIn, gOut, n_aic_p1 + cid, nB * nx, ncores, slab_el);
    vu::pb<PIPE_ALL>();
    vu::xcs<PIPE_MTE3>(1 | (2 << 4) | (CUBE_SYNC_V2C << 8));
    vu::wfd(CUBE_SYNC_C2V);

    bool p2_pend[2] = { false, false };
    const int32_t r_beg = n_aic_p2 + (1 - sub) * bnum + bid;
    c64_aiv_p2_vec(gOut, r_beg, nB * ny, ncores, bid, n_aic_p2, slab_el, batch_el, do_scl, kNorm, p2_pend);
    if (bid < n_aic_p2) {
        c64_aiv_p2_zip(gOut, bid, bnum, sub, n_aic_p2, batch_el, do_scl, kNorm, p2_pend);
    }
}
#endif

}  // namespace Cube64Unit
}  // namespace ls_fft156

#endif  // FFT3D_C64_B_H

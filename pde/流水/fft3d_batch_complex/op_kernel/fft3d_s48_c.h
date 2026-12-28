/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_S48_C_H
#define FFT3D_S48_C_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace Slab48Unit {
#ifdef __DAV_C220_VEC__

static __aicore__ inline void s48_aiv_p1_twz(
    __ubuf__ float* re_a, __ubuf__ float* im_a, __ubuf__ float* re_b, __ubuf__ float* im_b)
{
    vu::ms(8, 8, 8, 1.0f, re_b, re_a);
    vu::ms(8, 8, 8, 1.0f, im_b, im_a);
    #pragma nounroll
    for (int32_t k1 = 1; k1 <= 8; ++k1) {
        const int32_t ko = k1 * 512;
        const int32_t to = (k1 - 1) * 8;
        vmul(re_a + ko, re_b + ko, ub_f32(4352) + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(re_a + ko + 64, re_b + ko + 64, ub_f32(4096) + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(im_a + ko, im_b + ko, ub_f32(4096) + to, 4, 1, 1, 0, 16, 16, 0);
        vmul(im_a + ko + 64, im_b + ko + 64, ub_f32(4352) + to, 4, 1, 1, 0, 16, 16, 0);
    }
    vmul(re_a + 9 * 512, re_b + 9 * 512, ub_f32(5888), 4, 1, 1, 0, 16, 16, 0);
    vmul(re_a + 9 * 512 + 64, re_b + 9 * 512 + 64, ub_f32(5632), 4, 1, 1, 0, 16, 16, 0);
    vmul(im_a + 9 * 512, im_b + 9 * 512, ub_f32(5632), 4, 1, 1, 0, 16, 16, 0);
    vmul(im_a + 9 * 512 + 64, im_b + 9 * 512 + 64, ub_f32(5888), 4, 1, 1, 0, 16, 16, 0);
    vu::bv();
    #pragma nounroll
    for (int32_t k1 = 1; k1 <= 8; ++k1) {
        const int32_t ko = k1 * 512;
        const int32_t to = (k1 - 1) * 8;
        vmla(re_a + ko, im_b + ko, ub_f32(5120) + to, 4, 1, 1, 0, 16, 16, 0);
        vmla(re_a + ko + 64, im_b + ko + 64, ub_f32(5376) + to, 4, 1, 1, 0, 16, 16, 0);
        vmla(im_a + ko, re_b + ko, ub_f32(4864) + to, 4, 1, 1, 0, 16, 16, 0);
        vmla(im_a + ko + 64, re_b + ko + 64, ub_f32(4608) + to, 4, 1, 1, 0, 16, 16, 0);
    }
    vmla(re_a + 9 * 512, im_b + 9 * 512, ub_f32(5696), 4, 1, 1, 0, 16, 16, 0);
    vmla(re_a + 9 * 512 + 64, im_b + 9 * 512 + 64, ub_f32(5952), 4, 1, 1, 0, 16, 16, 0);
    vmla(im_a + 9 * 512, re_b + 9 * 512, ub_f32(5920), 4, 1, 1, 0, 16, 16, 0);
    vmla(im_a + 9 * 512 + 64, re_b + 9 * 512 + 64, ub_f32(5664), 4, 1, 1, 0, 16, 16, 0);
    vu::bv();
}

static __aicore__ inline void s48_aiv_p1_twy(
    __ubuf__ float* re_a, __ubuf__ float* im_a, __ubuf__ float* re_b, __ubuf__ float* im_b)
{
    vu::ms(10, 8, 8, 1.0f, re_b, re_a);
    vu::ms(10, 8, 8, 1.0f, im_b, im_a);
    #pragma nounroll
    for (int32_t k1 = 1; k1 < 8; ++k1) {
        const int32_t ko = k1 * 640;
        const int32_t to = (k1 - 1) * 8;
        vmul(re_a + ko, re_b + ko, ub_f32(2816) + to, 5, 1, 1, 0, 16, 16, 0);
        vmul(re_a + ko + 64, re_b + ko + 64, ub_f32(2560) + to, 5, 1, 1, 0, 16, 16, 0);
        vmul(im_a + ko, im_b + ko, ub_f32(2560) + to, 5, 1, 1, 0, 16, 16, 0);
        vmul(im_a + ko + 64, im_b + ko + 64, ub_f32(2816) + to, 5, 1, 1, 0, 16, 16, 0);
    }
    vu::bv();
    #pragma nounroll
    for (int32_t k1 = 1; k1 < 8; ++k1) {
        const int32_t ko = k1 * 640;
        const int32_t to = (k1 - 1) * 8;
        vmla(re_a + ko, im_b + ko, ub_f32(3584) + to, 5, 1, 1, 0, 16, 16, 0);
        vmla(re_a + ko + 64, im_b + ko + 64, ub_f32(3840) + to, 5, 1, 1, 0, 16, 16, 0);
        vmla(im_a + ko, re_b + ko, ub_f32(3328) + to, 5, 1, 1, 0, 16, 16, 0);
        vmla(im_a + ko + 64, re_b + ko + 64, ub_f32(3072) + to, 5, 1, 1, 0, 16, 16, 0);
    }
    vu::bv();
}

static __aicore__ inline void s48_aiv_p1_y_stage(
    __ubuf__ float* re_a, __ubuf__ float* im_a,
    __ubuf__ float* re_b, __ubuf__ float* im_b, __ubuf__ float* ws)
{
    __ubuf__ float* ew = ws;
    __ubuf__ float* ow = ws + 5248;
    vadd(ew + 0 * 640, re_a + 0, re_a + 32, 10, 1, 9, 9, 8, 72, 72);
    vsub(ew + 2 * 640, re_a + 0, re_a + 32, 10, 1, 9, 9, 8, 72, 72);
    vadd(ew + 4 * 640 + 64, re_a + 16, re_a + 48, 10, 1, 9, 9, 8, 72, 72);
    vsub(ew + 6 * 640 + 64, re_a + 16, re_a + 48, 10, 1, 9, 9, 8, 72, 72);
    vadd(ow + 0 * 640, re_a + 8, re_a + 40, 10, 1, 9, 9, 8, 72, 72);
    vsub(ow + 2 * 640, re_a + 8, re_a + 40, 10, 1, 9, 9, 8, 72, 72);
    vadd(ow + 4 * 640 + 64, re_a + 24, re_a + 56, 10, 1, 9, 9, 8, 72, 72);
    vsub(ow + 6 * 640 + 64, re_a + 24, re_a + 56, 10, 1, 9, 9, 8, 72, 72);
    vadd(ew + 1 * 640, im_a + 0, im_a + 32, 10, 1, 9, 9, 8, 72, 72);
    vsub(ew + 3 * 640, im_a + 0, im_a + 32, 10, 1, 9, 9, 8, 72, 72);
    vadd(ew + 5 * 640 + 64, im_a + 16, im_a + 48, 10, 1, 9, 9, 8, 72, 72);
    vsub(ew + 7 * 640 + 64, im_a + 16, im_a + 48, 10, 1, 9, 9, 8, 72, 72);
    vadd(ow + 1 * 640, im_a + 8, im_a + 40, 10, 1, 9, 9, 8, 72, 72);
    vsub(ow + 3 * 640, im_a + 8, im_a + 40, 10, 1, 9, 9, 8, 72, 72);
    vadd(ow + 5 * 640 + 64, im_a + 24, im_a + 56, 10, 1, 9, 9, 8, 72, 72);
    vsub(ow + 7 * 640 + 64, im_a + 24, im_a + 56, 10, 1, 9, 9, 8, 72, 72);
    vu::bv();
    s48_r8_comb(re_b, im_b, re_a, im_a, ws, 640, 8);
    s48_aiv_p1_twy(re_a, im_a, re_b, im_b);
    scatter_vnchwconv_b32(VA0, VA2, 80, 1, 8);
    vu::bv();
    s48_r8_stag(re_b, im_b, ws);
    s48_r8_comb(re_a, im_a, re_b, im_b, ws, 640, 8);
}

static __aicore__ inline void s48_aiv_p1_tail(
    __gm__ float* gOut, int32_t sl_beg, int32_t total_sl,
    int32_t bid, int32_t sub, int32_t n_aic_p1, int64_t plane_f)
{
    if (sl_beg < total_sl) { vu::sy<PIPE_MTE3, PIPE_S>(EVENT_ID0); }
    if (bid < n_aic_p1) {
        vu::wfd(SLAB_SYNC_P1AIC);
        if (sub == 0) {
            __gm__ float* sl_gm = gOut + static_cast<int64_t>(bid) * plane_f;
            __ubuf__ float* re_a = ub_f32(97280);
            __ubuf__ float* im_a = ub_f32(120576);
            vu::ld(1, 640, 0, 0, sl_gm, re_a);
            vu::ld(1, 640, 0, 0, sl_gm + 5120, im_a);
            vu::sy<PIPE_MTE2, PIPE_MTE3>(EVENT_ID0);
            vu::st(40, 16, 0, 16, re_a, sl_gm);
            vu::st(40, 16, 0, 16, im_a, sl_gm + 128);
            vu::sy<PIPE_MTE3, PIPE_S>(EVENT_ID0);
        }
    }
}

static __aicore__ inline void s48_aiv_p1_loop(
    __gm__ float* gIn, __gm__ float* gOut, int32_t sl_beg, int32_t total_sl,
    int32_t ncores, int32_t bid, int32_t sub, int32_t n_aic_p1, int64_t plane_f)
{
    __ubuf__ float* ws_p1 = ub_f32(6144);
    __ubuf__ float* re_b = ub_f32(54784);
    __ubuf__ float* im_b = ub_f32(76032);
    __ubuf__ float* re_a = ub_f32(97280);
    __ubuf__ float* im_a = ub_f32(120576);
    __ubuf__ float* io_p1 = ub_f32(143872);
    for (int32_t s = sl_beg; s < total_sl; s += ncores) {
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        s48_unmix(re_a, im_a, io_p1, re_b);
        vu::bv();
        const bool reuse_io = (s > sl_beg) && (s + ncores >= total_sl);
        if (s > sl_beg && !reuse_io) { vu::wf<PIPE_MTE3, PIPE_V>(EVENT_ID2); }
        __ubuf__ float* ws = reuse_io ? io_p1 : ws_p1;
        s48_p1_r10(re_a, im_a, re_b, im_b, ws);
        s48_aiv_p1_twz(re_a, im_a, re_b, im_b);
        scatter_vnchwconv_b32(VA0, VA2, 80, 1, 8);
        vu::bv();
        if (s + ncores < total_sl) {
            vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID1);
            vu::ld(1, 1280, 0, 0, gIn + static_cast<int64_t>(s + ncores) * plane_f, io_p1);
            vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        s48_r8_stag(re_b, im_b, ws);
        s48_r8_comb(re_a, im_a, re_b, im_b, ws, 720, 9);
        s48_aiv_p1_y_stage(re_a, im_a, re_b, im_b, ws);
        const int64_t sl_off = static_cast<int64_t>(s) * plane_f;
        if (s + ncores >= total_sl) {
            vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
            vu::st(40, 16, 0, 16, re_a, gOut + sl_off);
            vu::st(40, 16, 0, 16, im_a, gOut + sl_off + 128);
        } else {
            vu::vmk(~0ULL, 0);
            vu::ms(40, 32, 16, 1.0f, re_a, ws_p1);
            vu::ms(40, 32, 16, 1.0f, re_a + 64, ws_p1 + 64);
            vu::ms(40, 32, 16, 1.0f, im_a, ws_p1 + 128);
            vu::ms(40, 32, 16, 1.0f, im_a + 64, ws_p1 + 192);
            vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
            vu::st(1, 1280, 0, 0, ws_p1, gOut + sl_off);
            if (s + 2 * ncores < total_sl) { vu::sf<PIPE_MTE3, PIPE_V>(EVENT_ID2); }
        }
    }
    s48_aiv_p1_tail(gOut, sl_beg, total_sl, bid, sub, n_aic_p1, plane_f);
}

static __aicore__ inline void s48_init_zip_va(
    __ubuf__ float* p2_rA, __ubuf__ float* p2_iA, __ubuf__ float* p2_ws, __ubuf__ float* p2_rB)
{
    uint64_t s1[16];
    uint64_t d1[16];
    uint64_t s2[16];
    uint64_t d2[16];
    for (int32_t k = 0; k < 8; ++k) {
        s1[k] = reinterpret_cast<uint64_t>(p2_rA + k * 8);
        s1[8 + k] = reinterpret_cast<uint64_t>(p2_iA + k * 8);
        const uint64_t t0 = reinterpret_cast<uint64_t>(p2_ws + k * 16);
        d1[2 * k] = t0; d1[2 * k + 1] = t0 + 32ULL;
        s2[2 * k] = t0; s2[2 * k + 1] = t0 + 32ULL;
        const uint64_t o0 = reinterpret_cast<uint64_t>(p2_rB + k * 16);
        d2[2 * k] = o0; d2[2 * k + 1] = o0 + 32ULL;
    }
    load_va_regs(d1, s1, false);
    load_va_regs(d2, s2, true);
}

static __aicore__ inline void s48_p2_load_ch(
    __gm__ float* gOut, int32_t ch, int64_t batch_f, int64_t plane_f,
    __ubuf__ float* p2_rA, __ubuf__ float* p2_iA)
{
    int32_t b = 0;
    int32_t c = 0;
    s48_dec(ch, b, c);
    __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_f + static_cast<int64_t>(c) * 256;
    const int32_t half_ub = 24 * 128 + 64;
    const int64_t half_gm = 24LL * plane_f;
    vu::ld(24, 16, 1264, 0, base, p2_rA);
    vu::ld(24, 16, 1264, 0, base + half_gm, p2_rA + half_ub);
    vu::ld(24, 16, 1264, 0, base + 128, p2_iA);
    vu::ld(24, 16, 1264, 0, base + half_gm + 128, p2_iA + half_ub);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
}

static __aicore__ inline void s48_aiv_p2_init(
    __gm__ float* gOut, int32_t ch_beg, bool need_load_tw, int64_t batch_f, int64_t plane_f)
{
    __ubuf__ float* tw_yz = ub_f32(0);
    __ubuf__ float* twX_r = ub_f32(3072);
    __ubuf__ float* twX_i = ub_f32(6656);
    __ubuf__ float* twX_ni = ub_f32(10240);
    s48_p2_load_ch(gOut, ch_beg, batch_f, plane_f, ub_f32(121344), ub_f32(146688));
    __ubuf__ float* wc = tw_yz + 512;
    __ubuf__ float* ws48 = tw_yz + 576;
    if (need_load_tw) {
        vu::ld(1, 16, 0, 0, const_cast<__gm__ float*>(k_tab_rotslab.data) + 512, wc);
        vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    }
    uint64_t vt_s[16];
    uint64_t vt_d[16];
    for (int32_t i = 0; i < 8; ++i) {
        vt_s[i] = reinterpret_cast<uint64_t>(wc);
        vt_s[8 + i] = reinterpret_cast<uint64_t>(ws48);
        vt_d[2 * i] = reinterpret_cast<uint64_t>(twX_r + i * 8);
        vt_d[2 * i + 1] = reinterpret_cast<uint64_t>(twX_i + i * 8);
    }
    load_va_regs(vt_d, vt_s, true);
    scatter_vnchwconv_b32(VA4, VA6, 7, 16, 1);
    vu::bv();
    set_vector_mask(0, (1ULL << 48) - 1ULL);
    vu::ms(7, 16, 16, 1.0f, twX_r, twX_r + 64);
    vu::ms(7, 16, 16, 1.0f, twX_i, twX_i + 64);
    vu::ms(7, 16, 16, -1.0f, twX_i, twX_ni);
    vu::ms(7, 16, 16, -1.0f, twX_i, twX_ni + 64);
    vu::bv();
    s48_init_zip_va(ub_f32(121344), ub_f32(146688), ub_f32(13824), ub_f32(63488));
}

static __aicore__ inline void s48_aiv_p2_vec(
    __gm__ float* gOut, int32_t ch_beg, int32_t total_ch, int32_t ncores,
    int32_t bid, int32_t n_aic_ch, int64_t batch_f, int64_t plane_f,
    bool do_scl, float kNorm, bool& mte3_busy)
{
    __ubuf__ float* p2_ws = ub_f32(13824);
    __ubuf__ float* p2_rB = ub_f32(63488);
    __ubuf__ float* p2_iB = ub_f32(92416);
    __ubuf__ float* p2_rA = ub_f32(121344);
    __ubuf__ float* p2_iA = ub_f32(146688);
    for (int32_t ch = ch_beg; ch < total_ch; ch += ncores) {
        int32_t b = 0;
        int32_t ci = 0;
        s48_dec(ch, b, ci);
        __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_f + static_cast<int64_t>(ci) * 256;
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        s48_p2_r8(ch > ch_beg);
        s48_p2_r6(p2_rA, p2_iA, p2_rB, p2_iB, p2_ws);
        if (do_scl) {
            vu::vmk(~0ULL, 0);
            vu::ms(96, 8, 8, kNorm, p2_rA, p2_rA);
            vu::ms(96, 8, 8, kNorm, p2_iA, p2_iA);
            vu::bv();
        }
        scatter_vnchwconv_b32(VA0, VA2, 96, 16, 8);
        vu::bv();
        scatter_vnchwconv_b32(VA4, VA6, 96, 16, 16);
        vu::sf<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        const int32_t ch_n = ch + ncores;
        if (ch_n < total_ch) {
            vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID2);
            s48_p2_load_ch(gOut, ch_n, batch_f, plane_f, p2_rA, p2_iA);
        }
        vu::wf<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(48, 32, 0, 1248, p2_rB, base);
        if (ch_n < total_ch || bid < n_aic_ch) { vu::sf<PIPE_MTE3, PIPE_V>(EVENT_ID1); mte3_busy = true; }
    }
}

static __aicore__ inline void s48_aiv_p2_zip_ld(
    __gm__ float* gOut, int32_t r, int64_t batch_f, int64_t half_off, __ubuf__ float* p2_rA, __ubuf__ float* p2_iA)
{
    int32_t b = 0;
    int32_t ci = 0;
    s48_dec(r, b, ci);
    __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_f + static_cast<int64_t>(ci) * 256 + half_off;
    vu::ld(24, 16, 1264, 0, base, p2_rA);
    vu::ld(24, 16, 1264, 0, base + 128, p2_iA);
    vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
}

static __aicore__ inline void s48_aiv_p2_zip(
    __gm__ float* gOut, int32_t bid, int32_t bnum, int32_t sub,
    int32_t n_aic_ch, bool had_aiv_p2, int64_t batch_f, int64_t plane_f,
    bool do_scl, float kNorm, bool& mte3_busy)
{
    __ubuf__ float* p2_rB = ub_f32(63488);
    __ubuf__ float* p2_rA = ub_f32(121344);
    __ubuf__ float* p2_iA = ub_f32(146688);
    if (!had_aiv_p2) { s48_init_zip_va(p2_rA, p2_iA, ub_f32(13824), p2_rB); }
    const int64_t half_off = static_cast<int64_t>(sub * 24) * plane_f;
    if (had_aiv_p2) { vu::sf<PIPE_V, PIPE_MTE2>(EVENT_ID2); }
    vu::wfd(SLAB_SYNC_P2ZIP);
    if (had_aiv_p2) { vu::wf<PIPE_V, PIPE_MTE2>(EVENT_ID2); }
    s48_aiv_p2_zip_ld(gOut, bid, batch_f, half_off, p2_rA, p2_iA);
    for (int32_t r = bid; r < n_aic_ch; r += bnum) {
        int32_t b = 0;
        int32_t ci = 0;
        s48_dec(r, b, ci);
        __gm__ float* my_base = gOut + static_cast<int64_t>(b) * batch_f + static_cast<int64_t>(ci) * 256 + half_off;
        vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        if (do_scl) {
            vu::vmk(~0ULL, 0);
            vu::ms(48, 8, 8, kNorm, p2_rA, p2_rA);
            vu::ms(48, 8, 8, kNorm, p2_iA, p2_iA);
            vu::bv();
        }
        scatter_vnchwconv_b32(VA0, VA2, 48, 16, 8);
        const int32_t r_next = r + bnum;
        if (r_next < n_aic_ch) { vu::sf<PIPE_V, PIPE_MTE2>(EVENT_ID2); }
        vu::bv();
        if (mte3_busy) { vu::wf<PIPE_MTE3, PIPE_V>(EVENT_ID1); mte3_busy = false; }
        scatter_vnchwconv_b32(VA4, VA6, 48, 16, 16);
        vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        vu::st(24, 32, 0, 1248, p2_rB, my_base);
        if (r_next < n_aic_ch) {
            vu::sf<PIPE_MTE3, PIPE_V>(EVENT_ID1);
            mte3_busy = true;
            vu::wfd(SLAB_SYNC_P2ZIP);
            vu::wf<PIPE_V, PIPE_MTE2>(EVENT_ID2);
            s48_aiv_p2_zip_ld(gOut, r_next, batch_f, half_off, p2_rA, p2_iA);
        }
    }
}

static __aicore__ inline void s48_aiv(
    __gm__ float* gIn, __gm__ float* gOut,
    int32_t nB, int32_t nx, int32_t ny, int32_t nz, uint32_t cBits, float kNorm)
{
    set_atomic_none();
    set_mask_norm();
    const int32_t bid = static_cast<int32_t>(get_block_idx());
    const int32_t bnum = static_cast<int32_t>(get_block_num());
    const int32_t sub = static_cast<int32_t>(get_subblockid());
    const int32_t cid = (bid << 1) + sub;
    const int32_t ncores = bnum << 1;
    const bool do_scl = (cBits & 16u) != 0u;
    const int32_t total_sl = nB * nx;
    const int32_t rem_sl = total_sl % ncores;
    const int32_t n_aic_p1 = (bnum >= 2 && total_sl > ncores && rem_sl > 0 && rem_sl <= bnum) ? rem_sl : 0;
    const int32_t sl_beg = n_aic_p1 + cid;
    const int64_t plane_f = static_cast<int64_t>(ny) * (static_cast<int64_t>(nz) << 1);
    const int64_t batch_f = static_cast<int64_t>(nx) * plane_f;

    if (sl_beg < total_sl) { s48_aiv_p1_init(gIn, sl_beg, plane_f); }
    s48_aiv_p1_loop(gIn, gOut, sl_beg, total_sl, ncores, bid, sub, n_aic_p1, plane_f);
    vu::pb<PIPE_ALL>();
    vu::xcs<PIPE_MTE3>(1 | (2 << 4) | (SLAB_SYNC_V2C << 8));
    vu::wfd(SLAB_SYNC_C2V);

    const int32_t total_ch = nB * 40;
    const int32_t n_aic_ch = (bnum >= 2 && total_ch > ncores) ? (total_ch >> 1) : 0;
    const int32_t ch_beg = n_aic_ch + cid;
    if (ch_beg < total_ch) { s48_aiv_p2_init(gOut, ch_beg, sl_beg >= total_sl, batch_f, plane_f); }
    bool mte3_busy = false;
    s48_aiv_p2_vec(gOut, ch_beg, total_ch, ncores, bid, n_aic_ch, batch_f, plane_f, do_scl, kNorm, mte3_busy);
    if (bid < n_aic_ch) {
        s48_aiv_p2_zip(gOut, bid, bnum, sub, n_aic_ch, ch_beg < total_ch, batch_f, plane_f, do_scl, kNorm, mte3_busy);
    }
}
#endif

}  // namespace Slab48Unit
}  // namespace ls_fft156

#endif  // FFT3D_S48_C_H

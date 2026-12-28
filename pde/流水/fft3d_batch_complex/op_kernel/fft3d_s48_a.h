/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_S48_A_H
#define FFT3D_S48_A_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace Slab48Unit {

static constexpr uint16_t SLAB_SYNC_AIC   = 1;
static constexpr uint16_t SLAB_SYNC_V2C   = 2;
static constexpr uint16_t SLAB_SYNC_C2V   = 3;
static constexpr uint16_t SLAB_SYNC_P2ZIP = 4;
static constexpr uint16_t SLAB_SYNC_P1AIC = 5;

static __aicore__ inline void s48_dec(int32_t linear_idx, int32_t& b_idx, int32_t& c_idx) {
    b_idx = linear_idx / 40;
    const int32_t rem = linear_idx - b_idx * 40;
    c_idx = (rem * 17) % 40;
}

#ifdef __DAV_C220_CUBE__
static __aicore__ inline void s48_aic_pref(
    __cbuf__ float* l1_dst, __gm__ float* gOut,
    int32_t r_idx, int32_t buf_sel, int64_t batch_f, int64_t plane_f)
{
    int32_t b = 0;
    int32_t ci = 0;
    s48_dec(r_idx, b, ci);
    __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_f + static_cast<int64_t>(ci) * 256;
    for (int32_t k = 0; k < 3; ++k) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_dst + k * 4096, base + static_cast<int64_t>(k * 16) * plane_f,
            0, 1, 16, 256, 0, static_cast<uint16_t>(plane_f), 16, 1, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, buf_sel ? EVENT_ID1 : EVENT_ID0);
}

static __aicore__ inline void s48_aic_load_wx(__cbuf__ float* l1_wx, __ca__ float* l0a) {
    for (int32_t m = 0; m < 6; ++m) {
        vu::lca<false, inc>(12, 6, 0, 0, 0, l1_wx + m * 128, l0a + m * 1536);
    }
}

static __aicore__ inline void s48_aic_p1_z(
    __gm__ float* sl_in, __gm__ float* sl_out, __cbuf__ float* l1_d,
    __cbuf__ float* l1_wz_re, __cbuf__ float* l1_wz_im, __cbuf__ float* l1_wy,
    __ca__ float* l0a, __cb__ float* l0b, __cc__ float* l0c[2])
{
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1_d, sl_in, 0, 1, 64, 160, 0, 160, 64, 1, 0);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1_wz_re, const_cast<__gm__ float*>(k_tab_mat80r.re_part), 0, 1, 80, 160, 0, 160, 80, 1, 0);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1_wz_im, const_cast<__gm__ float*>(k_tab_mat80r.im_part), 0, 1, 80, 160, 0, 160, 80, 1, 0);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1_wy, const_cast<__gm__ float*>(k_tab_mat64.w_left), 0, 1, 128, 128, 0, 128, 128, 1, 0);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);

    vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    for (int32_t m = 0; m < 4; ++m) { vu::lca<false, inc>(20, 4, 0, 0, 0, l1_d + m * 128, l0a + m * 2560); }
    vu::lcb<false, inc>(100, 1, 0, 0, 0, l1_wz_re, l0b);
    vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    vu::mm<false, false, true>(64, 160, 80, 3, l0a, l0b, l0c[0]);
    vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    copy_matrix_cc_to_gm(sl_out, l0c[0], 0, 80, 64, 160, 64, 3, NoQuant, 0, false, true);

    vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    vu::lcb<false, inc>(100, 1, 0, 0, 0, l1_wz_im, l0b);
    vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    vu::mm<false, false, true>(64, 160, 80, 3, l0a, l0b, l0c[1]);
    vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    copy_matrix_cc_to_gm(sl_out + 80, l0c[1], 0, 80, 64, 160, 64, 3, NoQuant, 0, false, true);
    vu::sf<PIPE_FIX, PIPE_MTE2>(EVENT_ID2);
}

static __aicore__ inline void s48_aic_p1_y(
    __gm__ float* sl_out, __cbuf__ float* l1_wx, __cbuf__ float* l1_d, __cbuf__ float* l1_wy,
    __ca__ float* l0a, __cb__ float* l0b, __cc__ float* l0c0, bool need_wx)
{
    vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    for (int32_t m = 0; m < 8; ++m) { vu::lca<false, inc>(16, 8, 0, 0, 0, l1_wy + m * 128, l0a + m * 2048); }
    if (need_wx) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_wx, const_cast<__gm__ float*>(k_tab_mat48l.entries), 0, 1, 96, 96, 0, 96, 96, 1, 0);
        vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    }
    vu::sy<PIPE_MTE1, PIPE_MTE2>(EVENT_ID2);
    vu::wf<PIPE_FIX, PIPE_MTE2>(EVENT_ID2);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1_d, sl_out, 0, 4, 16, 160, 2560, 160, 16, 1, 2560);
    vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    for (int32_t k = 0; k < 4; ++k) {
        load_cbuf_to_cb_transpose(l0b + k * 1280, l1_d + k * 2560, 0, 5, 1, 0, inc, 4);
        load_cbuf_to_cb_transpose(l0b + (4 + k) * 1280, l1_d + k * 2560 + 1280, 0, 5, 1, 0, inc, 4);
    }
    vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    vu::mm<false, false, true>(128, 128, 80, 3, l0a, l0b, l0c0);
    vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    copy_matrix_cc_to_gm(sl_out, l0c0, 0, 80, 64, 80, 128, 3, NoQuant, 0, false, true);
    copy_matrix_cc_to_gm(sl_out + 5120, l0c0 + 1024, 0, 80, 64, 80, 128, 3, NoQuant, 0, false, true);
    vu::xcs<PIPE_FIX>(1 | (2 << 4) | (SLAB_SYNC_P1AIC << 8));
    vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
    if (need_wx) { vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1); s48_aic_load_wx(l1_wx, l0a); }
}

static __aicore__ inline void s48_aic_p2(
    __gm__ float* gOut, __cbuf__ float* l1_b[2], __ca__ float* l0a, __cb__ float* l0b,
    __cc__ float* l0c[2], int32_t bid, int32_t bnum, int32_t n_aic_ch, int64_t batch_f, int64_t plane_f)
{
    if (bid < n_aic_ch) { s48_aic_pref(l1_b[0], gOut, bid, 0, batch_f, plane_f); }
    if (bid + bnum < n_aic_ch) { s48_aic_pref(l1_b[1], gOut, bid + bnum, 1, batch_f, plane_f); }
    int32_t step = 0;
    for (int32_t r = bid; r < n_aic_ch; r += bnum, ++step) {
        const int32_t sel = step & 1;
        const event_t ev = (sel != 0) ? EVENT_ID1 : EVENT_ID0;
        int32_t b = 0;
        int32_t ci = 0;
        s48_dec(r, b, ci);
        __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_f + static_cast<int64_t>(ci) * 256;
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        if (step >= 1) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0); }
        for (int32_t k = 0; k < 3; ++k) {
            load_cbuf_to_cb_transpose(l0b + k * 2048, l1_b[sel] + k * 4096, 0, 8, 1, 0, inc, 7);
            load_cbuf_to_cb_transpose(l0b + (3 + k) * 2048, l1_b[sel] + k * 4096 + 2048, 0, 8, 1, 0, inc, 7);
        }
        if (r + 2 * bnum < n_aic_ch) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            s48_aic_pref(l1_b[sel], gOut, r + 2 * bnum, sel, batch_f, plane_f);
        }
        vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        vu::mm<false, false, true>(96, 96, 128, 3, l0a, l0b, l0c[sel]);
        vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID0);
        copy_matrix_cc_to_gm(
            base, l0c[sel], 0, 128, 48, static_cast<uint16_t>(plane_f), 96, 3, NoQuant, 0, false, true);
        copy_matrix_cc_to_gm(
            base + 128, l0c[sel] + 768, 0, 128, 48, static_cast<uint16_t>(plane_f), 96, 3, NoQuant, 0, false, true);
        vu::xcs<PIPE_FIX>(1 | (2 << 4) | (SLAB_SYNC_P2ZIP << 8));
    }
    if (step >= 1) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0); }
}

static __aicore__ inline void s48_aic(
    __gm__ float* gIn, __gm__ float* gOut, int32_t nB, int32_t nx, int32_t ny, int32_t nz)
{
    vu::aic_init_hw();
    const int32_t bid = static_cast<int32_t>(get_block_idx());
    const int32_t bnum = static_cast<int32_t>(get_block_num());
    const int32_t nvec = bnum << 1;
    const int32_t total_sl = nB * nx;
    const int32_t rem_sl = total_sl % nvec;
    const int32_t n_aic_p1 = (bnum >= 2 && total_sl > nvec && rem_sl > 0 && rem_sl <= bnum) ? rem_sl : 0;
    const int32_t total_ch = nB * 40;
    const int32_t n_aic_ch = (bnum >= 2 && total_ch > nvec) ? (total_ch >> 1) : 0;
    const int64_t plane_f = static_cast<int64_t>(ny) * (static_cast<int64_t>(nz) << 1);
    const int64_t batch_f = static_cast<int64_t>(nx) * plane_f;

    __cbuf__ float* l1_wx = l1_f32(0);
    __cbuf__ float* l1_d = l1_f32(65536);
    __cbuf__ float* l1_wy = l1_f32(131072);
    __cbuf__ float* l1_wz_re = l1_f32(196608);
    __cbuf__ float* l1_wz_im = l1_f32(262144);
    __cbuf__ float* l1_b[2] = { l1_f32(196608), l1_f32(262144) };
    __ca__ float* l0a = reinterpret_cast<__ca__ float*>(0);
    __cb__ float* l0b = reinterpret_cast<__cb__ float*>(0);
    __cc__ float* l0c[2] = { reinterpret_cast<__cc__ float*>(0), reinterpret_cast<__cc__ float*>(65536) };

    if (bid < n_aic_p1) {
        __gm__ float* sl_in = gIn + static_cast<int64_t>(bid) * plane_f;
        __gm__ float* sl_out = gOut + static_cast<int64_t>(bid) * plane_f;
        s48_aic_p1_z(sl_in, sl_out, l1_d, l1_wz_re, l1_wz_im, l1_wy, l0a, l0b, l0c);
        s48_aic_p1_y(sl_out, l1_wx, l1_d, l1_wy, l0a, l0b, l0c[0], bid < n_aic_ch);
    } else if (bid < n_aic_ch) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_wx, const_cast<__gm__ float*>(k_tab_mat48l.entries), 0, 1, 96, 96, 0, 96, 96, 1, 0);
        vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        s48_aic_load_wx(l1_wx, l0a);
    }
    vu::wfd(SLAB_SYNC_V2C);
    vu::pb<PIPE_ALL>();
    vu::xcs<PIPE_FIX>(1 | (0 << 4) | (SLAB_SYNC_AIC << 8));
    vu::wfd(SLAB_SYNC_AIC);
    vu::xcs<PIPE_FIX>(1 | (2 << 4) | (SLAB_SYNC_C2V << 8));
    s48_aic_p2(gOut, l1_b, l0a, l0b, l0c, bid, bnum, n_aic_ch, batch_f, plane_f);
}
#endif

#ifdef __DAV_C220_VEC__
static __aicore__ __attribute__((always_inline)) inline void s48_r8_comb_s2(
    __ubuf__ float* qr, __ubuf__ float* qi, __ubuf__ float* sr, __ubuf__ float* si,
    __ubuf__ float* ws, int32_t k_step, uint8_t r_str)
{
    constexpr uint8_t reps = 10;
    __ubuf__ float* t1r = ws + 0;    __ubuf__ float* t1i = ws + 704;
    __ubuf__ float* t3r = ws + 1408; __ubuf__ float* t3i = ws + 2112;
    __ubuf__ float* u1r = ws + 2880; __ubuf__ float* u1i = ws + 3584;
    __ubuf__ float* u3r = ws + 4288; __ubuf__ float* u3i = ws + 4992;
    vu::a3(reps, r_str, 8, 8, sr + 0, sr + 4544, qr + 0 * k_step);
    vu::s3(reps, r_str, 8, 8, sr + 0, sr + 4544, qr + 4 * k_step);
    vu::a3(reps, r_str, 8, 8, sr + 640, si + 1280, qr + 2 * k_step);
    vu::s3(reps, r_str, 8, 8, sr + 640, si + 1280, qr + 6 * k_step);
    vu::a3(reps, r_str, 8, 8, si + 0, si + 4544, qi + 0 * k_step);
    vu::s3(reps, r_str, 8, 8, si + 0, si + 4544, qi + 4 * k_step);
    vu::s3(reps, r_str, 8, 8, si + 640, sr + 1280, qi + 2 * k_step);
    vu::a3(reps, r_str, 8, 8, si + 640, sr + 1280, qi + 6 * k_step);
    vu::a3(reps, 8, 8, 8, sr + 1920, si + 1920, t1r);
    vu::s3(reps, 8, 8, 8, si + 2560, sr + 2560, t3r);
    vu::s3(reps, 8, 8, 8, si + 1920, sr + 1920, t1i);
    vu::a3b(reps, 8, 8, 8, si + 2560, sr + 2560, t3i);
    float kh = K_SQ2H_156;
    vu::ms(reps, 8, 8, kh, t1r, u1r);
    vu::ms(reps, 8, 8, kh, t3r, u3r);
    vu::ms(reps, 8, 8, kh, t1i, u1i);
    vu::ms(reps, 8, 8, kh, t3i, u3i);
    vu::bv();
    vu::a3(reps, r_str, 8, 8, sr + 3200, u1r, qr + 1 * k_step);
    vu::s3(reps, r_str, 8, 8, sr + 3200, u1r, qr + 5 * k_step);
    vu::a3(reps, r_str, 8, 8, sr + 3840, u3r, qr + 3 * k_step);
    vu::s3(reps, r_str, 8, 8, sr + 3840, u3r, qr + 7 * k_step);
    vu::a3(reps, r_str, 8, 8, si + 3200, u1i, qi + 1 * k_step);
    vu::s3(reps, r_str, 8, 8, si + 3200, u1i, qi + 5 * k_step);
    vu::s3(reps, r_str, 8, 8, si + 3840, u3i, qi + 3 * k_step);
    vu::a3b(reps, r_str, 8, 8, si + 3840, u3i, qi + 7 * k_step);
}

static F156_SEC(".text.03_a159") F156_NOINL __aicore__ void s48_r8_comb(
    __ubuf__ float* qr, __ubuf__ float* qi, __ubuf__ float* sr, __ubuf__ float* si,
    __ubuf__ float* ws, int32_t k_step, uint8_t r_str)
{
    constexpr uint8_t reps = 10;
    __ubuf__ float* ew = ws;
    __ubuf__ float* ow = ws + 5248;
    vu::a3(reps, 8, 8, 8, ew + 0 * 640, ew + 4 * 640 + 64, sr + 0);
    vu::s3(reps, 8, 8, 8, ew + 0 * 640, ew + 4 * 640 + 64, sr + 640);
    vu::a3(reps, 8, 8, 8, ow + 0 * 640, ow + 4 * 640 + 64, sr + 4544);
    vu::s3(reps, 8, 8, 8, ow + 0 * 640, ow + 4 * 640 + 64, sr + 1280);
    vu::a3(reps, 8, 8, 8, ew + 2 * 640, ew + 7 * 640 + 64, sr + 3200);
    vu::s3(reps, 8, 8, 8, ew + 2 * 640, ew + 7 * 640 + 64, sr + 3840);
    vu::a3(reps, 8, 8, 8, ow + 2 * 640, ow + 7 * 640 + 64, sr + 1920);
    vu::s3(reps, 8, 8, 8, ow + 2 * 640, ow + 7 * 640 + 64, sr + 2560);
    vu::a3(reps, 8, 8, 8, ew + 1 * 640, ew + 5 * 640 + 64, si + 0);
    vu::s3(reps, 8, 8, 8, ew + 1 * 640, ew + 5 * 640 + 64, si + 640);
    vu::a3(reps, 8, 8, 8, ow + 1 * 640, ow + 5 * 640 + 64, si + 4544);
    vu::s3(reps, 8, 8, 8, ow + 1 * 640, ow + 5 * 640 + 64, si + 1280);
    vu::s3(reps, 8, 8, 8, ew + 3 * 640, ew + 6 * 640 + 64, si + 3200);
    vu::a3(reps, 8, 8, 8, ew + 3 * 640, ew + 6 * 640 + 64, si + 3840);
    vu::s3(reps, 8, 8, 8, ow + 3 * 640, ow + 6 * 640 + 64, si + 1920);
    vu::a3b(reps, 8, 8, 8, ow + 3 * 640, ow + 6 * 640 + 64, si + 2560);
    s48_r8_comb_s2(qr, qi, sr, si, ws, k_step, r_str);
}

static __aicore__ __attribute__((always_inline)) inline void s48_p2_r8_s1(
    __ubuf__ float* pr, __ubuf__ float* pi, __ubuf__ float* qr, __ubuf__ float* qi,
    __ubuf__ float* ws, bool wait_mte3)
{
    constexpr int32_t span = 768;
    constexpr uint8_t reps = 12;
    constexpr int32_t gap = 64;
    vu::vmk(~0ULL, 0);
    vu::a3(reps, 8, 8, 8, pr + 0 * span, pr + 4 * span + gap, ws + 0 * span);
    vu::s3(reps, 8, 8, 8, pr + 0 * span, pr + 4 * span + gap, ws + 2 * span);
    vu::a3(reps, 8, 8, 8, pr + 2 * span, pr + 6 * span + gap, ws + 8 * span + 64);
    vu::s3(reps, 8, 8, 8, pr + 2 * span, pr + 6 * span + gap, ws + 10 * span + 64);
    vu::a3(reps, 8, 8, 8, pr + 1 * span, pr + 5 * span + gap, ws + 4 * span);
    vu::s3(reps, 8, 8, 8, pr + 1 * span, pr + 5 * span + gap, ws + 6 * span);
    vu::a3(reps, 8, 8, 8, pr + 3 * span, pr + 7 * span + gap, ws + 12 * span + 64);
    vu::s3(reps, 8, 8, 8, pr + 3 * span, pr + 7 * span + gap, ws + 14 * span + 64);
    vu::a3(reps, 8, 8, 8, pi + 0 * span, pi + 4 * span + gap, ws + 1 * span);
    vu::s3(reps, 8, 8, 8, pi + 0 * span, pi + 4 * span + gap, ws + 3 * span);
    vu::a3(reps, 8, 8, 8, pi + 2 * span, pi + 6 * span + gap, ws + 9 * span + 64);
    vu::s3(reps, 8, 8, 8, pi + 2 * span, pi + 6 * span + gap, ws + 11 * span + 64);
    vu::a3(reps, 8, 8, 8, pi + 1 * span, pi + 5 * span + gap, ws + 5 * span);
    vu::s3(reps, 8, 8, 8, pi + 1 * span, pi + 5 * span + gap, ws + 7 * span);
    vu::a3(reps, 8, 8, 8, pi + 3 * span, pi + 7 * span + gap, ws + 13 * span + 64);
    vu::s3b(reps, 8, 8, 8, pi + 3 * span, pi + 7 * span + gap, ws + 15 * span + 64);
    if (wait_mte3) { vu::wf<PIPE_MTE3, PIPE_V>(EVENT_ID1); }
    vu::a3(reps, 8, 8, 8, ws + 0 * span, ws + 8 * span + 64, qr + 0 * span);
    vu::s3(reps, 8, 8, 8, ws + 0 * span, ws + 8 * span + 64, qr + 2 * span);
    vu::a3(reps, 8, 8, 8, ws + 4 * span, ws + 12 * span + 64, qr + 3 * span + gap);
    vu::s3(reps, 8, 8, 8, ws + 4 * span, ws + 12 * span + 64, qr + 6 * span);
    vu::a3(reps, 8, 8, 8, ws + 1 * span, ws + 9 * span + 64, qi + 0 * span);
    vu::s3(reps, 8, 8, 8, ws + 1 * span, ws + 9 * span + 64, qi + 2 * span);
    vu::a3(reps, 8, 8, 8, ws + 5 * span, ws + 13 * span + 64, qi + 3 * span + gap);
    vu::s3(reps, 8, 8, 8, ws + 5 * span, ws + 13 * span + 64, qi + 6 * span);
    vu::a3(reps, 8, 8, 8, ws + 2 * span, ws + 11 * span + 64, pr + 1 * span);
    vu::a3(reps, 8, 8, 8, ws + 2 * span, ws + 11 * span + 64, pr + 5 * span);
    vu::s3(reps, 8, 8, 8, ws + 2 * span, ws + 11 * span + 64, pr + 3 * span);
    vu::s3(reps, 8, 8, 8, ws + 2 * span, ws + 11 * span + 64, pr + 7 * span);
    vu::s3(reps, 8, 8, 8, ws + 3 * span, ws + 10 * span + 64, pi + 1 * span);
    vu::s3(reps, 8, 8, 8, ws + 3 * span, ws + 10 * span + 64, pi + 5 * span);
    vu::a3(reps, 8, 8, 8, ws + 3 * span, ws + 10 * span + 64, pi + 3 * span);
    vu::a3(reps, 8, 8, 8, ws + 3 * span, ws + 10 * span + 64, pi + 7 * span);
    vu::a3(reps, 8, 8, 8, ws + 6 * span, ws + 15 * span + 64, qr + 5 * span);
    vu::s3(reps, 8, 8, 8, ws + 6 * span, ws + 15 * span + 64, qr + 7 * span);
    vu::s3(reps, 8, 8, 8, ws + 7 * span, ws + 14 * span + 64, qi + 5 * span);
    vu::a3b(reps, 8, 8, 8, ws + 7 * span, ws + 14 * span + 64, qi + 7 * span);
}

static __aicore__ __attribute__((always_inline)) inline void s48_p2_r8_s2(
    __ubuf__ float* pr, __ubuf__ float* pi, __ubuf__ float* qr, __ubuf__ float* qi, __ubuf__ float* ws)
{
    constexpr int32_t span = 768;
    constexpr uint8_t reps = 12;
    constexpr int32_t gap = 64;
    __ubuf__ float* r1r = ws + 0 * span + 64;
    __ubuf__ float* r1i = ws + 2 * span;
    __ubuf__ float* r3r = ws + 4 * span + 64;
    __ubuf__ float* r3i = ws + 6 * span;
    vu::a3(reps, 8, 8, 8, qr + 0 * span, qr + 3 * span + gap, pr + 0 * span);
    vu::s3(reps, 8, 8, 8, qr + 0 * span, qr + 3 * span + gap, pr + 4 * span);
    vu::a3(reps, 8, 8, 8, qr + 2 * span, qi + 6 * span, pr + 2 * span);
    vu::s3(reps, 8, 8, 8, qr + 2 * span, qi + 6 * span, pr + 6 * span);
    vu::a3(reps, 8, 8, 8, qi + 0 * span, qi + 3 * span + gap, pi + 0 * span);
    vu::s3(reps, 8, 8, 8, qi + 0 * span, qi + 3 * span + gap, pi + 4 * span);
    vu::s3(reps, 8, 8, 8, qi + 2 * span, qr + 6 * span, pi + 2 * span);
    vu::a3(reps, 8, 8, 8, qi + 2 * span, qr + 6 * span, pi + 6 * span);
    vu::a3(reps, 8, 8, 8, qr + 5 * span, qi + 5 * span, r1r);
    vu::s3(reps, 8, 8, 8, qi + 7 * span, qr + 7 * span, r3r);
    vu::s3(reps, 8, 8, 8, qi + 5 * span, qr + 5 * span, r1i);
    vu::a3b(reps, 8, 8, 8, qi + 7 * span, qr + 7 * span, r3i);
    float kh = K_SQ2H_156;
    float nkh = -K_SQ2H_156;
    vu::ax(reps, 8, 8, kh, r1r, pr + 1 * span);
    vu::ax(reps, 8, 8, nkh, r1r, pr + 5 * span);
    vu::ax(reps, 8, 8, kh, r3r, pr + 3 * span);
    vu::ax(reps, 8, 8, nkh, r3r, pr + 7 * span);
    vu::ax(reps, 8, 8, kh, r1i, pi + 1 * span);
    vu::ax(reps, 8, 8, nkh, r1i, pi + 5 * span);
    vu::ax(reps, 8, 8, nkh, r3i, pi + 3 * span);
    vu::ax(reps, 8, 8, kh, r3i, pi + 7 * span);
    vu::bv();
}

#endif  // __DAV_C220_VEC__

}  // namespace Slab48Unit
}  // namespace ls_fft156

#endif  // FFT3D_S48_A_H

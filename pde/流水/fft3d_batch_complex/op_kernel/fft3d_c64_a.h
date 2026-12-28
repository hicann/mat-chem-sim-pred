/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FFT3D_C64_A_H
#define FFT3D_C64_A_H

#include "fft3d_common.h"

namespace ls_fft156 {
namespace Cube64Unit {

static constexpr uint16_t CUBE_SYNC_AIC   = 1;
static constexpr uint16_t CUBE_SYNC_P2ZIP = 2;
static constexpr uint16_t CUBE_SYNC_V2C   = 4;
static constexpr uint16_t CUBE_SYNC_C2V   = 5;

static __aicore__ inline void c64_dec(int32_t r, int32_t& b, int32_t& yy) {
    b = r >> 6;
    yy = (((r & 63) * 19) ^ ((b & 1) << 5)) & 63;
}

static __aicore__ inline void c64_quota(
    int32_t total_sl, int32_t total_y, int32_t grid, int32_t& p1_aic, int32_t& p2_aic)
{
    if (grid == 10 && total_sl == 128) {
        p1_aic = 70;
        p2_aic = 68;
    } else {
        p1_aic = (total_sl * 38) / 100;
        p2_aic = (total_y * 47) / 100;
    }
    const int32_t lim = grid * 14;
    if (p2_aic > lim) { p2_aic = lim; }
}

#ifdef __DAV_C220_CUBE__
static __aicore__ inline void c64_aic_pref(
    __cbuf__ float* l1_dst, __gm__ float* gOut,
    int32_t r_idx, int64_t slab_el, int64_t batch_el, int32_t buf_sel)
{
    int32_t b = 0;
    int32_t yy = 0;
    c64_dec(r_idx, b, yy);
    __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_el + static_cast<int64_t>(yy) * 128;
    for (int32_t k = 0; k < 4; ++k) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_dst + k * 2048, base + static_cast<int64_t>(k * 16) * slab_el,
            0, 1, 16, 128, 0, 8192, 16, 1, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, buf_sel ? EVENT_ID1 : EVENT_ID0);
}

static __aicore__ inline void c64_aic_load_l0b_tr(__cb__ float* l0b_dst, __cbuf__ float* l1_src) {
    for (int32_t k = 0; k < 4; ++k) {
        load_cbuf_to_cb_transpose(l0b_dst + k * 1024, l1_src + k * 2048, 0, 4, 1, 0, inc, 3);
        load_cbuf_to_cb_transpose(l0b_dst + (4 + k) * 1024, l1_src + k * 2048 + 1024, 0, 4, 1, 0, inc, 3);
    }
}

static __aicore__ inline void c64_aic_p1z(
    __gm__ float* gIn, __gm__ float* gOut, __cbuf__ float* l1_d[2],
    __ca__ float* l0a_d[2], __cb__ float* l0b_full, __cc__ float* l0c_d[2],
    int32_t bid, int32_t bnum, int32_t n_aic_p1, int64_t slab_el)
{
    int32_t it = 0;
    for (int32_t s = bid; s < n_aic_p1; s += bnum, ++it) {
        const event_t ev = ((it & 1) != 0) ? EVENT_ID1 : EVENT_ID0;
        const int32_t sel = it & 1;
        if (it >= 2) { wait_flag(PIPE_M, PIPE_MTE1, ev); }
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        for (int32_t m = 0; m < 4; ++m) {
            vu::lca<false, inc>(16, 4, 0, 0, 0, l1_d[sel] + m * 128, l0a_d[sel] + m * 2048);
        }
        if (s + 2 * bnum < n_aic_p1) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1_d[sel], gIn + static_cast<int64_t>(s + 2 * bnum) * slab_el, 0, 1, 64, 128, 0, 128, 64, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        }
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        vu::mm<false, false, true>(64, 128, 128, 3, l0a_d[sel], l0b_full, l0c_d[sel]);
        set_flag(PIPE_M, PIPE_MTE1, ev);
        copy_matrix_cc_to_gm(
            gOut + static_cast<int64_t>(s) * slab_el, l0c_d[sel], 0, 128, 64, 128, 64, 3, NoQuant, 0, false, true);
        if (it < 2) { set_flag(PIPE_FIX, PIPE_MTE2, ev); }
    }
    if (bid + 2 * bnum < n_aic_p1) { vu::sf<PIPE_FIX, PIPE_MTE2>(EVENT_ID2); }
    vu::sy<PIPE_MTE1, PIPE_MTE2>(EVENT_ID2);
    vu::wf<PIPE_FIX, PIPE_MTE2>(EVENT_ID0);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1_d[0], gOut + static_cast<int64_t>(bid) * slab_el, 0, 4, 16, 128, 2048, 128, 16, 1, 2048);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    if (bid + bnum < n_aic_p1) {
        vu::wf<PIPE_FIX, PIPE_MTE2>(EVENT_ID1);
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_d[1], gOut + static_cast<int64_t>(bid + bnum) * slab_el, 0, 4, 16, 128, 2048, 128, 16, 1, 2048);
        vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    }
    if (it >= 1) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0); }
    if (it >= 2) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID1); }
}

static __aicore__ inline void c64_aic_p1y(
    __gm__ float* gOut, __cbuf__ float* l1_d[2], __ca__ float* l0a_full,
    __cb__ float* l0b_d[2], __cc__ float* l0c_d[2],
    int32_t bid, int32_t bnum, int32_t n_aic_p1, int64_t slab_el)
{
    int32_t it = 0;
    for (int32_t s = bid; s < n_aic_p1; s += bnum, ++it) {
        const int32_t sel = it & 1;
        const event_t ev = (sel != 0) ? EVENT_ID1 : EVENT_ID0;
        if (it >= 2) { wait_flag(PIPE_M, PIPE_MTE1, ev); }
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        c64_aic_load_l0b_tr(l0b_d[sel], l1_d[sel]);
        if (s + 2 * bnum < n_aic_p1) {
            if (it == 0) { vu::wf<PIPE_FIX, PIPE_MTE2>(EVENT_ID2); }
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1_d[sel], gOut + static_cast<int64_t>(s + 2 * bnum) * slab_el,
                0, 4, 16, 128, 2048, 128, 16, 1, 2048);
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        }
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        vu::mm<false, false, true>(128, 128, 64, 3, l0a_full, l0b_d[sel], l0c_d[sel]);
        set_flag(PIPE_M, PIPE_MTE1, ev);
        __gm__ float* out_p = gOut + static_cast<int64_t>(s) * slab_el;
        copy_matrix_cc_to_gm(out_p, l0c_d[sel], 0, 64, 64, 128, 128, 3, NoQuant, 0, false, true);
        copy_matrix_cc_to_gm(out_p + 64, l0c_d[sel] + 1024, 0, 64, 64, 128, 128, 3, NoQuant, 0, false, true);
    }
    if (it >= 1) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0); }
    if (it >= 2) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID1); }
}

static __aicore__ inline void c64_aic_p2x(
    __gm__ float* gOut, __cbuf__ float* l1_d[2], __ca__ float* l0a_full,
    __cb__ float* l0b_d[2], __cc__ float* l0c_d[2],
    int32_t bid, int32_t bnum, int32_t n_aic_p2, int64_t slab_el, int64_t batch_el)
{
    c64_aic_pref(l1_d[0], gOut, bid, slab_el, batch_el, 0);
    if (bid + bnum < n_aic_p2) { c64_aic_pref(l1_d[1], gOut, bid + bnum, slab_el, batch_el, 1); }
    int32_t it = 0;
    for (int32_t r = bid; r < n_aic_p2; r += bnum, ++it) {
        const int32_t sel = it & 1;
        const event_t ev = (sel != 0) ? EVENT_ID1 : EVENT_ID0;
        int32_t b = 0;
        int32_t yy = 0;
        c64_dec(r, b, yy);
        __gm__ float* base = gOut + static_cast<int64_t>(b) * batch_el + static_cast<int64_t>(yy) * 128;
        if (it >= 2) { wait_flag(PIPE_M, PIPE_MTE1, ev); }
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        c64_aic_load_l0b_tr(l0b_d[sel], l1_d[sel]);
        if (r + 2 * bnum < n_aic_p2) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            c64_aic_pref(l1_d[sel], gOut, r + 2 * bnum, slab_el, batch_el, sel);
        }
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        vu::mm<false, false, true>(128, 128, 64, 3, l0a_full, l0b_d[sel], l0c_d[sel]);
        set_flag(PIPE_M, PIPE_MTE1, ev);
        copy_matrix_cc_to_gm(base, l0c_d[sel], 0, 64, 64, 8192, 128, 3, NoQuant, 0, false, true);
        copy_matrix_cc_to_gm(base + 64, l0c_d[sel] + 1024, 0, 64, 64, 8192, 128, 3, NoQuant, 0, false, true);
        vu::xcs<PIPE_FIX>(1 | (2 << 4) | (CUBE_SYNC_P2ZIP << 8));
    }
    if (it >= 1) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID0); }
    if (it >= 2) { vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID1); }
}

static __aicore__ inline void c64_aic(
    __gm__ float* gIn, __gm__ float* gOut,
    int32_t nB, int32_t nx, int32_t ny, int32_t nz)
{
    vu::aic_init_hw();
    const int32_t bid = static_cast<int32_t>(get_block_idx());
    const int32_t bnum = static_cast<int32_t>(get_block_num());
    const int32_t total_sl = nB * nx;
    int32_t n_aic_p1 = 0;
    int32_t n_aic_p2 = 0;
    c64_quota(total_sl, nB * ny, bnum, n_aic_p1, n_aic_p2);
    const int64_t slab_el = static_cast<int64_t>(ny) * (static_cast<int64_t>(nz) << 1);
    const int64_t batch_el = static_cast<int64_t>(nx) * slab_el;

    __cbuf__ float* l1_d[2] = { l1_f32(0), l1_f32(32768) };
    __cbuf__ float* l1_wy = l1_f32(65536);
    __cbuf__ float* l1_wz = l1_f32(131072);
    __ca__ float* l0a_full = reinterpret_cast<__ca__ float*>(0);
    __ca__ float* l0a_d[2] = { reinterpret_cast<__ca__ float*>(0), reinterpret_cast<__ca__ float*>(32768) };
    __cb__ float* l0b_full = reinterpret_cast<__cb__ float*>(0);
    __cb__ float* l0b_d[2] = { reinterpret_cast<__cb__ float*>(0), reinterpret_cast<__cb__ float*>(32768) };
    __cc__ float* l0c_d[2] = { reinterpret_cast<__cc__ float*>(0), reinterpret_cast<__cc__ float*>(32768) };

    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1_wz, const_cast<__gm__ float*>(k_tab_mat64.wz_perm), 0, 1, 128, 128, 0, 128, 128, 1, 0);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    if (bid < n_aic_p1) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_d[0], gIn + static_cast<int64_t>(bid) * slab_el, 0, 1, 64, 128, 0, 128, 64, 1, 0);
        vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        if (bid + bnum < n_aic_p1) {
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1_d[1], gIn + static_cast<int64_t>(bid + bnum) * slab_el, 0, 1, 64, 128, 0, 128, 64, 1, 0);
            vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
        }
    }
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1_wy, const_cast<__gm__ float*>(k_tab_mat64.w_left), 0, 1, 128, 128, 0, 128, 128, 1, 0);
    vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    vu::lcb<false, inc>(128, 1, 0, 0, 0, l1_wz, l0b_full);
    if (bid < n_aic_p1) { c64_aic_p1z(gIn, gOut, l1_d, l0a_d, l0b_full, l0c_d, bid, bnum, n_aic_p1, slab_el); }
    vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    for (int32_t m = 0; m < 8; ++m) { vu::lca<false, inc>(16, 8, 0, 0, 0, l1_wy + m * 128, l0a_full + m * 2048); }
    if (bid < n_aic_p1) { c64_aic_p1y(gOut, l1_d, l0a_full, l0b_d, l0c_d, bid, bnum, n_aic_p1, slab_el); }
    if (n_aic_p1 < total_sl) { vu::wfd(CUBE_SYNC_V2C); }
    vu::pb<PIPE_ALL>();
    vu::xcs<PIPE_FIX>(1 | (0 << 4) | (CUBE_SYNC_AIC << 8));
    vu::wfd(CUBE_SYNC_AIC);
    if (n_aic_p1 < total_sl) { vu::xcs<PIPE_FIX>(1 | (2 << 4) | (CUBE_SYNC_C2V << 8)); }
    if (bid < n_aic_p2) { c64_aic_p2x(gOut, l1_d, l0a_full, l0b_d, l0c_d, bid, bnum, n_aic_p2, slab_el, batch_el); }
}
#endif

#ifdef __DAV_C220_VEC__
static __aicore__ __attribute__((always_inline)) inline void c64_r8_diag(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* q1r, __ubuf__ float* q1i, __ubuf__ float* q3r, __ubuf__ float* q3i, int32_t step)
{
    float kh = K_SQ2H_156;
    vu::ax(8, 8, 8, kh, q1r, dst_r + 1 * step);
    vu::ax(8, 8, 8, -kh, q1r, dst_r + 5 * step);
    vu::ax(8, 8, 8, kh, q3r, dst_r + 3 * step);
    vu::ax(8, 8, 8, -kh, q3r, dst_r + 7 * step);
    vu::ax(8, 8, 8, kh, q1i, dst_i + 1 * step);
    vu::ax(8, 8, 8, -kh, q1i, dst_i + 5 * step);
    vu::ax(8, 8, 8, -kh, q3i, dst_i + 3 * step);
    vu::ax(8, 8, 8, kh, q3i, dst_i + 7 * step);
    vu::bv();
}

static __aicore__ __attribute__((always_inline)) inline void c64_col_r1_s2(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* scr_r, __ubuf__ float* scr_i, __ubuf__ float* ws)
{
    __ubuf__ float* q1r = ws + 64;
    __ubuf__ float* q1i = ws + 640;
    __ubuf__ float* q3r = ws + 1216;
    __ubuf__ float* q3i = ws + 1792;
    vu::a3(8, 8, 8, 8, scr_r + 0, scr_r + 576, dst_r + 0 * 512);
    vu::s3(8, 8, 8, 8, scr_r + 0, scr_r + 576, dst_r + 4 * 512);
    vu::a3(8, 8, 8, 8, scr_r + 2048, scr_i + 2560, dst_r + 2 * 512);
    vu::s3(8, 8, 8, 8, scr_r + 2048, scr_i + 2560, dst_r + 6 * 512);
    vu::a3(8, 8, 8, 8, scr_i + 0, scr_i + 576, dst_i + 0 * 512);
    vu::s3(8, 8, 8, 8, scr_i + 0, scr_i + 576, dst_i + 4 * 512);
    vu::s3(8, 8, 8, 8, scr_i + 2048, scr_r + 2560, dst_i + 2 * 512);
    vu::a3(8, 8, 8, 8, scr_i + 2048, scr_r + 2560, dst_i + 6 * 512);
    vu::a3(8, 8, 8, 8, scr_r + 1536, scr_i + 1536, q1r);
    vu::s3(8, 8, 8, 8, scr_i + 3584, scr_r + 3584, q3r);
    vu::s3(8, 8, 8, 8, scr_i + 1536, scr_r + 1536, q1i);
    vu::a3b(8, 8, 8, 8, scr_r + 3584, scr_i + 3584, q3i);
    c64_r8_diag(dst_r, dst_i, q1r, q1i, q3r, q3i, 512);
}

static __aicore__ inline void c64_col_r1(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* scr_r, __ubuf__ float* scr_i,
    __ubuf__ float* in_r, __ubuf__ float* in_i, __ubuf__ float* ws, uint8_t in_rs)
{
    __ubuf__ float* u0r = ws + 0;    __ubuf__ float* u0i = ws + 1024;
    __ubuf__ float* u1r = ws + 2048; __ubuf__ float* u1i = ws + 3072;
    __ubuf__ float* u2r = ws + 4160; __ubuf__ float* u2i = ws + 5184;
    __ubuf__ float* u3r = ws + 6208; __ubuf__ float* u3i = ws + 7232;
    const int32_t r16 = static_cast<int32_t>(in_rs) << 7;
    const int32_t r32 = (r16 << 1) + 64;
    const int32_t r48 = r32 + r16;
    vu::a3(16, 8, in_rs, in_rs, in_r, in_r + r32, u0r);
    vu::s3(16, 8, in_rs, in_rs, in_r, in_r + r32, u1r);
    vu::a3(16, 8, in_rs, in_rs, in_r + r16, in_r + r48, u2r);
    vu::s3(16, 8, in_rs, in_rs, in_r + r16, in_r + r48, u3r);
    vu::a3(16, 8, in_rs, in_rs, in_i, in_i + r32, u0i);
    vu::s3(16, 8, in_rs, in_rs, in_i, in_i + r32, u1i);
    vu::a3(16, 8, in_rs, in_rs, in_i + r16, in_i + r48, u2i);
    vu::s3b(16, 8, in_rs, in_rs, in_i + r16, in_i + r48, u3i);

    vu::a3(8, 8, 8, 8, u0r, u2r, scr_r + 0);
    vu::a3(8, 8, 8, 8, u0r + 512, u2r + 512, scr_r + 576);
    vu::s3(16, 8, 8, 8, u0r, u2r, scr_r + 2048);
    vu::a3(8, 8, 8, 8, u0i, u2i, scr_i + 0);
    vu::a3(8, 8, 8, 8, u0i + 512, u2i + 512, scr_i + 576);
    vu::s3(16, 8, 8, 8, u0i, u2i, scr_i + 2048);
    vu::a3(8, 8, 8, 8, u1r, u3i, dst_r + 1 * 512);
    vu::a3(8, 8, 8, 8, u1r, u3i, dst_r + 5 * 512);
    vu::s3(8, 8, 8, 8, u1r, u3i, dst_r + 3 * 512);
    vu::s3(8, 8, 8, 8, u1r, u3i, dst_r + 7 * 512);
    vu::s3(8, 8, 8, 8, u1i, u3r, dst_i + 1 * 512);
    vu::s3(8, 8, 8, 8, u1i, u3r, dst_i + 5 * 512);
    vu::a3(8, 8, 8, 8, u1i, u3r, dst_i + 3 * 512);
    vu::a3(8, 8, 8, 8, u1i, u3r, dst_i + 7 * 512);
    vu::a3(8, 8, 8, 8, u1r + 512, u3i + 512, scr_r + 1536);
    vu::s3(8, 8, 8, 8, u1r + 512, u3i + 512, scr_r + 3584);
    vu::s3(8, 8, 8, 8, u1i + 512, u3r + 512, scr_i + 1536);
    vu::a3b(8, 8, 8, 8, u1i + 512, u3r + 512, scr_i + 3584);
    c64_col_r1_s2(dst_r, dst_i, scr_r, scr_i, ws);
}

static __aicore__ inline void c64_col_tw(
    __ubuf__ float* scr_r, __ubuf__ float* scr_i,
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* twc, __ubuf__ float* tws, __ubuf__ float* twns)
{
    vu::ms(4, 8, 8, 1.0f, dst_r + 0, scr_r + 0);
    vu::ms(4, 8, 8, 1.0f, dst_r + 256, scr_r + 320);
    vu::ms(7, 80, 64, 1.0f, dst_r + 512, scr_r + 640);
    vu::ms(4, 8, 8, 1.0f, dst_i + 0, scr_i + 0);
    vu::ms(4, 8, 8, 1.0f, dst_i + 256, scr_i + 320);
    vu::ms(7, 80, 64, 1.0f, dst_i + 512, scr_i + 640);

    vmul(scr_r + 960, dst_r + 768, twc + 96, 7, 1, 1, 0, 80, 64, 16);
    vmul(scr_i + 960, dst_i + 768, twc + 32, 7, 1, 1, 0, 80, 64, 16);
    #pragma unroll
    for (int32_t r = 1; r < 4; ++r) {
        const int32_t bgr = (r & 1) ? 0 : 64;
        const int32_t bgi = bgr ^ 64;
        vmul(scr_r + 640 + r * 64, dst_r + 512 + r * 64, twc + bgr + r * 8, 7, 1, 1, 0, 80, 64, 16);
        vmul(scr_r + 960 + r * 64, dst_r + 768 + r * 64, twc + bgr + 32 + r * 8, 7, 1, 1, 0, 80, 64, 16);
        vmul(scr_i + 640 + r * 64, dst_i + 512 + r * 64, twc + bgi + r * 8, 7, 1, 1, 0, 80, 64, 16);
        vmul(scr_i + 960 + r * 64, dst_i + 768 + r * 64, twc + bgi + 32 + r * 8, 7, 1, 1, 0, 80, 64, 16);
    }
    vu::bv();
    vmla(scr_r + 960, dst_i + 768, twns + 32, 7, 1, 1, 0, 80, 64, 16);
    vmla(scr_i + 960, dst_r + 768, tws + 96, 7, 1, 1, 0, 80, 64, 16);
    #pragma unroll
    for (int32_t r = 1; r < 4; ++r) {
        const int32_t bgr = (r & 1) ? 0 : 64;
        const int32_t bgi = bgr ^ 64;
        vmla(scr_r + 640 + r * 64, dst_i + 512 + r * 64, twns + bgi + r * 8, 7, 1, 1, 0, 80, 64, 16);
        vmla(scr_r + 960 + r * 64, dst_i + 768 + r * 64, twns + bgi + 32 + r * 8, 7, 1, 1, 0, 80, 64, 16);
        vmla(scr_i + 640 + r * 64, dst_r + 512 + r * 64, tws + bgr + r * 8, 7, 1, 1, 0, 80, 64, 16);
        vmla(scr_i + 960 + r * 64, dst_r + 768 + r * 64, tws + bgr + 32 + r * 8, 7, 1, 1, 0, 80, 64, 16);
    }
    vu::bv();
}

static __aicore__ __attribute__((always_inline)) inline void c64_r8_s2_s3(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* sr, __ubuf__ float* si, __ubuf__ float* ws, int32_t step)
{
    __ubuf__ float* ev = ws;
    __ubuf__ float* od = ws + 4224;
    vu::a3(8, 8, 8, 8, ev + 0 * 512, ev + 4 * 512 + 64, sr + 0);
    vu::s3(8, 8, 8, 8, ev + 0 * 512, ev + 4 * 512 + 64, sr + 1280);
    vu::a3(8, 8, 8, 8, od + 0 * 512, od + 4 * 512 + 64, sr + 576);
    vu::s3(8, 8, 8, 8, od + 0 * 512, od + 4 * 512 + 64, sr + 1792);
    vu::a3(8, 8, 8, 8, ev + 1 * 512, ev + 5 * 512 + 64, si + 0);
    vu::s3(8, 8, 8, 8, ev + 1 * 512, ev + 5 * 512 + 64, si + 1280);
    vu::a3(8, 8, 8, 8, od + 1 * 512, od + 5 * 512 + 64, si + 576);
    vu::s3(8, 8, 8, 8, od + 1 * 512, od + 5 * 512 + 64, si + 1792);
    vu::a3(8, 8, 8, 8, ev + 2 * 512, ev + 7 * 512 + 64, dst_r + 1 * step);
    vu::a3(8, 8, 8, 8, ev + 2 * 512, ev + 7 * 512 + 64, dst_r + 5 * step);
    vu::s3(8, 8, 8, 8, ev + 2 * 512, ev + 7 * 512 + 64, dst_r + 3 * step);
    vu::s3(8, 8, 8, 8, ev + 2 * 512, ev + 7 * 512 + 64, dst_r + 7 * step);
    vu::s3(8, 8, 8, 8, ev + 3 * 512, ev + 6 * 512 + 64, dst_i + 1 * step);
    vu::s3(8, 8, 8, 8, ev + 3 * 512, ev + 6 * 512 + 64, dst_i + 5 * step);
    vu::a3(8, 8, 8, 8, ev + 3 * 512, ev + 6 * 512 + 64, dst_i + 3 * step);
    vu::a3(8, 8, 8, 8, ev + 3 * 512, ev + 6 * 512 + 64, dst_i + 7 * step);
    vu::a3(8, 8, 8, 8, od + 2 * 512, od + 7 * 512 + 64, sr + 2304);
    vu::s3(8, 8, 8, 8, od + 2 * 512, od + 7 * 512 + 64, sr + 2816);
    vu::s3(8, 8, 8, 8, od + 3 * 512, od + 6 * 512 + 64, si + 2304);
    vu::a3b(8, 8, 8, 8, od + 3 * 512, od + 6 * 512 + 64, si + 2816);
}

static __aicore__ __attribute__((always_inline)) inline void c64_r8_finish(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* sr, __ubuf__ float* si, __ubuf__ float* ws, int32_t step)
{
    __ubuf__ float* q1r = ws + 64;
    __ubuf__ float* q1i = ws + 640;
    __ubuf__ float* q3r = ws + 1216;
    __ubuf__ float* q3i = ws + 1792;
    vu::a3(8, 8, 8, 8, sr + 0, sr + 576, dst_r + 0 * step);
    vu::s3(8, 8, 8, 8, sr + 0, sr + 576, dst_r + 4 * step);
    vu::a3(8, 8, 8, 8, sr + 1280, si + 1792, dst_r + 2 * step);
    vu::s3(8, 8, 8, 8, sr + 1280, si + 1792, dst_r + 6 * step);
    vu::a3(8, 8, 8, 8, si + 0, si + 576, dst_i + 0 * step);
    vu::s3(8, 8, 8, 8, si + 0, si + 576, dst_i + 4 * step);
    vu::s3(8, 8, 8, 8, si + 1280, sr + 1792, dst_i + 2 * step);
    vu::a3(8, 8, 8, 8, si + 1280, sr + 1792, dst_i + 6 * step);
    vu::a3(8, 8, 8, 8, sr + 2304, si + 2304, q1r);
    vu::s3(8, 8, 8, 8, si + 2816, sr + 2816, q3r);
    vu::s3(8, 8, 8, 8, si + 2304, sr + 2304, q1i);
    vu::a3b(8, 8, 8, 8, sr + 2816, si + 2816, q3i);
    c64_r8_diag(dst_r, dst_i, q1r, q1i, q3r, q3i, step);
}

static __aicore__ inline void c64_col_r2(
    __ubuf__ float* dst_r, __ubuf__ float* dst_i,
    __ubuf__ float* scr_r, __ubuf__ float* scr_i, __ubuf__ float* ws)
{
    __ubuf__ float* ev = ws;
    __ubuf__ float* od = ws + 4224;
    vu::a3(8, 8, 80, 80, scr_r + 0, scr_r + 320, ev + 0 * 512);
    vu::s3(8, 8, 80, 80, scr_r + 0, scr_r + 320, ev + 2 * 512);
    vu::a3(8, 8, 80, 80, scr_r + 128, scr_r + 448, ev + 4 * 512 + 64);
    vu::s3(8, 8, 80, 80, scr_r + 128, scr_r + 448, ev + 6 * 512 + 64);
    vu::a3(8, 8, 80, 80, scr_r + 64, scr_r + 384, od + 0 * 512);
    vu::s3(8, 8, 80, 80, scr_r + 64, scr_r + 384, od + 2 * 512);
    vu::a3(8, 8, 80, 80, scr_r + 192, scr_r + 512, od + 4 * 512 + 64);
    vu::s3(8, 8, 80, 80, scr_r + 192, scr_r + 512, od + 6 * 512 + 64);
    vu::a3(8, 8, 80, 80, scr_i + 0, scr_i + 320, ev + 1 * 512);
    vu::s3(8, 8, 80, 80, scr_i + 0, scr_i + 320, ev + 3 * 512);
    vu::a3(8, 8, 80, 80, scr_i + 128, scr_i + 448, ev + 5 * 512 + 64);
    vu::s3(8, 8, 80, 80, scr_i + 128, scr_i + 448, ev + 7 * 512 + 64);
    vu::a3(8, 8, 80, 80, scr_i + 64, scr_i + 384, od + 1 * 512);
    vu::s3(8, 8, 80, 80, scr_i + 64, scr_i + 384, od + 3 * 512);
    vu::a3(8, 8, 80, 80, scr_i + 192, scr_i + 512, od + 5 * 512 + 64);
    vu::s3b(8, 8, 80, 80, scr_i + 192, scr_i + 512, od + 7 * 512 + 64);
    c64_r8_s2_s3(dst_r, dst_i, scr_r, scr_i, ws, 512);
    c64_r8_finish(dst_r, dst_i, scr_r, scr_i, ws, 512);
}

#endif  // __DAV_C220_VEC__

}  // namespace Cube64Unit
}  // namespace ls_fft156

#endif  // FFT3D_C64_A_H

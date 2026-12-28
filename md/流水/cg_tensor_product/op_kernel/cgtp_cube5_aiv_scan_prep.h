/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIV_SCAN_PREP_H_
#define CGTP_CUBE5_AIV_SCAN_PREP_H_

#include "cgtp_scalar_scan.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

static __aicore__ __attribute__((always_inline)) inline void aiv_drain_one_tile(
    const GemmDesc& d, ScanCtx& ctx, int64_t tile_start, int32_t sb_id, int64_t pt)
{
    const int32_t f_id = static_cast<int32_t>(pt % 3);
    const int32_t r_id = static_cast<int32_t>(pt & 3);
    const float th = ctx.tile_max_th[r_id];
    const int64_t rbase = (tile_start + pt) * CubeWsMap::kTileRows + static_cast<int64_t>(sb_id) * 128;
    const int32_t nrows = (rbase < d.BN) ? static_cast<int32_t>((d.BN - rbase < 128) ? (d.BN - rbase) : 128) : 0;
    CrossCoreWaitFlag(4 + f_id);
    if (nrows > 0 && th > 0.0f) {
        scan_output_tile_sync(d, ctx, rbase, nrows, r_id, th);
    }
}

struct Phase3State {
    __ubuf__ float*    a_raw[2];
    __ubuf__ float*    b_raw[2];
    __ubuf__ float*    a_t;
    __ubuf__ float*    b_t;
    __ubuf__ float*    ab_f32;
    __ubuf__ float*    ab_res;
    __ubuf__ half*     a_hi[2];
    __ubuf__ half*     a_lo[2];
    __ubuf__ float*    nrm_a;
    __ubuf__ float*    nrm_b;
    __ubuf__ float*    th_mx_ub;
    __ubuf__ float*    sq_a;
    __ubuf__ float*    sq_b;
    __ubuf__ float*    w_norm_ub;
    __ubuf__ float*    rn[4];
    __ubuf__ uint64_t* cmp;
    __ubuf__ float*    ybuf;
    __ubuf__ float*    bf32;
    __ubuf__ uint64_t* wbits;
    __ubuf__ int32_t*  crows;
    __ubuf__ int16_t*  ccols;
    float    sa;
    float    sb;
    float    max_wnorm;
    float    alpha_scale;
    float    th[4];
    float    tail_zero_th;
    uint32_t b_w1;
    uint32_t b_w2;
    uint32_t recip;
    uint16_t blks_k16;
    uint8_t  rep_k2;
    int64_t  sb_gm_off;
    int64_t  tile_start;
    int64_t  tail_zero_pt;
    int32_t  sb_id;
    int32_t  th_slot;
    int32_t  ncand;
    bool     use_sq;
    bool     small_w;
    bool     th_pending;
};

static __aicore__ __attribute__((always_inline)) inline void p3_bind_ub_ptrs(
    int32_t width, Phase3State& p3)
{
    p3.a_raw[0]  = ub_ptr<float>(0ULL);
    p3.a_raw[1]  = ub_ptr<float>(4096ULL);
    p3.b_raw[0]  = ub_ptr<float>(8192ULL);
    p3.b_raw[1]  = ub_ptr<float>(12288ULL);
    p3.a_t       = ub_ptr<float>(16384ULL);
    p3.b_t       = ub_ptr<float>(20736ULL);
    p3.ab_f32    = ub_ptr<float>(24832ULL);
    p3.ab_res    = ub_ptr<float>(57664ULL);
    p3.a_hi[0]   = ub_ptr<half>(90496ULL);
    p3.a_hi[1]   = ub_ptr<half>(106944ULL);
    p3.a_lo[0]   = ub_ptr<half>(123392ULL);
    p3.a_lo[1]   = ub_ptr<half>(139840ULL);
    p3.nrm_a     = ub_ptr<float>(157952ULL);
    p3.nrm_b     = ub_ptr<float>(158976ULL);
    p3.th_mx_ub  = ub_ptr<float>(161024ULL);
    p3.w_norm_ub = ub_ptr<float>(161280ULL);
    p3.sq_a      = ub_ptr<float>(178944ULL);
    p3.sq_b      = ub_ptr<float>(183040ULL);
    p3.rn[0]     = ub_ptr<float>(156416ULL);
    p3.rn[1]     = ub_ptr<float>(156928ULL);
    p3.rn[2]     = ub_ptr<float>(157440ULL);
    p3.rn[3]     = ub_ptr<float>(158464ULL);
    p3.small_w   = (width <= 32);
    p3.cmp       = ub_ptr<uint64_t>(160000ULL);
    p3.ybuf      = p3.small_w ? ub_ptr<float>(161792ULL) : p3.ab_f32;
    p3.bf32      = ub_ptr<float>(178176ULL);
    p3.wbits     = ub_ptr<uint64_t>(178688ULL);
    p3.crows     = ub_ptr<int32_t>(189440ULL);
    p3.ccols     = ub_ptr<int16_t>(194048ULL);
}

static __aicore__ __attribute__((always_inline)) inline void p3_bind_bufs(
    const GemmDesc& d, int32_t K16, int32_t sb_id, int64_t tile_start,
    float sa, float sb, bool use_sq, float max_wnorm, ScanCtx& ctx, Phase3State& p3)
{
    p3_bind_ub_ptrs(d.width, p3);
    p3.sa = sa; p3.sb = sb; p3.use_sq = use_sq; p3.max_wnorm = max_wnorm;
    p3.tile_start = tile_start; p3.sb_id = sb_id;
    p3.b_w1 = static_cast<uint32_t>(d.w1) * 4u;
    p3.b_w2 = static_cast<uint32_t>(d.w2) * 4u;
    p3.rep_k2 = static_cast<uint8_t>(d.K * 2);
    p3.blks_k16 = static_cast<uint16_t>((K16 * 128) >> 4);
    p3.sb_gm_off = static_cast<int64_t>(sb_id) * K16 * 128;
    p3.recip = ceil_div_u32(65536u, static_cast<uint32_t>(d.width));
    const float base_alpha = use_sq ? (3.35e-5f * 3.35e-5f) : 3.35e-5f;
    const float inv_ab = safe_inv_prod_f32(sa, sb);
    p3.alpha_scale = base_alpha * (use_sq ? (inv_ab * inv_ab) : inv_ab);
    p3.th_pending = false; p3.th_slot = 0; p3.ncand = 0; p3.tail_zero_pt = -1; p3.tail_zero_th = 0.0f;
    for (int32_t i = 0; i < 4; ++i) { p3.th[i] = 0.0f; ctx.row_norm[i] = p3.rn[i]; ctx.tile_max_th[i] = 0.0f; }
    ctx.small_w = p3.small_w; ctx.use_sq = use_sq; ctx.recip_width = p3.recip;
    ctx.cmp_bits = p3.cmp; ctx.y_buf = p3.ybuf; ctx.bit_f32 = p3.bf32; ctx.word_bits = p3.wbits;
    ctx.w_norm = p3.w_norm_ub; ctx.cand_rows = p3.crows; ctx.cand_cols = p3.ccols; ctx.n_cand = 0;
}

static __aicore__ __attribute__((always_inline)) inline void p3_prefetch_tile_ab(
    const GemmDesc& d, const Phase3State& p3, int64_t tile_idx, int32_t slot)
{
    const int64_t r0 = (p3.tile_start + tile_idx) * CubeWsMap::kTileRows + static_cast<int64_t>(p3.sb_id) * 128;
    const int32_t n = (r0 < d.BN) ? static_cast<int32_t>((d.BN - r0 < 128) ? (d.BN - r0) : 128) : 0;
    if (n > 0) {
        const event_t ev = static_cast<event_t>(slot);
        wait_flag(PIPE_V, PIPE_MTE2, ev);
        copy_gm_to_ubuf_align_b32(p3.a_raw[slot], const_cast<__gm__ float*>(d.a + r0 * d.w1),
                                  0, static_cast<uint16_t>(n), p3.b_w1, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(p3.b_raw[slot], const_cast<__gm__ float*>(d.b + r0 * d.w2),
                                  0, static_cast<uint16_t>(n), p3.b_w2, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
    }
}

static __aicore__ __attribute__((always_inline)) inline void p3_init_ub_and_va(
    const GemmDesc& d, int32_t K16, const Phase3State& p3)
{
    clear_ub_f32(p3.a_raw[0], 1024);
    clear_ub_f32(p3.a_raw[1], 1024);
    clear_ub_f32(p3.b_raw[0], 1024);
    clear_ub_f32(p3.b_raw[1], 1024);
    clear_ub_f32(ub_ptr<float>(p3.cmp), 256);
    clear_ub_f32(p3.sq_a, 2048);
    if (d.K < K16) {
        const uint8_t pad_rep = static_cast<uint8_t>(K16 - d.K);
        half hz = static_cast<half>(0);
        vec_fill(p3.a_hi[0] + d.K * 128, hz, pad_rep);
        vec_fill(p3.a_hi[1] + d.K * 128, hz, pad_rep);
        vec_fill(p3.a_lo[0] + d.K * 128, hz, pad_rep);
        vec_fill(p3.a_lo[1] + d.K * 128, hz, pad_rep);
    }
    vec_fence();

    uint64_t va_dst[16], va_s0[16], va_s1[16];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        va_s0[i]          = reinterpret_cast<uint64_t>(p3.a_raw[0] + i * 8);
        va_s0[i + 8]      = reinterpret_cast<uint64_t>(p3.b_raw[0] + i * 8);
        va_s1[i]          = reinterpret_cast<uint64_t>(p3.a_raw[1] + i * 8);
        va_s1[i + 8]      = reinterpret_cast<uint64_t>(p3.b_raw[1] + i * 8);
        va_dst[2 * i]     = reinterpret_cast<uint64_t>(p3.a_t + i * 128);
        va_dst[2 * i + 1] = reinterpret_cast<uint64_t>(p3.b_t + i * 128);
    }
    set_va_reg_sb(VA0, va_dst);
    set_va_reg_sb(VA1, va_dst + 8);
    set_va_reg_sb(VA2, va_s0);
    set_va_reg_sb(VA3, va_s0 + 8);
    set_va_reg_sb(VA4, va_s1);
    set_va_reg_sb(VA5, va_s1 + 8);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    p3_prefetch_tile_ab(d, p3, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void p3_transpose_and_outer_ab(
    const GemmDesc& d, const Phase3State& p3, int32_t s)
{
    const event_t es = static_cast<event_t>(s);
    wait_flag(PIPE_MTE2, PIPE_V, es);
    if (s == 0) scatter_vnchwconv_b32(VA0, VA2, 16, 1, 8);
    else        scatter_vnchwconv_b32(VA0, VA4, 16, 1, 8);
    set_flag(PIPE_V, PIPE_MTE2, es);
    vec_fence();

    if (p3.sa != 1.0f || p3.sb != 1.0f) {
        if (p3.sa != 1.0f) vec_muls(p3.a_t, p3.a_t, p3.sa, static_cast<uint8_t>(d.w1 * 2));
        if (p3.sb != 1.0f) vec_muls(p3.b_t, p3.b_t, p3.sb, static_cast<uint8_t>(d.w2 * 2));
        vec_fence();
    }
    vec_mul(p3.sq_a, p3.a_t, p3.a_t, static_cast<uint8_t>(d.w1 * 2));
    vec_mul(p3.sq_b, p3.b_t, p3.b_t, static_cast<uint8_t>(d.w2 * 2));
    const uint8_t rw2 = static_cast<uint8_t>(d.w2);
    for (int32_t m1 = 0; m1 < d.w1; ++m1) {
        const int32_t dst_off = m1 * d.w2 * 128;
        const int32_t a_off = m1 * 128;
        vmul(p3.ab_f32 + dst_off,      p3.a_t + a_off,      p3.b_t,      rw2, 1, 1, 1, 16, 0, 16);
        vmul(p3.ab_f32 + dst_off + 64, p3.a_t + a_off + 64, p3.b_t + 64, rw2, 1, 1, 1, 16, 0, 16);
    }
}

static __aicore__ __attribute__((always_inline)) inline void p3_mask_tail_rows(
    __ubuf__ float* rn_buf, int32_t my_n)
{
    if (my_n >= 64) {
        set_vector_mask(0ULL, ~((1ULL << (my_n - 64)) - 1ULL));
        vec_fill(rn_buf + 64, 0.0f, 1);
        set_vector_mask(-1ULL, -1ULL);
    } else {
        set_vector_mask(0ULL, ~((1ULL << my_n) - 1ULL));
        vec_fill(rn_buf, 0.0f, 1);
        set_vector_mask(-1ULL, -1ULL);
        vec_fill(rn_buf + 64, 0.0f, 1);
    }
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void p3_compute_tile_threshold(
    const Phase3State& p3, int32_t r3, int32_t my_n)
{
    vec_fence();
    if (!p3.use_sq) {
        vec_sqrt(p3.nrm_a, p3.nrm_a, 2);
        vec_fence();
    }
    vec_muls(p3.rn[r3], p3.nrm_a, p3.alpha_scale, 2);
    vec_fence();
    if (my_n < 128) {
        p3_mask_tail_rows(p3.rn[r3], my_n);
    }
    vec_max(p3.nrm_a, p3.rn[r3], p3.rn[r3] + 64, 1);
    vec_fence();
    vec_max_val(p3.th_mx_ub + r3 * 8, p3.nrm_a);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIV_SCAN_PREP_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIV_SCAN_H_
#define CGTP_CUBE5_AIV_SCAN_H_

#include "cgtp_cube5_aiv_scan_prep.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

static __aicore__ __attribute__((always_inline)) inline void p3_store_ab_to_gm(
    const CubeSlotPtrs& sp, const Phase3State& p3, int64_t ti, int32_t s, uint16_t gm_blks)
{
    const event_t es = static_cast<event_t>(s);
    if (ti >= 2) CrossCoreWaitFlag(2 + s);
    wait_flag(PIPE_V, PIPE_MTE3, es);
    copy_ubuf_to_gm(sp.a_hi[s] + p3.sb_gm_off, p3.a_hi[s], 0, 1, gm_blks, 0, 0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(sp.a_lo[s] + p3.sb_gm_off, p3.a_lo[s], 0, 1, gm_blks, 0, 0);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(s);
    set_flag(PIPE_MTE3, PIPE_V, es);
}

template <bool SmallW>
static __aicore__ __attribute__((always_inline)) inline void p3_quantize_and_store_ab(
    const GemmDesc& d, const CubeSlotPtrs& sp, const Phase3State& p3,
    int64_t ti, int32_t s, bool ov_active, int32_t ov_nw, float ov_th)
{
    const event_t es = static_cast<event_t>(s);
    const bool ov_small = SmallW && ov_active;
    const bool ov_word = ov_small && (ov_nw <= 64);
    if (ov_small) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        const uint8_t nr = static_cast<uint8_t>(ov_nw);
        if (p3.use_sq) vec_mul(p3.ybuf, p3.ybuf, p3.ybuf, nr);
        else           vec_abs(p3.ybuf, p3.ybuf, nr);
    }
    vec_fence();

    const uint16_t gm_blks = (ti < 2) ? p3.blks_k16 : static_cast<uint16_t>(d.K * 8);
    wait_flag(PIPE_MTE3, PIPE_V, es);
    vec_f32_to_f16(p3.a_hi[s], p3.ab_f32, p3.rep_k2);
    set_flag(PIPE_V, PIPE_MTE3, es);
    vec_add(p3.sq_a, p3.sq_a, p3.sq_a + 4 * 128, 8);
    vec_add(p3.sq_b, p3.sq_b, p3.sq_b + 4 * 128, 8);
    if (ov_small) vec_cmp_lt(ub_ptr<uint8_t>(p3.cmp), p3.ybuf, ov_th, static_cast<uint8_t>(ov_nw));
    vec_fence();

    vec_f16_to_f32(p3.ab_res, p3.a_hi[s], p3.rep_k2);
    vec_add(p3.sq_a, p3.sq_a, p3.sq_a + 2 * 128, 4);
    vec_add(p3.sq_b, p3.sq_b, p3.sq_b + 2 * 128, 4);
    if (ov_word) vec_i2f(p3.bf32, ub_ptr<int32_t>(p3.cmp), 2);
    vec_fence();

    vec_sub(p3.ab_res, p3.ab_f32, p3.ab_res, p3.rep_k2);
    vec_add(p3.nrm_a, p3.sq_a, p3.sq_a + 128, 2);
    vec_add(p3.nrm_b, p3.sq_b, p3.sq_b + 128, 2);
    if (ov_word) vec_abs(p3.bf32, p3.bf32, 2);
    vec_fence();

    vec_f32_to_f16(p3.a_lo[s], p3.ab_res, p3.rep_k2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    vec_mul(p3.nrm_a, p3.nrm_a, p3.nrm_b, 2);
    if (ov_word) vec_cmp_gt(ub_ptr<uint8_t>(p3.wbits), p3.bf32, 0.0f, 2);
    if (ov_small) set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    p3_store_ab_to_gm(sp, p3, ti, s, gm_blks);
}

static __aicore__ __attribute__((always_inline)) inline void p3_decode_ov_word(
    Phase3State& p3, int32_t w, int32_t ov_ne, int64_t ov_r0, const __ubuf__ float* r_norm, int32_t width)
{
    uint64_t bits = p3.cmp[w];
    const int32_t base_idx = w << 6;
    while (bits != 0ULL) {
        const int32_t b_pos = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        const int32_t idx = base_idx + b_pos;
        if (idx >= ov_ne) break;
        const int32_t r = static_cast<int32_t>((static_cast<uint32_t>(idx) * p3.recip) >> 16);
        const int32_t o = idx - r * width;
        if (p3.ybuf[idx] < r_norm[r] * p3.w_norm_ub[o]) {
            if (p3.ncand < ScanCtx::kMaxCands) {
                p3.crows[p3.ncand] = static_cast<int32_t>(ov_r0 + r);
                p3.ccols[p3.ncand] = static_cast<int16_t>(o);
            }
            ++p3.ncand;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void p3_decode_ov_candidates(
    const GemmDesc& d, Phase3State& p3, int64_t ov_r0, int32_t ov_ne, int32_t ov_nw, int32_t ov_r3)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if (ov_nw > 64) return;
    const uint64_t sb0 = p3.wbits[0];
    const uint64_t sb1 = p3.wbits[1];
    if ((sb0 | sb1) == 0ULL) return;
    const __ubuf__ float* r_norm = p3.rn[ov_r3];
    for (int32_t grp = 0; grp < 2; ++grp) {
        uint64_t summary = (grp == 0) ? sb0 : sb1;
        while (summary != 0ULL) {
            const int32_t pair = __builtin_ctzll(summary) >> 1;
            summary &= ~(3ULL << (pair << 1));
            const int32_t w = (grp << 5) + pair;
            if (w >= ov_nw) break;
            p3_decode_ov_word(p3, w, ov_ne, ov_r0, r_norm, d.width);
        }
    }
    pipe_sync<PIPE_S, PIPE_MTE2, EVENT_ID3>();
}

static __aicore__ __attribute__((always_inline)) inline bool p3_prepare_ov_scan(
    const GemmDesc& d, Phase3State& p3, int64_t ti, int32_t my_n,
    int64_t& ov_r0, int32_t& ov_ne, int32_t& ov_nw, int32_t& ov_r3, float& ov_th)
{
    const int64_t pt = ti - 3;
    ov_r3 = static_cast<int32_t>(pt & 3);
    ov_r0 = (p3.tile_start + pt) * CubeWsMap::kTileRows + static_cast<int64_t>(p3.sb_id) * 128;
    const int32_t ov_pm = (ov_r0 < d.BN) ? static_cast<int32_t>((d.BN - ov_r0 < 128) ? (d.BN - ov_r0) : 128) : 0;
    CrossCoreWaitFlag(4 + static_cast<int32_t>(pt % 3));
    ov_th = p3.th[ov_r3];
    if (ov_pm <= 0 || ov_th <= 0.0f) return false;
    if (my_n <= 0) {
        p3.tail_zero_pt = pt;
        p3.tail_zero_th = ov_th;
        return false;
    }
    ov_ne = ov_pm * d.width;
    ov_nw = (ov_ne + 63) >> 6;
    dma_load<false>(p3.ybuf, d.out + ov_r0 * d.width, ov_ne);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void p3_run_small_w_loop(
    const GemmDesc& d, const CubeSlotPtrs& sp, Phase3State& p3, int64_t tile_cnt)
{
    for (int64_t ti = 0; ti < tile_cnt; ++ti) {
        const int32_t s = static_cast<int32_t>(ti & 1);
        const int32_t r3 = static_cast<int32_t>(ti & 3);
        const int64_t my_r0 = (p3.tile_start + ti) * CubeWsMap::kTileRows + static_cast<int64_t>(p3.sb_id) * 128;
        const int32_t my_n = (my_r0 < d.BN) ? static_cast<int32_t>((d.BN - my_r0 < 128) ? (d.BN - my_r0) : 128) : 0;
        if (ti + 1 < tile_cnt) p3_prefetch_tile_ab(d, p3, ti + 1, 1 - s);

        int64_t ov_r0 = 0;
        int32_t ov_ne = 0, ov_nw = 0, ov_r3 = 0;
        float ov_th = 0.0f;
        const bool ov_active = (ti >= 3) && p3_prepare_ov_scan(d, p3, ti, my_n, ov_r0, ov_ne, ov_nw, ov_r3, ov_th);

        if (my_n <= 0) {
            if (ti >= 2) CrossCoreWaitFlag(2 + s);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(s);
        } else {
            p3_transpose_and_outer_ab(d, p3, s);
            p3_quantize_and_store_ab<true>(d, sp, p3, ti, s, ov_active, ov_nw, ov_th);
            p3_compute_tile_threshold(p3, r3, my_n);
        }
        if (p3.th_pending) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            p3.th[p3.th_slot] = p3.th_mx_ub[p3.th_slot * 8] * p3.max_wnorm;
            p3.th_pending = false;
        }
        if (my_n > 0) { p3.th_pending = true; p3.th_slot = r3; }
        else          { p3.th[r3] = 0.0f; }
        if (ov_active) p3_decode_ov_candidates(d, p3, ov_r0, ov_ne, ov_nw, ov_r3);
    }
}

static __aicore__ __attribute__((always_inline)) inline void p3_run_large_w_loop(
    const GemmDesc& d, const CubeSlotPtrs& sp, ScanCtx& ctx, Phase3State& p3, int64_t tile_cnt)
{
    for (int64_t ti = 0; ti < tile_cnt; ++ti) {
        const int32_t s = static_cast<int32_t>(ti & 1);
        const int32_t r3 = static_cast<int32_t>(ti & 3);
        const int64_t my_r0 = (p3.tile_start + ti) * CubeWsMap::kTileRows + static_cast<int64_t>(p3.sb_id) * 128;
        const int32_t my_n = (my_r0 < d.BN) ? static_cast<int32_t>((d.BN - my_r0 < 128) ? (d.BN - my_r0) : 128) : 0;
        if (ti + 1 < tile_cnt) p3_prefetch_tile_ab(d, p3, ti + 1, 1 - s);

        float cur_th_val = 0.0f;
        if (my_n <= 0) {
            if (ti >= 2) CrossCoreWaitFlag(2 + s);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(s);
        } else {
            p3_transpose_and_outer_ab(d, p3, s);
            p3_quantize_and_store_ab<false>(d, sp, p3, ti, s, false, 0, 0.0f);
            p3_compute_tile_threshold(p3, r3, my_n);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            cur_th_val = p3.th_mx_ub[r3 * 8] * p3.max_wnorm;
        }
        if (ti >= 1) {
            ctx.tile_max_th[(ti - 1) & 3] = p3.th[(ti - 1) & 3];
            aiv_drain_one_tile(d, ctx, p3.tile_start, p3.sb_id, ti - 1);
        }
        p3.th[r3] = cur_th_val;
    }
}

static __aicore__ __attribute__((always_inline)) inline void p3_drain_and_finish(
    const GemmDesc& d, ScanCtx& ctx, Phase3State& p3, int64_t tile_cnt)
{
    if (p3.small_w) ctx.n_cand = p3.ncand;
    if (p3.th_pending) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        p3.th[p3.th_slot] = p3.th_mx_ub[p3.th_slot * 8] * p3.max_wnorm;
    }
    for (int32_t i = 0; i < 4; ++i) ctx.tile_max_th[i] = p3.th[i];

    if (p3.tail_zero_pt >= 0) {
        const int64_t zr0 = (p3.tile_start + p3.tail_zero_pt) * CubeWsMap::kTileRows
                          + static_cast<int64_t>(p3.sb_id) * 128;
        const int32_t zpm = static_cast<int32_t>((d.BN - zr0 < 128) ? (d.BN - zr0) : 128);
        scan_output_tile_sync(d, ctx, zr0, zpm, static_cast<int32_t>(p3.tail_zero_pt & 3), p3.tail_zero_th);
    }

    const int64_t drain_cnt = p3.small_w ? ((tile_cnt >= 3) ? 3 : tile_cnt) : ((tile_cnt >= 1) ? 1 : 0);
    for (int64_t pt = tile_cnt - drain_cnt; pt < tile_cnt; ++pt) {
        aiv_drain_one_tile(d, ctx, p3.tile_start, p3.sb_id, pt);
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    all_fence();
}

static __aicore__ __attribute__((always_inline)) inline bool aiv_phase3_stream_ab_scan(
    const GemmDesc& d, const CubeSlotPtrs& sp, int32_t K16,
    int32_t sb_id, int64_t tile_start, int64_t tile_cnt,
    ScanCtx& ctx, bool& out_fast_rescue)
{
    __ubuf__ int32_t* meta_ub  = ub_ptr<int32_t>(4096ULL);
    __ubuf__ float*   wnorm_in = ub_ptr<float>(4352ULL);
    dma_load<false>(meta_ub, sp.meta, 8);
    dma_load<false>(wnorm_in, sp.wnorm, 64);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const int32_t fb_flag = meta_ub[0];
    const float sa = bits_to_f32(static_cast<uint32_t>(meta_ub[1]));
    const float sb = bits_to_f32(static_cast<uint32_t>(meta_ub[2]));
    const bool use_sq = (meta_ub[4] != 0);
    out_fast_rescue = (meta_ub[5] != 0);
    if (fb_flag != 0) {
        cold_tile_scalar_fallback(d, tile_start, tile_cnt, sb_id);
        all_fence();
        return false;
    }

    __ubuf__ float* w_norm_ub = ub_ptr<float>(161280ULL);
    __ubuf__ float* w_nmx_ub  = ub_ptr<float>(161536ULL);
    set_vector_mask(-1ULL, -1ULL);
    if (use_sq) vec_mul(w_norm_ub, wnorm_in, wnorm_in, 1);
    else        vec_adds(w_norm_ub, wnorm_in, 0.0f, 1);
    vec_fence();
    vec_max_val(w_nmx_ub, w_norm_ub);
    pipe_sync<PIPE_V, PIPE_S, EVENT_ID0>();
    const float max_wnorm = w_nmx_ub[0];
    all_fence();

    Phase3State p3;
    p3_bind_bufs(d, K16, sb_id, tile_start, sa, sb, use_sq, max_wnorm, ctx, p3);
    p3_init_ub_and_va(d, K16, p3);

    if (p3.small_w) p3_run_small_w_loop(d, sp, p3, tile_cnt);
    else            p3_run_large_w_loop(d, sp, ctx, p3, tile_cnt);
    p3_drain_and_finish(d, ctx, p3, tile_cnt);
    return true;
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIV_SCAN_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_VBRCB_H_
#define CGTP_VBRCB_H_

#include "cgtp_common.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

struct VbrcbFbCtx {
    __gm__ float*         out_gm;
    int64_t               row_base;
    int32_t               nrows;
    const __ubuf__ int32_t* path_ub;
    const __ubuf__ float* a_ub;
    const __ubuf__ float* b_ub;
    const __ubuf__ float* w_ub;
    __ubuf__ float*       out_ub;
    int32_t w1, w2, P, w_stride, K, width, ab_stride;
};

__aicore__ inline float vbrcb_dot_mo_scalar(
    const __ubuf__ float* wmo, const __ubuf__ float* ra, const __ubuf__ float* rb,
    int32_t oa, int32_t ob, int32_t w1, int32_t w2)
{
    float acc = 0.0f;
    for (int32_t m1 = 0; m1 < w1; ++m1) {
        float dot_b = 0.0f;
        for (int32_t m2 = 0; m2 < w2; ++m2) {
            volatile float prod = wmo[m1 * w2 + m2] * rb[ob + m2];
            dot_b += prod;
        }
        volatile float term = dot_b * ra[oa + m1];
        acc += term;
    }
    return acc;
}

__aicore__ inline void vbrcb_eval_row_scalar(const VbrcbFbCtx& fb, int32_t r) {
    __ubuf__ float* dst_row = fb.out_ub + r * fb.width;
    for (int32_t o = 0; o < fb.width; ++o) dst_row[o] = 0.0f;
    const __ubuf__ float* ra = fb.a_ub + r * fb.ab_stride;
    const __ubuf__ float* rb = fb.b_ub + r * fb.ab_stride;
    for (int32_t p = 0; p < fb.P; ++p) {
        const int32_t wo = 2 * fb.path_ub[p * 4 + 0] + 1;
        const int32_t oa = fb.path_ub[p * 4 + 1];
        const int32_t ob = fb.path_ub[p * 4 + 2];
        const int32_t oo = fb.path_ub[p * 4 + 3];
        const __ubuf__ float* wp_base = fb.w_ub + p * fb.w_stride;
        for (int32_t mo = 0; mo < wo; ++mo) {
            if (oo + mo >= fb.width) continue;
            dst_row[oo + mo] += vbrcb_dot_mo_scalar(wp_base + mo * fb.K, ra, rb, oa, ob, fb.w1, fb.w2);
        }
    }
}

static __aicore__ __attribute__((noinline)) void vbrcb_scalar_fallback(const VbrcbFbCtx& fb) {
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (int32_t r = 0; r < fb.nrows; ++r) {
        vbrcb_eval_row_scalar(fb, r);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    const uint32_t out_bytes = static_cast<uint32_t>(fb.nrows * fb.width * 4);
    copy_ubuf_to_gm_align_b32(fb.out_gm + fb.row_base * fb.width, fb.out_ub, 0, 1, out_bytes, 0, 0, 0, 0);
}

struct VbrcbBufs {
    __ubuf__ int32_t*  up;
    __ubuf__ float*    a_raw;
    __ubuf__ float*    b_raw;
    __ubuf__ float*    w_raw;
    __ubuf__ uint64_t* mask3;
    __ubuf__ uint32_t* pack_msk;
    __ubuf__ float*    a_t;
    __ubuf__ float*    b_t;
    __ubuf__ float*    ab_prod;
    __ubuf__ float*    w_brc;
    __ubuf__ float*    acc0;
    __ubuf__ float*    acc1;
    __ubuf__ float*    acc2;
    __ubuf__ float*    out_t;
    __ubuf__ float*    out_pk;
    __ubuf__ float*    w_src;

    __aicore__ inline void bind() {
        up       = ub_ptr<int32_t>(0ULL);
        a_raw    = ub_ptr<float>(256ULL);
        b_raw    = ub_ptr<float>(2304ULL);
        w_raw    = ub_ptr<float>(4352ULL);
        mask3    = ub_ptr<uint64_t>(8960ULL);
        pack_msk = ub_ptr<uint32_t>(9472ULL);
        a_t      = ub_ptr<float>(10240ULL);
        b_t      = ub_ptr<float>(12544ULL);
        ab_prod  = ub_ptr<float>(15104ULL);
        w_brc    = ub_ptr<float>(24576ULL);
        acc0     = ub_ptr<float>(44032ULL);
        acc1     = ub_ptr<float>(60672ULL);
        acc2     = ub_ptr<float>(77568ULL);
        out_t    = ub_ptr<float>(98816ULL);
        out_pk   = ub_ptr<float>(103168ULL);
        w_src    = ub_ptr<float>(110080ULL);
    }
};

struct VbrcbPlan {
    int64_t row0;
    int32_t nrows;
    int32_t n8;
    int32_t w_stride;
    int32_t tot_w;
    int32_t slot_w;
    bool    need_pack;
    bool    split_mode;
    bool    use_contig;
    int32_t ov_dst[8];
    int32_t ov_src[8];
    int32_t ov_len[8];
    int32_t ov_cnt;
    int32_t next_slot;
};

static __aicore__ __attribute__((always_inline)) inline void vbrcb_issue_dma_and_setup_va(
    const VbrcbBufs& bf, const VbrcbPlan& pl,
    __gm__ const float* a_gm, __gm__ const float* b_gm, __gm__ const float* w_gm,
    __gm__ const int32_t* p_gm, int64_t BN, const PackedDims& d)
{
    copy_gm_to_ubuf(bf.up, const_cast<__gm__ int32_t*>(p_gm), 0, 1, static_cast<uint16_t>((d.P * 4 + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    if (pl.use_contig) {
        const int32_t ne = pl.nrows * 3;
        if (pl.row0 + pl.nrows < BN || (ne & 7) == 0) {
            const uint16_t blks = static_cast<uint16_t>((ne + 7) >> 3);
            copy_gm_to_ubuf(bf.a_raw, const_cast<__gm__ float*>(a_gm + pl.row0 * 3), 0, 1, blks, 0, 0);
            copy_gm_to_ubuf(bf.b_raw, const_cast<__gm__ float*>(b_gm + pl.row0 * 3), 0, 1, blks, 0, 0);
        } else {
            const uint32_t nb = static_cast<uint32_t>(ne * 4);
            copy_gm_to_ubuf_align_b32(bf.a_raw, const_cast<__gm__ float*>(a_gm + pl.row0 * 3), 0, 1, nb, 0, 0, 0u, 0u);
            copy_gm_to_ubuf_align_b32(bf.b_raw, const_cast<__gm__ float*>(b_gm + pl.row0 * 3), 0, 1, nb, 0, 0, 0u, 0u);
        }
    } else {
        const uint16_t nr16 = static_cast<uint16_t>(pl.nrows);
        copy_gm_to_ubuf_align_b32(bf.a_raw, const_cast<__gm__ float*>(a_gm + pl.row0 * 3), 0, nr16, 12u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(bf.b_raw, const_cast<__gm__ float*>(b_gm + pl.row0 * 3), 0, nr16, 12u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    copy_gm_to_ubuf(bf.w_raw, const_cast<__gm__ float*>(w_gm), 0, 1, static_cast<uint16_t>((pl.tot_w + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (pl.need_pack) init_lane_mask(bf.pack_msk, d.width, pl.slot_w);
    if (!pl.split_mode) vec_fill(bf.w_brc, 0.0f, static_cast<uint8_t>((d.width * 72 + 63) >> 6));

    uint64_t src_va[16], dst_va[16];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        src_va[i]         = reinterpret_cast<uint64_t>(bf.acc0 + i * 64);
        src_va[i + 8]     = reinterpret_cast<uint64_t>(bf.acc0 + ((pl.slot_w == 16) ? (8 + i) : i) * 64);
        dst_va[2 * i]     = reinterpret_cast<uint64_t>(bf.out_t + i * pl.slot_w);
        dst_va[2 * i + 1] = reinterpret_cast<uint64_t>((pl.slot_w == 16) ? (bf.out_t + i * 16 + 8) : (bf.acc2 + i * 8));
    }
    set_va_reg_sb(VA4, dst_va);
    set_va_reg_sb(VA5, dst_va + 8);
    set_va_reg_sb(VA6, src_va);
    set_va_reg_sb(VA7, src_va + 8);
}

static __aicore__ __attribute__((always_inline)) inline void vbrcb_transpose_ab_and_brc_w(
    const VbrcbBufs& bf, const VbrcbPlan& pl)
{
    if (pl.use_contig) {
        bf.mask3[0]  = 0x9249249249249249ULL;
        bf.mask3[4]  = 0x4924924924924924ULL;
        bf.mask3[8]  = 0x2492492492492492ULL;
        bf.mask3[12] = 0x9249249249249249ULL;
        bf.mask3[16] = 0x4924924924924924ULL;
        pipe_sync<PIPE_S, PIPE_V, EVENT_ID1>();
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        const uint16_t rep = static_cast<uint16_t>((pl.nrows * 3 + 63) >> 6);
        __ubuf__ uint32_t* ar = ub_ptr<uint32_t>(bf.a_raw);
        __ubuf__ uint32_t* br = ub_ptr<uint32_t>(bf.b_raw);
        __ubuf__ uint32_t* m0 = ub_ptr<uint32_t>(bf.mask3 + 0);
        __ubuf__ uint32_t* m4 = ub_ptr<uint32_t>(bf.mask3 + 4);
        __ubuf__ uint32_t* m8 = ub_ptr<uint32_t>(bf.mask3 + 8);
        vreducev2(ub_ptr<uint32_t>(bf.a_t + 0 * 64), ar, m0, rep, 1, 0, 8, 1);
        vreducev2(ub_ptr<uint32_t>(bf.a_t + 1 * 64), ar, m8, rep, 1, 0, 8, 1);
        vreducev2(ub_ptr<uint32_t>(bf.a_t + 2 * 64), ar, m4, rep, 1, 0, 8, 1);
        vreducev2(ub_ptr<uint32_t>(bf.b_t + 0 * 64), br, m0, rep, 1, 0, 8, 1);
        vreducev2(ub_ptr<uint32_t>(bf.b_t + 1 * 64), br, m8, rep, 1, 0, 8, 1);
        vreducev2(ub_ptr<uint32_t>(bf.b_t + 2 * 64), br, m4, rep, 1, 0, 8, 1);
    } else {
        uint64_t s_ab[16], d_ab[16];
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            s_ab[i]         = reinterpret_cast<uint64_t>(bf.a_raw + i * 8);
            s_ab[i + 8]     = reinterpret_cast<uint64_t>(bf.b_raw + i * 8);
            d_ab[2 * i]     = reinterpret_cast<uint64_t>(bf.a_t + i * 64);
            d_ab[2 * i + 1] = reinterpret_cast<uint64_t>(bf.b_t + i * 64);
        }
        set_va_reg_sb(VA0, d_ab);
        set_va_reg_sb(VA1, d_ab + 8);
        set_va_reg_sb(VA2, s_ab);
        set_va_reg_sb(VA3, s_ab + 8);
        const uint16_t d_rep = (pl.n8 > 1) ? 1u : 0u;
        const uint16_t s_rep = (pl.n8 > 1) ? 8u : 0u;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(pl.n8), d_rep, s_rep);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vbrcb(ub_ptr<uint32_t>(bf.w_src), ub_ptr<uint32_t>(bf.w_raw), 1, 8, static_cast<uint8_t>((pl.tot_w + 7) >> 3));
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void vbrcb_clear_missing_slots(
    __ubuf__ float* w_brc, int32_t width, uint32_t covered)
{
    uint32_t missing = ((1u << width) - 1u) & ~covered;
    if (missing != 0u) {
        set_vector_mask(0ULL, 72ULL);
        while (missing != 0u) {
            const int32_t mo = __builtin_ctz(missing);
            missing &= (missing - 1u);
            vec_fill(w_brc + mo * 72, 0.0f, 1);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void vbrcb_accumulate_path_w(
    const VbrcbBufs& bf, VbrcbPlan& pl, int32_t p, int32_t oo, int32_t wo,
    uint32_t& covered, uint32_t& dirty)
{
    const uint32_t pmask = ((1u << wo) - 1u) << oo;
    if (pl.split_mode) {
        int32_t dst_slot = oo;
        if ((covered & pmask) != 0u) {
            dst_slot = pl.next_slot;
            pl.ov_dst[pl.ov_cnt] = oo;
            pl.ov_src[pl.ov_cnt] = pl.next_slot;
            pl.ov_len[pl.ov_cnt] = wo;
            ++pl.ov_cnt;
            pl.next_slot += wo;
        } else {
            covered |= pmask;
        }
        set_vector_mask(0ULL, static_cast<uint64_t>(wo * 72));
        vec_adds(bf.w_brc + dst_slot * 72, bf.w_src + p * pl.w_stride * 8, 0.0f, 1);
    } else {
        if ((dirty & pmask) != 0u) { vec_fence(); dirty = 0u; }
        set_vector_mask(0ULL, static_cast<uint64_t>(wo * 72));
        vec_add(bf.w_brc + oo * 72, bf.w_brc + oo * 72, bf.w_src + p * pl.w_stride * 8, 1);
        dirty |= pmask;
    }
}

static __aicore__ __attribute__((always_inline)) inline bool vbrcb_prepare_weights(
    const VbrcbBufs& bf, VbrcbPlan& pl, __gm__ float* out_gm, const PackedDims& d)
{
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* pq = ub_cptr<uint64_t>(bf.up);
    uint32_t covered = 0u;
    uint32_t dirty = 0u;
    pl.ov_cnt = 0;
    pl.next_slot = d.width;
    set_mask_count();
    for (int32_t p = 0; p < d.P; ++p) {
        const uint64_t q0 = pq[p * 2];
        const uint64_t q1 = pq[p * 2 + 1];
        const int32_t wo = 2 * static_cast<int32_t>(q0 & 0xFFFFFFFFULL) + 1;
        const uint32_t off_or = static_cast<uint32_t>(q0 >> 32) | static_cast<uint32_t>(q1 & 0xFFFFFFFFULL);
        const int32_t oo = static_cast<int32_t>(q1 >> 32);
        if (off_or != 0u || oo < 0 || oo + wo > d.width || wo > d.lo) {
            set_mask_norm();
            set_vector_mask(-1ULL, -1ULL);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            VbrcbFbCtx fb = { out_gm, pl.row0, pl.nrows, bf.up, bf.a_raw, bf.b_raw, bf.w_raw, bf.out_pk,
                              3, 3, d.P, pl.w_stride, 9, d.width, pl.use_contig ? 3 : 8 };
            vbrcb_scalar_fallback(fb);
            return false;
        }
        vbrcb_accumulate_path_w(bf, pl, p, oo, wo, covered, dirty);
    }
    if (pl.split_mode) vbrcb_clear_missing_slots(bf.w_brc, d.width, covered);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    vec_fence();
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void vbrcb_compute_split(
    const VbrcbBufs& bf, const VbrcbPlan& pl, uint8_t qrep)
{
    vmul(bf.acc0, bf.ab_prod + 0 * 64, bf.w_brc + 0 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmul(bf.acc1, bf.ab_prod + 1 * 64, bf.w_brc + 1 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmul(bf.acc2, bf.ab_prod + 2 * 64, bf.w_brc + 2 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vec_fence();
    vmla(bf.acc0, bf.ab_prod + 3 * 64, bf.w_brc + 3 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc1, bf.ab_prod + 4 * 64, bf.w_brc + 4 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc2, bf.ab_prod + 5 * 64, bf.w_brc + 5 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vec_fence();
    vmla(bf.acc0, bf.ab_prod + 6 * 64, bf.w_brc + 6 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc1, bf.ab_prod + 7 * 64, bf.w_brc + 7 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc2, bf.ab_prod + 8 * 64, bf.w_brc + 8 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vec_fence();
    vec_add(bf.acc0, bf.acc0, bf.acc1, qrep);
    vec_fence();
    vec_add(bf.acc0, bf.acc0, bf.acc2, qrep);
    vec_fence();
    for (int32_t i = 0; i < pl.ov_cnt; ++i) {
        vadd(bf.acc0 + pl.ov_dst[i] * 64, bf.acc0 + pl.ov_dst[i] * 64, bf.acc0 + pl.ov_src[i] * 64,
             static_cast<uint8_t>(pl.ov_len[i]), 1, 1, 1, 8, 8, 8);
        vec_fence();
    }
}

static __aicore__ __attribute__((always_inline)) inline void vbrcb_compute_merged(
    const VbrcbBufs& bf, uint8_t qrep)
{
    vmul(bf.acc0, bf.b_t, bf.w_brc + 0 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmul(bf.acc1, bf.b_t, bf.w_brc + 3 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmul(bf.acc2, bf.b_t, bf.w_brc + 6 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vec_fence();
    vmla(bf.acc0, bf.b_t + 64, bf.w_brc + 1 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc1, bf.b_t + 64, bf.w_brc + 4 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc2, bf.b_t + 64, bf.w_brc + 7 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vec_fence();
    vmla(bf.acc0, bf.b_t + 128, bf.w_brc + 2 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc1, bf.b_t + 128, bf.w_brc + 5 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vmla(bf.acc2, bf.b_t + 128, bf.w_brc + 8 * 8, qrep, 1, 1, 0, 8, 0, 9);
    vec_fence();
    vmul(bf.acc0, bf.acc0, bf.a_t + 0 * 64, qrep, 1, 1, 1, 8, 8, 0);
    vmul(bf.acc1, bf.acc1, bf.a_t + 1 * 64, qrep, 1, 1, 1, 8, 8, 0);
    vmul(bf.acc2, bf.acc2, bf.a_t + 2 * 64, qrep, 1, 1, 1, 8, 8, 0);
    vec_fence();
    vec_add(bf.acc0, bf.acc0, bf.acc1, qrep);
    vec_fence();
    vec_add(bf.acc0, bf.acc0, bf.acc2, qrep);
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void vbrcb_pack_and_store(
    const VbrcbBufs& bf, const VbrcbPlan& pl, __gm__ float* out_gm, int32_t width)
{
    const uint16_t d_rep = (pl.n8 > 1) ? static_cast<uint16_t>(pl.slot_w) : 0u;
    const uint16_t s_rep = (pl.n8 > 1) ? 1u : 0u;
    scatter_vnchwconv_b32(VA4, VA6, static_cast<uint8_t>(pl.n8), d_rep, s_rep);
    if (pl.need_pack) {
        vec_fence();
        vreducev2(ub_ptr<uint32_t>(bf.out_pk), ub_ptr<uint32_t>(bf.out_t), bf.pack_msk,
                  static_cast<uint16_t>((pl.nrows * pl.slot_w + 63) >> 6), 1, 0, 8, 0);
    }
    pipe_sync<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    write_out_vec(out_gm + pl.row0 * width, pl.need_pack ? bf.out_pk : bf.out_t, pl.nrows * width);
}

static __aicore__ __attribute__((always_inline)) inline void run_vbrcb_3x3(
    __gm__ const float* a_gm, __gm__ const float* b_gm, __gm__ const float* w_gm,
    __gm__ const int32_t* p_gm, __gm__ float* out_gm, int64_t BN, const PackedDims& d)
{
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    const int64_t vid = static_cast<int64_t>(get_block_idx()) * 2 + static_cast<int64_t>(get_subblockid());
    const int64_t tile_n = (BN <= 64LL) ? 32LL : 64LL;
    VbrcbPlan pl;
    pl.row0 = vid * tile_n;
    if (pl.row0 >= BN) return;
    pl.nrows      = static_cast<int32_t>((pl.row0 + tile_n < BN) ? tile_n : (BN - pl.row0));
    pl.n8         = (pl.nrows + 7) >> 3;
    pl.w_stride   = d.lo * 9;
    pl.tot_w      = d.P * pl.w_stride;
    pl.slot_w     = (d.width <= 8) ? 8 : 16;
    pl.need_pack  = (d.width != pl.slot_w);
    const int32_t w_slots = (d.P == 1) ? d.width : (d.P * d.lo);
    pl.split_mode = (w_slots <= 32) && (w_slots * 9 <= 256);
    pl.use_contig = (pl.nrows >= 48);

    VbrcbBufs bf;
    bf.bind();
    vbrcb_issue_dma_and_setup_va(bf, pl, a_gm, b_gm, w_gm, p_gm, BN, d);
    vbrcb_transpose_ab_and_brc_w(bf, pl);

    if (pl.split_mode) {
        #pragma unroll
        for (int32_t m1 = 0; m1 < 3; ++m1) {
            #pragma unroll
            for (int32_t m2 = 0; m2 < 3; ++m2) {
                vec_mul(bf.ab_prod + (m1 * 3 + m2) * 64, bf.a_t + m1 * 64, bf.b_t + m2 * 64, 1);
            }
        }
    }
    if (!vbrcb_prepare_weights(bf, pl, out_gm, d)) return;

    const uint8_t qrep = static_cast<uint8_t>(pl.next_slot);
    if (pl.split_mode) vbrcb_compute_split(bf, pl, qrep);
    else               vbrcb_compute_merged(bf, qrep);
    vbrcb_pack_and_store(bf, pl, out_gm, d.width);
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_VBRCB_H_

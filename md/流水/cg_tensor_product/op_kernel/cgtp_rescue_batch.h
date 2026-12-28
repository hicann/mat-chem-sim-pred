/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_RESCUE_BATCH_H_
#define CGTP_RESCUE_BATCH_H_

#include "cgtp_scalar_scan.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

struct RescueChanSpec {
    int32_t col;
    int32_t common_mo;
    int32_t n_paths;
    int32_t is_ap;
    int32_t p0;
    int32_t pstep;
    int32_t n_rows;
    const __ubuf__ int16_t* p_list;
    const __ubuf__ int32_t* rows;
};

struct RescueBatchSpec {
    RescueChanSpec ch[2];
    int32_t n_ch;
    bool    wait_v_to_s;
};

struct RescueArena {
    __ubuf__ uint32_t* g_base0;
    __ubuf__ uint32_t* g_base1;
    __ubuf__ uint32_t* g_tail;
    __ubuf__ float*    w_base[2];
    __ubuf__ float*    w_sp[2];
    __ubuf__ float*    w_hi[2];
    __ubuf__ float*    w_lo[2];
    __ubuf__ float*    ra;
    __ubuf__ float*    ra_hi;
    __ubuf__ float*    ra_lo;
    __ubuf__ float*    rb;
    __ubuf__ float*    rb_hi;
    __ubuf__ float*    rb_lo;
    __ubuf__ float*    acc;
    __ubuf__ float*    L_buf;
    __ubuf__ float*    r_buf[5];
    __ubuf__ float*    wb_base[2];
    __ubuf__ float*    wb_sp[2];
    __ubuf__ float*    wb_hi[2];
    __ubuf__ float*    wb_lo[2];
    __ubuf__ float*    m1_buf;
    __ubuf__ float*    a_fetch;
    __ubuf__ float*    b_fetch;
    __ubuf__ uint32_t* a_offs;
    __ubuf__ uint32_t* b_offs;

    __aicore__ inline void bind(bool dual, int32_t n_triples) {
        g_base0 = ub_ptr<uint32_t>(512ULL);
        g_base1 = ub_ptr<uint32_t>(768ULL);
        g_tail  = ub_ptr<uint32_t>(1024ULL);
        w_base[0] = ub_ptr<float>(1280ULL);
        w_base[1] = ub_ptr<float>(6400ULL);
        w_sp[0]   = ub_ptr<float>(dual ? 11520ULL : 12544ULL);
        w_sp[1]   = w_sp[0] + n_triples * 64;
        w_hi[0]   = ub_ptr<float>(dual ? 16640ULL : 18176ULL);
        w_hi[1]   = w_hi[0] + n_triples * 64;
        w_lo[0]   = ub_ptr<float>(dual ? 21760ULL : 23808ULL);
        w_lo[1]   = w_lo[0] + n_triples * 64;
        ra     = ub_ptr<float>(29696ULL);
        ra_hi  = ub_ptr<float>(31488ULL);
        ra_lo  = ub_ptr<float>(32256ULL);
        rb     = ub_ptr<float>(33024ULL);
        acc    = ub_ptr<float>(34816ULL);
        rb_hi  = ub_ptr<float>(35072ULL);
        rb_lo  = ub_ptr<float>(36096ULL);
        L_buf  = ub_ptr<float>(36864ULL);
        r_buf[0] = ub_ptr<float>(58624ULL);
        r_buf[1] = ub_ptr<float>(75008ULL);
        r_buf[2] = ub_ptr<float>(91136ULL);
        r_buf[3] = ub_ptr<float>(107776ULL);
        r_buf[4] = ub_ptr<float>(123904ULL);
        wb_base[0] = ub_ptr<float>(140288ULL);
        wb_base[1] = ub_ptr<float>(143360ULL);
        wb_sp[0]   = ub_ptr<float>(146432ULL);
        wb_sp[1]   = ub_ptr<float>(148992ULL);
        wb_hi[0]   = ub_ptr<float>(151552ULL);
        wb_hi[1]   = ub_ptr<float>(154112ULL);
        wb_lo[0]   = ub_ptr<float>(156672ULL);
        wb_lo[1]   = ub_ptr<float>(159232ULL);
        m1_buf     = ub_ptr<float>(161792ULL);
        a_fetch    = L_buf;
        b_fetch    = a_fetch + 1024;
        a_offs     = ub_ptr<uint32_t>(a_fetch + 2048);
        b_offs     = ub_ptr<uint32_t>(a_fetch + 2112);
    }
};

struct RescueExecParams {
    int32_t  b0_blk;
    int32_t  tot_rows;
    int32_t  max_paths;
    int32_t  n_triples;
    int32_t  b_base_cnt;
    int32_t  a_base_cnt;
    int32_t  b_tail_cnt;
    int32_t  a_tail_cnt;
    uint8_t  brc_base;
    uint8_t  brc_tail;
    uint8_t  rep_w1x3;
    uint8_t  rep_all_tail;
    int32_t  slice_elems;
    int32_t  w_slice_elems;
    uint64_t mask0;
    uint64_t mask1;
    bool     dual;
};

static __aicore__ __attribute__((always_inline)) inline void rescue_load_weights(
    const GemmDesc& d, const RescueBatchSpec& job, const RescueArena& ar, int32_t n_triples)
{
    const uint32_t k_bytes = static_cast<uint32_t>(d.K) * 4u;
    const uint32_t dst_gap = 8u - ((k_bytes + 31u) >> 5);
    for (int32_t oi = 0; oi < job.n_ch; ++oi) {
        const RescueChanSpec& c = job.ch[oi];
        __ubuf__ float* w_dst = ar.r_buf[oi];
        if (c.is_ap && c.pstep > 0) {
            const int64_t base_idx = static_cast<int64_t>(c.p0) * d.lo + c.common_mo;
            const uint32_t src_gap = static_cast<uint32_t>(static_cast<int64_t>(c.pstep) * d.lo - 1LL) * k_bytes;
            copy_gm_to_ubuf_align_b32(w_dst, const_cast<__gm__ float*>(d.W + base_idx * d.K),
                                      0, static_cast<uint16_t>(c.n_paths), k_bytes, 0, 0, src_gap, dst_gap);
        } else {
            for (int32_t k = 0; k < c.n_paths; ++k) {
                const int64_t idx = static_cast<int64_t>(c.p_list[k]) * d.lo + c.common_mo;
                copy_gm_to_ubuf_align_b32(w_dst + k * 64, const_cast<__gm__ float*>(d.W + idx * d.K),
                                          0, 1, k_bytes, 0, 0, 0, 0);
            }
        }
        const int32_t pad = n_triples * 3 - c.n_paths;
        if (pad > 0) {
            vec_fill(w_dst + c.n_paths * 64, 0.0f, static_cast<uint8_t>(pad));
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline const __ubuf__ int32_t* rescue_select_row_ids(
    const RescueBatchSpec& job, const RescueArena& ar, int32_t b0_blk)
{
    if (job.wait_v_to_s) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    }
    if (job.n_ch != 2) {
        return job.ch[0].rows;
    }
    __ubuf__ int32_t* comb = ub_ptr<int32_t>(ar.r_buf[4]);
    for (int32_t j = 0; j < job.ch[0].n_rows; ++j) comb[j] = job.ch[0].rows[j];
    const int32_t pad_r = job.ch[0].rows[0];
    for (int32_t j = job.ch[0].n_rows; j < b0_blk * 8; ++j) comb[j] = pad_r;
    for (int32_t j = 0; j < job.ch[1].n_rows; ++j) comb[b0_blk * 8 + j] = job.ch[1].rows[j];
    return comb;
}

static __aicore__ __attribute__((always_inline)) inline void rescue_gather_weights_and_ab(
    const GemmDesc& d, const RescueBatchSpec& job, const RescueArena& ar,
    const RescueExecParams& ep, bool shared_ab)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vec_fence();
    const bool wide_base = (ep.b_base_cnt * d.w1 * 3 > 64);
    for (int32_t oi = 0; oi < job.n_ch; ++oi) {
        const uint32_t raw_addr = ub_addr(ar.r_buf[oi]);
        for (int32_t t = 0; t < ep.n_triples; ++t) {
            const uint32_t base = raw_addr + static_cast<uint32_t>(t * 192) * 4u;
            vec_gather8(ub_ptr<uint32_t>(ar.w_base[oi] + t * 128), ar.g_base0, base, 1);
            if (wide_base) {
                vec_gather8(ub_ptr<uint32_t>(ar.w_base[oi] + t * 128 + 64), ar.g_base1, base, 1);
            }
            if (ep.b_tail_cnt > 0) {
                vec_gather8(ub_ptr<uint32_t>(ar.w_sp[oi] + t * 64), ar.g_tail, base, 1);
            }
        }
    }
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    const uint64_t rmask = (ep.tot_rows >= 64) ? ~0ULL : ((1ULL << ep.tot_rows) - 1ULL);
    set_vector_mask(0ULL, rmask);
    const uint32_t a_base = ub_addr(ar.a_fetch);
    const uint32_t b_base = ub_addr(ar.b_fetch);
    for (int32_t m1 = 0; m1 < d.w1; ++m1) {
        vec_gather8(ub_ptr<uint32_t>(ar.ra + m1 * 64), ar.a_offs, a_base + static_cast<uint32_t>(m1) * 4u, 1);
    }
    __ubuf__ uint32_t* b_off_ptr = shared_ab ? ar.a_offs : ar.b_offs;
    for (int32_t m2 = 0; m2 < d.w2; ++m2) {
        vec_gather8(ub_ptr<uint32_t>(ar.rb + m2 * 64), b_off_ptr, b_base + static_cast<uint32_t>(m2) * 4u, 1);
    }
    set_vector_mask(-1ULL, -1ULL);
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void rescue_dekker_b_tail(
    const RescueArena& ar, int32_t n_ch, const RescueExecParams& ep)
{
    vec_fence();
    vec_sub(ar.r_buf[2], ar.r_buf[2], ar.r_buf[1], ep.rep_all_tail);
    for (int32_t ps = 0; ps < n_ch; ++ps) {
        if (ep.dual) set_vector_mask(0ULL, (ps == 0) ? ep.mask0 : ep.mask1);
        for (int32_t i = 0; i < ep.b_tail_cnt; ++i) {
            vmla(ar.r_buf[3] + i * ep.slice_elems, ar.rb_lo + i * 64,
                 ar.wb_hi[ps] + i * ep.w_slice_elems, ep.rep_w1x3, 1, 1, 0, 8, 0, 1);
        }
    }
    if (ep.dual) set_vector_mask(-1ULL, -1ULL);
    vec_add(ar.r_buf[0], ar.L_buf, ar.r_buf[1], ep.rep_all_tail);
    vec_fence();

    vec_add(ar.r_buf[2], ar.r_buf[2], ar.r_buf[3], ep.rep_all_tail);
    vec_sub(ar.r_buf[4], ar.r_buf[0], ar.L_buf, ep.rep_all_tail);
    vec_fence();

    for (int32_t ps = 0; ps < n_ch; ++ps) {
        if (ep.dual) set_vector_mask(0ULL, (ps == 0) ? ep.mask0 : ep.mask1);
        for (int32_t i = 0; i < ep.b_tail_cnt; ++i) {
            vmla(ar.r_buf[2] + i * ep.slice_elems, ar.rb_lo + i * 64,
                 ar.wb_lo[ps] + i * ep.w_slice_elems, ep.rep_w1x3, 1, 1, 0, 8, 0, 1);
        }
    }
    if (ep.dual) set_vector_mask(-1ULL, -1ULL);
    vec_sub(ar.r_buf[3], ar.r_buf[0], ar.r_buf[4], ep.rep_all_tail);
    vec_sub(ar.r_buf[1], ar.r_buf[1], ar.r_buf[4], ep.rep_all_tail);
    vec_fence();

    vec_sub(ar.r_buf[3], ar.L_buf, ar.r_buf[3], ep.rep_all_tail);
    vec_add(ar.r_buf[2], ar.r_buf[2], ar.r_buf[1], ep.rep_all_tail);
    vec_fence();

    vec_add(ar.r_buf[2], ar.r_buf[2], ar.r_buf[3], ep.rep_all_tail);
    vec_fence();

    vec_add(ar.L_buf, ar.r_buf[0], ar.r_buf[2], ep.rep_all_tail);
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void rescue_dekker_a_tail(
    const RescueArena& ar, int32_t a_tail_cnt, int32_t n_paths_blk, uint8_t rep_p)
{
    const uint8_t rep_tot = static_cast<uint8_t>(a_tail_cnt * n_paths_blk);
    __ubuf__ float* x_hi = ub_ptr<float>(52224ULL);
    __ubuf__ float* x_lo = ub_ptr<float>(63744ULL);
    __ubuf__ float* t0   = ub_ptr<float>(75520ULL);
    __ubuf__ float* t1   = ub_ptr<float>(87296ULL);
    __ubuf__ float* t2   = ub_ptr<float>(98816ULL);
    __ubuf__ float* t3   = ub_ptr<float>(110848ULL);
    __ubuf__ float* t4   = ub_ptr<float>(122368ULL);
    __ubuf__ float* xm   = ar.m1_buf + 4 * n_paths_blk * 64;

    dekker_split_f32(x_hi, x_lo, xm, rep_tot);
    for (int32_t i = 0; i < a_tail_cnt; ++i) {
        const int32_t off = i * n_paths_blk * 64;
        const int32_t aoff = i * 64;
        vmul(t1 + off, xm + off,   ar.ra + (4 + i) * 64, rep_p, 1, 1, 1, 8, 8, 0);
        vmul(t2 + off, x_hi + off, ar.ra_hi + aoff,      rep_p, 1, 1, 1, 8, 8, 0);
        vmul(t3 + off, x_hi + off, ar.ra_lo + aoff,      rep_p, 1, 1, 1, 8, 8, 0);
    }
    vec_fence();

    vec_sub(t2, t2, t1, rep_tot);
    for (int32_t i = 0; i < a_tail_cnt; ++i) {
        vmla(t3 + i * n_paths_blk * 64, x_lo + i * n_paths_blk * 64, ar.ra_hi + i * 64, rep_p, 1, 1, 1, 8, 8, 0);
    }
    vec_add(t0, ar.L_buf, t1, rep_tot);
    vec_fence();

    vec_add(t2, t2, t3, rep_tot);
    vec_sub(t4, t0, ar.L_buf, rep_tot);
    vec_fence();

    for (int32_t i = 0; i < a_tail_cnt; ++i) {
        vmla(t2 + i * n_paths_blk * 64, x_lo + i * n_paths_blk * 64, ar.ra_lo + i * 64, rep_p, 1, 1, 1, 8, 8, 0);
    }
    vec_sub(t3, t0, t4, rep_tot);
    vec_sub(t1, t1, t4, rep_tot);
    vec_fence();

    vec_sub(t3, ar.L_buf, t3, rep_tot);
    vec_add(t2, t2, t1, rep_tot);
    vec_fence();

    vec_add(t2, t2, t3, rep_tot);
    vec_fence();

    vec_add(ar.L_buf, t0, t2, rep_tot);
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void rescue_eval_triple_b(
    const GemmDesc& d, const RescueBatchSpec& job, const RescueArena& ar,
    const RescueExecParams& ep, int32_t t, int32_t g, uint8_t dst_stride_m1)
{
    for (int32_t ps = 0; ps < job.n_ch; ++ps) {
        vbrcb(ub_ptr<uint32_t>(ar.wb_base[ps]), ub_ptr<uint32_t>(ar.w_base[ps] + t * 128), 1, 8, ep.brc_base);
        if (ep.b_tail_cnt > 0) {
            vbrcb(ub_ptr<uint32_t>(ar.wb_sp[ps]), ub_ptr<uint32_t>(ar.w_sp[ps] + t * 64), 1, 8, ep.brc_tail);
            vbrcb(ub_ptr<uint32_t>(ar.wb_hi[ps]), ub_ptr<uint32_t>(ar.w_hi[ps] + t * 64), 1, 8, ep.brc_tail);
            vbrcb(ub_ptr<uint32_t>(ar.wb_lo[ps]), ub_ptr<uint32_t>(ar.w_lo[ps] + t * 64), 1, 8, ep.brc_tail);
        }
    }
    vec_fence();

    for (int32_t ps = 0; ps < job.n_ch; ++ps) {
        if (ep.dual) set_vector_mask(0ULL, (ps == 0) ? ep.mask0 : ep.mask1);
        for (int32_t m2 = 0; m2 < ep.b_base_cnt; ++m2) {
            vmul(ar.L_buf + m2 * ep.slice_elems, ar.rb + m2 * 64,
                 ar.wb_base[ps] + m2 * ep.w_slice_elems, ep.rep_w1x3, 1, 1, 0, 8, 0, 1);
        }
        for (int32_t i = 0; i < ep.b_tail_cnt; ++i) {
            const int32_t off = i * ep.slice_elems;
            const int32_t woff = i * ep.w_slice_elems;
            vmul(ar.r_buf[1] + off, ar.rb + (4 + i) * 64, ar.wb_sp[ps] + woff, ep.rep_w1x3, 1, 1, 0, 8, 0, 1);
            vmul(ar.r_buf[2] + off, ar.rb_hi + i * 64,    ar.wb_hi[ps] + woff, ep.rep_w1x3, 1, 1, 0, 8, 0, 1);
            vmul(ar.r_buf[3] + off, ar.rb_hi + i * 64,    ar.wb_lo[ps] + woff, ep.rep_w1x3, 1, 1, 0, 8, 0, 1);
        }
    }
    if (ep.dual) set_vector_mask(-1ULL, -1ULL);
    for (int32_t m2 = ep.b_base_cnt; m2 < 4; ++m2) {
        clear_ub_f32(ar.L_buf + m2 * ep.slice_elems, ep.slice_elems);
    }
    if (ep.b_tail_cnt > 0) rescue_dekker_b_tail(ar, job.n_ch, ep);
    else                   vec_fence();

    vec_add(ar.L_buf, ar.L_buf, ar.L_buf + ep.slice_elems, ep.rep_w1x3);
    vec_add(ar.L_buf + 2 * ep.slice_elems, ar.L_buf + 2 * ep.slice_elems,
            ar.L_buf + 3 * ep.slice_elems, ep.rep_w1x3);
    vec_fence();
    #pragma unroll
    for (int32_t k3 = 0; k3 < 3; ++k3) {
        vadd(ar.m1_buf + (g * 3 + k3) * 64, ar.L_buf + k3 * 64,
             ar.L_buf + 2 * ep.slice_elems + k3 * 64, static_cast<uint8_t>(d.w1), 1, 1, 1, dst_stride_m1, 24, 24);
    }
}

static __aicore__ __attribute__((always_inline)) inline void rescue_eval_trip_group(
    const GemmDesc& d, const RescueBatchSpec& job, const RescueArena& ar,
    const RescueExecParams& ep, int32_t t0, int32_t tg)
{
    const int32_t np_blk = tg * 3;
    const uint8_t rep_p = static_cast<uint8_t>(np_blk);
    const uint8_t dst_stride_m1 = static_cast<uint8_t>(np_blk * 8);

    for (int32_t g = 0; g < tg; ++g) {
        rescue_eval_triple_b(d, job, ar, ep, t0 + g, g, dst_stride_m1);
    }
    vec_fence();

    for (int32_t m1 = 0; m1 < ep.a_base_cnt; ++m1) {
        vmul(ar.L_buf + m1 * np_blk * 64, ar.m1_buf + m1 * np_blk * 64, ar.ra + m1 * 64, rep_p, 1, 1, 1, 8, 8, 0);
    }
    if (ep.a_base_cnt < 4) {
        clear_ub_f32(ar.L_buf + ep.a_base_cnt * np_blk * 64, (4 - ep.a_base_cnt) * np_blk * 64);
    }
    if (ep.a_tail_cnt > 0) rescue_dekker_a_tail(ar, ep.a_tail_cnt, np_blk, rep_p);
    else                   vec_fence();

    vec_add(ar.L_buf, ar.L_buf, ar.L_buf + np_blk * 64, rep_p);
    vec_add(ar.L_buf + 2 * np_blk * 64, ar.L_buf + 2 * np_blk * 64, ar.L_buf + 3 * np_blk * 64, rep_p);
    vec_fence();
    vec_add(ar.L_buf, ar.L_buf, ar.L_buf + 2 * np_blk * 64, rep_p);
    vec_fence();

    const int32_t valid_s = (t0 * 3 + np_blk <= ep.max_paths) ? np_blk : (ep.max_paths - t0 * 3);
    for (int32_t s = 0; s < valid_s; ++s) {
        vec_add(ar.acc, ar.acc, ar.L_buf + s * 64, 1);
        vec_fence();
    }
}

static __aicore__ __attribute__((always_inline)) inline RescueExecParams build_rescue_params(
    const GemmDesc& d, const RescueBatchSpec& job)
{
    RescueExecParams ep;
    ep.dual = (job.n_ch == 2);
    ep.b0_blk = ep.dual ? ((job.ch[0].n_rows + 7) >> 3) : 0;
    ep.tot_rows = ep.dual ? (ep.b0_blk * 8 + job.ch[1].n_rows) : job.ch[0].n_rows;
    ep.max_paths = (ep.dual && job.ch[1].n_paths > job.ch[0].n_paths) ? job.ch[1].n_paths : job.ch[0].n_paths;
    ep.n_triples = (ep.max_paths + 2) / 3;
    ep.b_base_cnt = (d.w2 < 4) ? d.w2 : 4;
    ep.a_base_cnt = (d.w1 < 4) ? d.w1 : 4;
    ep.b_tail_cnt = (d.w2 > 4) ? (d.w2 - 4) : 0;
    ep.a_tail_cnt = (d.w1 > 4) ? (d.w1 - 4) : 0;
    const int32_t b_tail_safe = (ep.b_tail_cnt > 0) ? ep.b_tail_cnt : 1;
    ep.brc_base = static_cast<uint8_t>((ep.b_base_cnt * d.w1 * 3 + 7) >> 3);
    ep.brc_tail = static_cast<uint8_t>((b_tail_safe * d.w1 * 3 + 7) >> 3);
    ep.rep_w1x3 = static_cast<uint8_t>(3 * d.w1);
    ep.rep_all_tail = static_cast<uint8_t>(b_tail_safe * d.w1 * 3);
    ep.slice_elems = 3 * d.w1 * 64;
    ep.w_slice_elems = 3 * d.w1 * 8;
    ep.mask0 = ep.dual ? ((ep.b0_blk >= 8) ? ~0ULL : ((1ULL << (ep.b0_blk * 8)) - 1ULL)) : ~0ULL;
    ep.mask1 = ~ep.mask0;
    return ep;
}

static __aicore__ __attribute__((noinline)) void execute_rescue_batch(
    const GemmDesc& d, const RescueBatchSpec& job)
{
    if (job.ch[0].n_rows <= 0 || job.ch[0].n_paths <= 0) return;
    if (job.n_ch == 2 && (job.ch[1].n_rows <= 0 || job.ch[1].n_paths <= 0)) return;

    const RescueExecParams ep = build_rescue_params(d, job);
    RescueArena ar;
    ar.bind(ep.dual, ep.n_triples);
    set_vector_mask(-1ULL, -1ULL);
    vec_fill(ar.acc, 0.0f, 1);

    rescue_load_weights(d, job, ar, ep.n_triples);
    const __ubuf__ int32_t* rows_for_fetch = rescue_select_row_ids(job, ar, ep.b0_blk);
    const bool shared_ab = prefetch_rescue_rows(
        d.a, d.b, d.BN, d.w1, d.w2, rows_for_fetch, ep.tot_rows, ar.a_fetch, ar.b_fetch, ar.a_offs, ar.b_offs);
    rescue_gather_weights_and_ab(d, job, ar, ep, shared_ab);

    if (ep.b_tail_cnt > 0 || ep.a_tail_cnt > 0) {
        const uint8_t rw = (ep.b_tail_cnt > 0) ? static_cast<uint8_t>(ep.dual ? (ep.n_triples * 2) : ep.n_triples) : 0u;
        dekker_split_trio(ar.w_hi[0], ar.w_lo[0], ar.w_sp[0], rw,
                          ar.ra_hi, ar.ra_lo, ar.ra + 4 * 64, static_cast<uint8_t>(ep.a_tail_cnt),
                          ar.rb_hi, ar.rb_lo, ar.rb + 4 * 64, static_cast<uint8_t>(ep.b_tail_cnt));
    }

    constexpr int32_t kTripGroup = 5;
    for (int32_t t0 = 0; t0 < ep.n_triples; t0 += kTripGroup) {
        const int32_t tg = (ep.n_triples - t0 < kTripGroup) ? (ep.n_triples - t0) : kTripGroup;
        rescue_eval_trip_group(d, job, ar, ep, t0, tg);
    }

    __ubuf__ float* out_brc = ar.r_buf[4];
    vbrcb(ub_ptr<uint32_t>(out_brc), ub_ptr<uint32_t>(ar.acc), 1, 8, static_cast<uint8_t>((ep.tot_rows + 7) >> 3));
    pipe_sync<PIPE_V, PIPE_MTE3, EVENT_ID0>();

    for (int32_t oi = 0; oi < job.n_ch; ++oi) {
        const RescueChanSpec& c = job.ch[oi];
        const int32_t slot_base = (oi == 1) ? (ep.b0_blk * 8) : 0;
        for (int32_t j = 0; j < c.n_rows; ++j) {
            const int64_t g_off = static_cast<int64_t>(c.rows[j]) * d.width + c.col;
            copy_ubuf_to_gm_align_b32(d.out + g_off, out_brc + (slot_base + j) * 8, 0, 1, 4u, 0, 0, 0, 0);
        }
    }
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_RESCUE_BATCH_H_

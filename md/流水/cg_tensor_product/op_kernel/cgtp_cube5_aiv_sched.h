/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIV_SCHED_H_
#define CGTP_CUBE5_AIV_SCHED_H_

#include "cgtp_scalar_scan.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

struct RescueAssign {
    int32_t ch[24];
    int32_t st[24];
    int32_t len[24];
    int32_t n_chunks;
    bool    dual_pair;
};

static __aicore__ __attribute__((always_inline)) inline int32_t aiv_pop_partner_tail(
    uint32_t* tail_buckets, int32_t max_b)
{
    for (int32_t b2 = max_b; b2 >= 1; --b2) {
        if (tail_buckets[b2] != 0u) {
            const int32_t o1 = __builtin_ctz(tail_buckets[b2]);
            tail_buckets[b2] &= (tail_buckets[b2] - 1u);
            return o1;
        }
    }
    return -1;
}

static __aicore__ __attribute__((always_inline)) inline bool aiv_find_paired_slot(
    uint32_t* tail_buckets, int32_t full_chunks, int32_t vid, int32_t n_aiv,
    int32_t& pair_o0, int32_t& pair_o1)
{
    int32_t paired_slots = 0;
    for (int32_t b = 8; b >= 1; --b) {
        while (tail_buckets[b] != 0u) {
            const int32_t o0 = __builtin_ctz(tail_buckets[b]);
            tail_buckets[b] &= (tail_buckets[b] - 1u);
            const int32_t o1 = aiv_pop_partner_tail(tail_buckets, 8 - b);
            if (vid == full_chunks + paired_slots) {
                pair_o0 = o0;
                pair_o1 = o1;
            }
            ++paired_slots;
        }
    }
    return (full_chunks + paired_slots <= n_aiv);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_assign_paired_chunks(
    const int32_t* tot_per_ch, int32_t width, int32_t vid, int32_t full_chunks,
    int32_t pair_o0, int32_t pair_o1, RescueAssign& out)
{
    if (vid < full_chunks) {
        int32_t acc = 0;
        for (int32_t o = 0; o < width; ++o) {
            const int32_t f = tot_per_ch[o] >> 6;
            if (vid < acc + f) {
                out.ch[0] = o;
                out.st[0] = (vid - acc) * 64;
                out.len[0] = 64;
                out.n_chunks = 1;
                return;
            }
            acc += f;
        }
    } else if (pair_o0 >= 0) {
        out.ch[0]  = pair_o0;
        out.st[0]  = tot_per_ch[pair_o0] & ~63;
        out.len[0] = tot_per_ch[pair_o0] & 63;
        out.n_chunks = 1;
        if (pair_o1 >= 0) {
            out.ch[1]  = pair_o1;
            out.st[1]  = tot_per_ch[pair_o1] & ~63;
            out.len[1] = tot_per_ch[pair_o1] & 63;
            out.n_chunks = 2;
            out.dual_pair = true;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_assign_linear_chunks(
    const int32_t* tot_per_ch, const int32_t* chunks_per_ch,
    int32_t width, int32_t vid, int32_t n_aiv, int32_t tot_chunks, RescueAssign& out)
{
    const int32_t c_lo = safe_div_i32(vid * tot_chunks, n_aiv);
    const int32_t c_hi = safe_div_i32((vid + 1) * tot_chunks, n_aiv);
    int32_t cur = 0;
    for (int32_t o = 0; o < width && out.n_chunks < 24; ++o) {
        const int32_t nc = chunks_per_ch[o];
        const int32_t lc_lo = (c_lo > cur) ? (c_lo - cur) : 0;
        const int32_t lc_hi = (c_hi < cur + nc) ? (c_hi - cur) : nc;
        for (int32_t lc = lc_lo; lc < lc_hi && out.n_chunks < 24; ++lc) {
            const int32_t s_pos = lc * 64;
            const int32_t rem = tot_per_ch[o] - s_pos;
            out.ch[out.n_chunks]  = o;
            out.st[out.n_chunks]  = s_pos;
            out.len[out.n_chunks] = (rem < 64) ? rem : 64;
            ++out.n_chunks;
        }
        cur += nc;
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_schedule_rescue_chunks(
    const int32_t* tot_per_ch, const int32_t* chunks_per_ch,
    int32_t width, int32_t vid, int32_t n_aiv, int32_t tot_chunks,
    RescueAssign& out)
{
    out.n_chunks = 0;
    out.dual_pair = false;

    uint32_t tail_buckets[9] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    int32_t full_chunks = 0;
    int32_t n_tails = 0;
    for (int32_t o = 0; o < width; ++o) {
        full_chunks += (tot_per_ch[o] >> 6);
        const int32_t rem = tot_per_ch[o] & 63;
        if (rem > 0) {
            tail_buckets[(rem + 7) >> 3] |= (1u << o);
            ++n_tails;
        }
    }

    int32_t pair_o0 = -1;
    int32_t pair_o1 = -1;
    if (tot_chunks > n_aiv && n_tails >= 2 && full_chunks <= n_aiv) {
        if (aiv_find_paired_slot(tail_buckets, full_chunks, vid, n_aiv, pair_o0, pair_o1)) {
            aiv_assign_paired_chunks(tot_per_ch, width, vid, full_chunks, pair_o0, pair_o1, out);
            return;
        }
    }
    aiv_assign_linear_chunks(tot_per_ch, chunks_per_ch, width, vid, n_aiv, tot_chunks, out);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_p4_bin_and_publish(
    const GemmDesc& d, const CubeSlotPtrs& sp, const ScanCtx& ctx, int32_t vid, int32_t n_aiv)
{
    constexpr int32_t kCapPerCh = 16;
    int32_t hist[32];
    #pragma unroll
    for (int32_t o = 0; o < 32; ++o) hist[o] = 0;

    const int32_t n_local = (ctx.n_cand < 1024) ? ctx.n_cand : 1024;
    __ubuf__ int16_t* cnt_ub = ub_ptr<int16_t>(8192ULL);
    __ubuf__ int32_t* bin_ub = ub_ptr<int32_t>(8448ULL);
    int32_t overflow = (ctx.n_cand > 1024) ? 1 : 0;

    for (int32_t j = 0; j < n_local; ++j) {
        const int32_t oi = static_cast<int32_t>(ctx.cand_cols[j]);
        const int32_t c = hist[oi];
        if (c < kCapPerCh) bin_ub[oi * kCapPerCh + c] = ctx.cand_rows[j];
        else               overflow = 1;
        hist[oi] = c + 1;
    }
    hist[31] = overflow;

    __ubuf__ uint64_t* cnt64 = ub_ptr<uint64_t>(cnt_ub);
    for (int32_t o = 0; o < 32; o += 4) {
        cnt64[o >> 2] = static_cast<uint64_t>(static_cast<uint16_t>(hist[o]))
                      | (static_cast<uint64_t>(static_cast<uint16_t>(hist[o + 1])) << 16)
                      | (static_cast<uint64_t>(static_cast<uint16_t>(hist[o + 2])) << 32)
                      | (static_cast<uint64_t>(static_cast<uint16_t>(hist[o + 3])) << 48);
    }
    pipe_sync<PIPE_S, PIPE_MTE3, EVENT_ID1>();

    copy_ubuf_to_gm(sp.rescue_cnt + vid * 32, cnt_ub, 0, 1, 2, 0, 0);
    if (overflow == 0) {
        copy_ubuf_to_gm(sp.rescue_rows + static_cast<int64_t>(vid) * kCapPerCh,
                        bin_ub, 0, static_cast<uint16_t>(d.width), 2, 0,
                        static_cast<uint16_t>((n_aiv - 1) * 2));
    }
    if (n_aiv > 1) {
        ffts_cross_core_sync(PIPE_MTE3, (9u << 8) | (0u << 4) | 1u);
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_p4_build_gather_tables(
    const GemmDesc& d, int32_t n_aiv)
{
    __ubuf__ uint32_t* g_base = ub_ptr<uint32_t>(512ULL);
    __ubuf__ uint32_t* g_tail = ub_ptr<uint32_t>(1024ULL);
    __ubuf__ uint64_t* z64 = ub_ptr<uint64_t>(g_base);
    for (int32_t i = 0; i < 96; ++i) z64[i] = 0ULL;
    int32_t qb = 0;
    int32_t qs = 0;
    for (int32_t m2 = 0; m2 < d.w2; ++m2) {
        __ubuf__ uint32_t* dst = (m2 < 4) ? g_base : g_tail;
        int32_t& q = (m2 < 4) ? qb : qs;
        for (int32_t m1 = 0; m1 < d.w1; ++m1) {
            const uint32_t off = static_cast<uint32_t>(m1 * d.w2 + m2) * 4u;
            dst[q++] = off;
            dst[q++] = 256u + off;
            dst[q++] = 512u + off;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    if (n_aiv > 1) {
        wait_flag_dev(9);
    }
}

static __aicore__ __attribute__((always_inline)) inline bool aiv_p4_reduce_global_counts(
    const CubeSlotPtrs& sp, int32_t n_aiv, __ubuf__ int16_t* all_cnt, __ubuf__ int16_t* sum_cnt)
{
    const uint16_t cnt_blks = static_cast<uint16_t>(n_aiv * 2);
    copy_gm_to_ubuf(all_cnt, const_cast<__gm__ int16_t*>(sp.rescue_cnt), 0, 1, cnt_blks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    if (n_aiv == 1) {
        vadds(sum_cnt, all_cnt, static_cast<int16_t>(0), 1, 1, 1, 2, 2);
    } else {
        const int32_t h0 = n_aiv >> 1;
        const int32_t k0 = n_aiv - h0;
        vadd(sum_cnt, all_cnt, all_cnt + k0 * 32, static_cast<uint8_t>(h0), 1, 1, 1, 2, 2, 2);
        if (h0 < k0) {
            vadds(sum_cnt + h0 * 32, all_cnt + h0 * 32, static_cast<int16_t>(0), 1, 1, 1, 2, 2);
        }
        vec_fence();
        for (int32_t cur = k0; cur > 1; ) {
            const int32_t h = cur >> 1;
            const int32_t k = cur - h;
            vadd(sum_cnt, sum_cnt, sum_cnt + k * 32, static_cast<uint8_t>(h), 1, 1, 1, 2, 2, 2);
            vec_fence();
            cur = k;
        }
    }
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    return (sum_cnt[31] == 0);
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIV_SCHED_H_

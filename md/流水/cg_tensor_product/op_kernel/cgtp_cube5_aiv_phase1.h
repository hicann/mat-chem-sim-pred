/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIV_PHASE1_H_
#define CGTP_CUBE5_AIV_PHASE1_H_

#include "cgtp_common.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

static __aicore__ __attribute__((always_inline)) inline void aiv_build_path_gather_offs(
    __ubuf__ uint32_t* g_off, int32_t chunks,
    __ubuf__ int32_t* u_lo, __ubuf__ int32_t* u_oa, __ubuf__ int32_t* u_ob, __ubuf__ int32_t* u_oo)
{
    __ubuf__ uint64_t* g64 = ub_ptr<uint64_t>(g_off);
    g64[0] = (16ULL << 32);
    g64[1] = 32ULL | (48ULL << 32);
    g64[2] = 64ULL | (80ULL << 32);
    g64[3] = 96ULL | (112ULL << 32);
    pipe_sync<PIPE_S, PIPE_V, EVENT_ID0>();

    set_vector_mask(0ULL, 0xFFULL);
    __ubuf__ int32_t* gi = ub_ptr<int32_t>(g_off);
    for (int32_t b = 1; b < 8; ++b) {
        vec_adds(gi + b * 8, gi, b * 128, 1);
    }
    set_vector_mask(-1ULL, -1ULL);

    const uint8_t crep = static_cast<uint8_t>(chunks);
    vec_fill(u_oa, static_cast<int32_t>(0), crep);
    vec_fill(u_ob, static_cast<int32_t>(0), crep);
    vec_fill(u_lo, static_cast<int32_t>(-1), crep);
    vec_fill(u_oo, static_cast<int32_t>(0), crep);
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void aiv_gather_path_fields(
    const GemmDesc& d, int32_t chunks, __ubuf__ int32_t* p_ub, __ubuf__ uint32_t* g_off,
    __ubuf__ int32_t* u_lo, __ubuf__ int32_t* u_oa, __ubuf__ int32_t* u_ob, __ubuf__ int32_t* u_oo)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t p_addr = ub_addr(p_ub);
    for (int32_t c = 0; c < chunks; ++c) {
        const int32_t rem = d.P - c * 64;
        if (rem < 64) set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        const uint32_t base = p_addr + static_cast<uint32_t>(c * 64 * 16);
        vec_gather8(ub_ptr<uint32_t>(u_lo + c * 64), g_off, base, 1);
        vec_gather8(ub_ptr<uint32_t>(u_oa + c * 64), g_off, base + 4u, 1);
        vec_gather8(ub_ptr<uint32_t>(u_ob + c * 64), g_off, base + 8u, 1);
        vec_gather8(ub_ptr<uint32_t>(u_oo + c * 64), g_off, base + 12u, 1);
        if (rem < 64) set_vector_mask(-1ULL, -1ULL);
    }
    vec_fence();
}

static __aicore__ __attribute__((always_inline)) inline void aiv_collect_hit_paths(
    int32_t P, int32_t chunks, int32_t vid, const __ubuf__ uint64_t* m_lo, const __ubuf__ int32_t* u_oo,
    __ubuf__ int16_t* hit_p, __ubuf__ int16_t* hit_mo, int32_t& hit_cnt)
{
    for (int32_t c = 0; c < chunks; ++c) {
        uint64_t bits = m_lo[c];
        while (bits != 0ULL) {
            const int32_t b = __builtin_ctzll(bits);
            bits &= (bits - 1ULL);
            const int32_t p = (c << 6) + b;
            if (p >= P) break;
            if (hit_cnt < 64) {
                hit_p[hit_cnt]  = static_cast<int16_t>(p);
                hit_mo[hit_cnt] = static_cast<int16_t>(vid - u_oo[p]);
            }
            ++hit_cnt;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_eval_path_masks(
    int32_t chunks, int32_t vid, bool track_mine,
    __ubuf__ int32_t* u_lo, __ubuf__ int32_t* u_oa, __ubuf__ int32_t* u_ob, __ubuf__ int32_t* u_oo,
    __ubuf__ float* f_mx, __ubuf__ uint64_t* m_lo)
{
    __ubuf__ float*    f_lo = ub_ptr<float>(78080ULL);
    __ubuf__ float*    f_oo = ub_ptr<float>(79104ULL);
    __ubuf__ float*    f_hi = ub_ptr<float>(80128ULL);
    __ubuf__ float*    f_or = ub_ptr<float>(81152ULL);
    __ubuf__ uint64_t* m_hi = ub_ptr<uint64_t>(82688ULL);
    const uint8_t crep = static_cast<uint8_t>(chunks);

    vor(ub_ptr<uint16_t>(u_oa), ub_ptr<uint16_t>(u_oa), ub_ptr<uint16_t>(u_ob),
        static_cast<uint8_t>(chunks * 2), 1, 1, 1, 8, 8, 8);
    if (track_mine) { vec_i2f(f_lo, u_lo, crep); vec_i2f(f_oo, u_oo, crep); }
    vec_fence();
    vec_i2f(f_or, u_oa, crep);
    if (track_mine) vec_muls(f_hi, f_lo, 2.0f, crep);
    vec_fence();
    vec_abs(f_or, f_or, crep);
    if (track_mine) vec_adds(f_hi, f_hi, 1.0f, crep);
    vec_fence();
    for (int32_t c = 1; c < chunks; ++c) { vec_max(f_or, f_or, f_or + c * 64, 1); vec_fence(); }
    vec_max_val(f_mx, f_or);

    if (track_mine) {
        vec_add(f_hi, f_hi, f_oo, crep);
        vec_fence();
        float pivot = static_cast<float>(vid) + 0.5f;
        vec_cmp_lt(ub_ptr<uint8_t>(m_lo), f_oo, pivot, crep);
        vec_cmp_gt(ub_ptr<uint8_t>(m_hi), f_hi, pivot, crep);
        vec_fence();
        vec_and16(ub_ptr<uint16_t>(m_lo), ub_ptr<uint16_t>(m_lo), ub_ptr<uint16_t>(m_hi), 1);
    }
    pipe_sync<PIPE_V, PIPE_S, EVENT_ID0>();
}

static __aicore__ __attribute__((always_inline)) inline bool aiv_parse_paths_and_filter(
    const GemmDesc& d, int32_t vid, int32_t p_cap,
    __ubuf__ int32_t* p_ub, __ubuf__ int16_t* hit_p, __ubuf__ int16_t* hit_mo, int32_t& hit_cnt)
{
    dma_load<false>(p_ub, d.path, p_cap * 4);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    hit_cnt = 0;
    if (d.P > 256) {
        pipe_sync<PIPE_MTE2, PIPE_S, EVENT_ID0>();
        return false;
    }

    const bool track_mine = (vid < d.width);
    __ubuf__ uint32_t* g_off = ub_ptr<uint32_t>(73728ULL);
    __ubuf__ int32_t*  u_lo  = ub_ptr<int32_t>(73984ULL);
    __ubuf__ int32_t*  u_oa  = ub_ptr<int32_t>(75008ULL);
    __ubuf__ int32_t*  u_ob  = ub_ptr<int32_t>(76032ULL);
    __ubuf__ int32_t*  u_oo  = ub_ptr<int32_t>(77056ULL);
    __ubuf__ float*    f_mx  = ub_ptr<float>(82176ULL);
    __ubuf__ uint64_t* m_lo  = ub_ptr<uint64_t>(82432ULL);

    const int32_t chunks = (d.P + 63) >> 6;
    aiv_build_path_gather_offs(g_off, chunks, u_lo, u_oa, u_ob, u_oo);
    aiv_gather_path_fields(d, chunks, p_ub, g_off, u_lo, u_oa, u_ob, u_oo);
    aiv_eval_path_masks(chunks, vid, track_mine, u_lo, u_oa, u_ob, u_oo, f_mx, m_lo);
    if (f_mx[0] != 0.0f) return false;
    if (track_mine) aiv_collect_hit_paths(d.P, chunks, vid, m_lo, u_oo, hit_p, hit_mo, hit_cnt);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void aiv_sample_ab_norms(
    const GemmDesc& d, int64_t tile_start)
{
    __ubuf__ float* abs_a  = ub_ptr<float>(103424ULL);
    __ubuf__ float* abs_b  = ub_ptr<float>(120064ULL);
    __ubuf__ float* u_norm = ub_ptr<float>(169472ULL);
    __ubuf__ float* raw_a  = ub_ptr<float>(169728ULL);
    __ubuf__ float* raw_b  = ub_ptr<float>(171776ULL);
    __ubuf__ float* mx_out = ub_ptr<float>(173824ULL);

    const int64_t row0 = tile_start * CubeWsMap::kTileRows;
    const int32_t ns = static_cast<int32_t>((d.BN - row0 < 64) ? (d.BN - row0) : 64);

    set_vector_mask(-1ULL, -1ULL);
    vec_fill(raw_a, 0.0f, 8);
    vec_fill(raw_b, 0.0f, 8);
    vec_fill(u_norm, 0.0f, 1);
    pipe_sync<PIPE_V, PIPE_MTE2, EVENT_ID1>();

    dma_load<false>(raw_a, d.a + row0 * d.w1, ns * d.w1);
    dma_load<false>(raw_b, d.b + row0 * d.w2, ns * d.w2);
    pipe_sync<PIPE_MTE2, PIPE_V, EVENT_ID3>();

    const uint8_t ra = static_cast<uint8_t>((ns * d.w1 + 63) >> 6);
    const uint8_t rb = static_cast<uint8_t>((ns * d.w2 + 63) >> 6);
    vec_abs(abs_a, raw_a, ra);
    vec_abs(abs_b, raw_b, rb);
    vec_fence();

    int32_t na = static_cast<int32_t>(ra);
    int32_t nb = static_cast<int32_t>(rb);
    while (na > 1 || nb > 1) {
        if (na > 1) {
            const int32_t h = na >> 1;
            const int32_t k = na - h;
            vec_max(abs_a, abs_a, abs_a + k * 64, static_cast<uint8_t>(h));
            na = k;
        }
        if (nb > 1) {
            const int32_t h = nb >> 1;
            const int32_t k = nb - h;
            vec_max(abs_b, abs_b, abs_b + k * 64, static_cast<uint8_t>(h));
            nb = k;
        }
        vec_fence();
    }
    vec_max_val(mx_out + 8,  abs_a);
    vec_max_val(mx_out + 16, abs_b);
}

static __aicore__ __attribute__((always_inline)) inline int32_t aiv_collect_channel_paths(
    int32_t P, int32_t o, const __ubuf__ uint64_t* pq, __ubuf__ int16_t* hit_p, __ubuf__ int16_t* hit_mo)
{
    int32_t cnt = 0;
    for (int32_t p = 0; p < P; ++p) {
        const uint64_t q0 = pq[p * 2];
        const uint64_t q1 = pq[p * 2 + 1];
        const int32_t wo = 2 * static_cast<int32_t>(q0 & 0xFFFFFFFFULL) + 1;
        const int32_t oo = static_cast<int32_t>(q1 >> 32);
        if (o >= oo && o < oo + wo) {
            hit_p[cnt]  = static_cast<int16_t>(p);
            hit_mo[cnt] = static_cast<int16_t>(o - oo);
            ++cnt;
        }
    }
    return cnt;
}

static __aicore__ __attribute__((always_inline)) inline void aiv_load_weights_chunk(
    const GemmDesc& d, const __ubuf__ int16_t* hit_p, const __ubuf__ int16_t* hit_mo,
    int32_t c0, int32_t cc, uint32_t k_bytes, uint32_t dst_gap, __ubuf__ float* w_raw)
{
    bool strided_ok = (cc >= 2);
    int32_t p0_s = 0;
    int32_t step_s = 0;
    int32_t mo0_s = 0;
    if (strided_ok) {
        p0_s   = static_cast<int32_t>(hit_p[c0]);
        mo0_s  = static_cast<int32_t>(hit_mo[c0]);
        step_s = static_cast<int32_t>(hit_p[c0 + 1]) - p0_s;
        if (step_s <= 0) strided_ok = false;
        for (int32_t i = 1; i < cc && strided_ok; ++i) {
            if (static_cast<int32_t>(hit_p[c0 + i]) != p0_s + i * step_s ||
                static_cast<int32_t>(hit_mo[c0 + i]) != mo0_s) {
                strided_ok = false;
            }
        }
    }
    if (strided_ok) {
        const int64_t bidx = static_cast<int64_t>(p0_s) * d.lo + mo0_s;
        const uint32_t sgap = static_cast<uint32_t>(static_cast<int64_t>(step_s) * d.lo - 1LL) * k_bytes;
        copy_gm_to_ubuf_align_b32(w_raw, const_cast<__gm__ float*>(d.W + bidx * d.K),
                                  0, static_cast<uint16_t>(cc), k_bytes, 0, 0, sgap, dst_gap);
    } else {
        for (int32_t i = 0; i < cc; ++i) {
            const int64_t hp = static_cast<int64_t>(hit_p[c0 + i]);
            const int64_t bidx = hp * d.lo + static_cast<int32_t>(hit_mo[c0 + i]);
            copy_gm_to_ubuf_align_b32(w_raw + i * 64, const_cast<__gm__ float*>(d.W + bidx * d.K),
                                      0, 1, k_bytes, 0, 0, 0, 0);
        }
    }
    pipe_sync<PIPE_MTE2, PIPE_V, EVENT_ID1>();
}

static __aicore__ __attribute__((always_inline)) inline void aiv_reduce_weights_chunk(
    int32_t c0, int32_t cc, uint64_t k_mask, __ubuf__ float* w_hi, __ubuf__ float* w_comp,
    __ubuf__ float* w_meta, __ubuf__ float* w_nrm, __ubuf__ float* w_raw, __ubuf__ float* w_cbuf)
{
    __ubuf__ float* w_sq = ub_ptr<float>(40960ULL);
    __ubuf__ float* ts1  = ub_ptr<float>(49152ULL);
    __ubuf__ float* ts2  = ub_ptr<float>(57344ULL);
    __ubuf__ float* ts3  = ub_ptr<float>(65536ULL);

    set_vector_mask(0ULL, k_mask);
    vec_mul(w_sq, w_raw, w_raw, static_cast<uint8_t>(cc));
    vec_fence();
    set_vector_mask(-1ULL, -1ULL);
    vcadd(w_nrm, w_sq, static_cast<uint8_t>(cc), 1, 1, 8, false);
    vec_fence();

    const uint64_t cmask = (cc >= 64) ? ~0ULL : ((1ULL << cc) - 1ULL);
    set_vector_mask(0ULL, cmask);
    vec_sqrt(w_nrm, w_nrm, 1);
    vec_fence();
    vcadd(w_nrm + 64, w_nrm, 1, 1, 1, 8, false);
    vec_fence();

    set_vector_mask(0ULL, 1ULL);
    if (c0 == 0) vec_adds(w_meta, w_nrm + 64, 0.0f, 1);
    else         vec_add(w_meta, w_meta, w_nrm + 64, 1);

    set_vector_mask(0ULL, k_mask);
    for (int32_t cur = cc; cur > 1; ) {
        const int32_t h = cur >> 1;
        const int32_t k = cur - h;
        two_sum_vec(w_raw, w_cbuf, w_raw, w_raw + k * 64, w_cbuf + k * 64,
                    w_sq, ts1, ts2, ts3, static_cast<uint8_t>(h), true);
        cur = k;
    }
    if (c0 == 0) {
        vec_adds(w_hi, w_raw, 0.0f, 1);
        vec_adds(w_comp, w_cbuf, 0.0f, 1);
        vec_fence();
    } else {
        two_sum_vec(w_hi, w_comp, w_hi, w_raw, w_cbuf, w_sq, ts1, ts2, ts3, 1, true);
    }
    set_vector_mask(-1ULL, -1ULL);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_pack_channel_meta(
    int32_t cnt, const __ubuf__ int16_t* hit_p, const __ubuf__ int16_t* hit_mo, __ubuf__ float* w_meta)
{
    __ubuf__ int32_t* mi = ub_ptr<int32_t>(w_meta);
    __ubuf__ int16_t* pl = ub_ptr<int16_t>(w_meta + 8);
    int32_t common_mo = (cnt == 0) ? 0 : -1;
    int32_t is_ap = 0;
    int32_t p0 = 0;
    int32_t pstep = 0;
    if (cnt > 0 && cnt <= 64) {
        const int32_t m0 = static_cast<int32_t>(hit_mo[0]);
        bool same_mo = true;
        p0 = static_cast<int32_t>(hit_p[0]);
        if (cnt >= 2) {
            pstep = static_cast<int32_t>(hit_p[1]) - p0;
            is_ap = (pstep > 0) ? 1 : 0;
        }
        for (int32_t i = 0; i < cnt; ++i) {
            const int32_t pi = static_cast<int32_t>(hit_p[i]);
            if (static_cast<int32_t>(hit_mo[i]) != m0) same_mo = false;
            if (is_ap && pi != p0 + i * pstep) is_ap = 0;
            pl[i] = static_cast<int16_t>(pi);
        }
        if (same_mo) common_mo = m0;
    }
    mi[1] = cnt;
    mi[2] = common_mo;
    mi[3] = is_ap;
    mi[4] = p0;
    mi[5] = pstep;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_merge_channel_chunks(
    const GemmDesc& d, int32_t cnt, uint64_t k_mask, uint32_t k_bytes, uint32_t dst_gap,
    const __ubuf__ int16_t* hit_p, const __ubuf__ int16_t* hit_mo, __ubuf__ float* rec)
{
    __ubuf__ float* w_nrm  = ub_ptr<float>(5120ULL);
    __ubuf__ float* w_raw  = ub_ptr<float>(8192ULL);
    __ubuf__ float* w_cbuf = ub_ptr<float>(24576ULL);
    __ubuf__ float* w_sq   = ub_ptr<float>(40960ULL);
    for (int32_t c0 = 0; c0 < cnt; c0 += 64) {
        const int32_t cc = (cnt - c0 < 64) ? (cnt - c0) : 64;
        clear_ub_f32(w_sq, cc * 64);
        clear_ub_f32(w_cbuf, cc * 64);
        vec_fill(w_nrm, 0.0f, 1);
        aiv_load_weights_chunk(d, hit_p, hit_mo, c0, cc, k_bytes, dst_gap, w_raw);
        aiv_reduce_weights_chunk(c0, cc, k_mask, rec, rec + 64, rec + 128, w_nrm, w_raw, w_cbuf);
        if (c0 + 64 < cnt) pipe_sync<PIPE_V, PIPE_MTE2, EVENT_ID1>();
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_phase1_merge_weights(
    const GemmDesc& d, const CubeSlotPtrs& sp, int32_t W16,
    int32_t vid, int32_t n_aiv, int32_t sb_id, int64_t tile_start, int64_t tile_cnt,
    const __ubuf__ int32_t* p_ub, __ubuf__ int16_t* hit_p, __ubuf__ int16_t* hit_mo, int32_t hit_cnt)
{
    const uint64_t k_mask = (d.K < 64) ? ((1ULL << d.K) - 1ULL) : ~0ULL;
    const uint32_t k_bytes = static_cast<uint32_t>(d.K) * 4u;
    const uint32_t dst_gap = 8u - ((k_bytes + 31u) >> 5);
    const __ubuf__ uint64_t* pq = ub_cptr<uint64_t>(p_ub);
    __ubuf__ float* rec = ub_ptr<float>(4096ULL);

    for (int32_t o = vid; o < W16; o += n_aiv) {
        set_vector_mask(-1ULL, -1ULL);
        vec_fill(rec, 0.0f, 4);
        if (o >= d.width) {
            pipe_sync<PIPE_V, PIPE_MTE3, EVENT_ID0>();
            copy_ubuf_to_gm(sp.stage_w + o * 256, rec, 0, 1, 32, 0, 0);
            pipe_sync<PIPE_MTE3, PIPE_V, EVENT_ID0>();
            continue;
        }
        const int32_t cnt = (o == vid && hit_cnt <= 64)
            ? hit_cnt : aiv_collect_channel_paths(d.P, o, pq, hit_p, hit_mo);
        vec_fence();
        aiv_merge_channel_chunks(d, cnt, k_mask, k_bytes, dst_gap, hit_p, hit_mo, rec);
        pipe_sync<PIPE_V, PIPE_S, EVENT_ID2>();
        aiv_pack_channel_meta(cnt, hit_p, hit_mo, rec + 128);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(sp.stage_w + o * 256, rec, 0, 1, 32, 0, 0);
        if (o + n_aiv < W16) pipe_sync<PIPE_MTE3, PIPE_V, EVENT_ID2>();
    }
    if (n_aiv > 1) ffts_cross_core_sync(PIPE_MTE3, (8u << 8) | (0u << 4) | 1u);
    if (sb_id == 0 && tile_cnt > 0) aiv_sample_ab_norms(d, tile_start);
    if (n_aiv > 1) wait_flag_dev(8);
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIV_PHASE1_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_SCALAR_SCAN_H_
#define CGTP_SCALAR_SCAN_H_

#include "cgtp_common.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

__aicore__ inline uint32_t prefetch_one_side_row(
    __gm__ const float* gm, __ubuf__ float* dst, int32_t slot, int64_t rn,
    int32_t w, uint32_t bytes_w, int64_t tot_elems, bool is_aligned)
{
    const int64_t elem = rn * w;
    const int64_t base = elem & ~7LL;
    if (is_aligned && base + 16LL <= tot_elems) {
        copy_gm_to_ubuf(dst + slot, const_cast<__gm__ float*>(gm + base), 0, 1, 2, 0, 0);
        return static_cast<uint32_t>(slot + static_cast<int32_t>(elem - base)) * 4u;
    }
    copy_gm_to_ubuf_align_b32(dst + slot, const_cast<__gm__ float*>(gm + elem), 0, 1, bytes_w, 0, 0, 0, 0);
    return static_cast<uint32_t>(slot) * 4u;
}

__aicore__ inline bool prefetch_rescue_rows(
    __gm__ const float* a_gm, __gm__ const float* b_gm,
    int64_t BN, int32_t w1, int32_t w2,
    const __ubuf__ int32_t* row_ids, int32_t count,
    __ubuf__ float* a_dst, __ubuf__ float* b_dst,
    __ubuf__ uint32_t* a_offs, __ubuf__ uint32_t* b_offs)
{
    const bool a_al = (reinterpret_cast<uint64_t>(a_gm) & 31ULL) == 0ULL;
    const bool b_al = (reinterpret_cast<uint64_t>(b_gm) & 31ULL) == 0ULL;
    const bool shared_layout = a_al && b_al && (w1 == w2);
    const int64_t tot_a = BN * static_cast<int64_t>(w1);
    const int64_t tot_b = BN * static_cast<int64_t>(w2);
    const int64_t fast_row_lim = (tot_a > 16LL) ? safe_div_i64(tot_a - 16LL, static_cast<int64_t>(w1)) : -1LL;
    const uint32_t b1 = static_cast<uint32_t>(w1) * 4u;
    const uint32_t b2 = static_cast<uint32_t>(w2) * 4u;

    for (int32_t idx = 0; idx < count; ++idx) {
        const int64_t rn = static_cast<int64_t>(row_ids[idx]);
        const int32_t slot = idx * 16;
        if (shared_layout && rn <= fast_row_lim) {
            const int64_t elem = rn * w1;
            const int64_t base = elem & ~7LL;
            copy_gm_to_ubuf(a_dst + slot, const_cast<__gm__ float*>(a_gm + base), 0, 1, 2, 0, 0);
            copy_gm_to_ubuf(b_dst + slot, const_cast<__gm__ float*>(b_gm + base), 0, 1, 2, 0, 0);
            a_offs[idx] = static_cast<uint32_t>(slot + static_cast<int32_t>(elem - base)) * 4u;
            continue;
        }
        a_offs[idx] = prefetch_one_side_row(a_gm, a_dst, slot, rn, w1, b1, tot_a, a_al);
        b_offs[idx] = prefetch_one_side_row(b_gm, b_dst, slot, rn, w2, b2, tot_b, b_al);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    return shared_layout;
}

__aicore__ inline float eval_mo_bilinear_scalar(
    const __ubuf__ float* wmo, const __ubuf__ float* a_ub, const __ubuf__ float* b_ub,
    int32_t oa, int32_t ob, int32_t w1, int32_t w2)
{
    float acc = 0.0f;
    #pragma nounroll
    for (int32_t m1 = 0; m1 < w1; ++m1) {
        float dot_b = 0.0f;
        #pragma nounroll
        for (int32_t m2 = 0; m2 < w2; ++m2) {
            dot_b += wmo[m1 * w2 + m2] * b_ub[ob + m2];
        }
        acc += dot_b * a_ub[oa + m1];
    }
    return acc;
}

__aicore__ inline void eval_single_row_scalar(
    const GemmDesc& d, int64_t row,
    __ubuf__ int32_t* p_ub, __ubuf__ float* a_ub, __ubuf__ float* b_ub,
    __ubuf__ float* o_ub, __ubuf__ float* w_ub)
{
    dma_load<false>(a_ub, d.a + row * d.w1, d.w1);
    dma_load<false>(b_ub, d.b + row * d.w2, d.w2);
    pipe_sync<PIPE_MTE2, PIPE_S, EVENT_ID1>();
    #pragma nounroll
    for (int32_t o = 0; o < d.width; ++o) o_ub[o] = 0.0f;
    for (int32_t p = 0; p < d.P; ++p) {
        dma_load<false>(p_ub, d.path + p * 4, 4);
        dma_load<false>(w_ub, d.W + static_cast<int64_t>(p) * d.w_stride, d.w_stride);
        pipe_sync<PIPE_MTE2, PIPE_S, EVENT_ID2>();
        const int32_t wo = 2 * p_ub[0] + 1;
        const int32_t oa = p_ub[1];
        const int32_t ob = p_ub[2];
        const int32_t oo = p_ub[3];
        for (int32_t mo = 0; mo < wo; ++mo) {
            o_ub[oo + mo] += eval_mo_bilinear_scalar(w_ub + mo * d.K, a_ub, b_ub, oa, ob, d.w1, d.w2);
        }
    }
    pipe_sync<PIPE_S, PIPE_MTE3, EVENT_ID1>();
    dma_store(d.out + row * d.width, o_ub, d.width);
    pipe_sync<PIPE_MTE3, PIPE_S, EVENT_ID1>();
}

static __aicore__ __attribute__((noinline)) void cold_tile_scalar_fallback(
    const GemmDesc& d, int64_t tile_start, int64_t tile_cnt, int32_t sb_id)
{
    __ubuf__ int32_t* p_ub = ub_ptr<int32_t>(0ULL);
    __ubuf__ float*   a_ub = ub_ptr<float>(4608ULL);
    __ubuf__ float*   b_ub = ub_ptr<float>(4864ULL);
    __ubuf__ float*   o_ub = ub_ptr<float>(5120ULL);
    __ubuf__ float*   w_ub = ub_ptr<float>(6144ULL);
    for (int64_t ti = 0; ti < tile_cnt; ++ti) {
        const int64_t m0 = (tile_start + ti) * CubeWsMap::kTileRows + static_cast<int64_t>(sb_id) * 128;
        const int64_t m1 = (m0 + 128 < d.BN) ? (m0 + 128) : d.BN;
        for (int64_t n = m0; n < m1; ++n) {
            eval_single_row_scalar(d, n, p_ub, a_ub, b_ub, o_ub, w_ub);
        }
    }
}

__aicore__ inline float eval_channel_dot_scalar(
    const GemmDesc& d, const __ubuf__ int32_t* p_ub,
    const __ubuf__ float* a_ub, const __ubuf__ float* b_ub,
    __ubuf__ float* w_ub, int32_t target_col)
{
    float total = 0.0f;
    for (int32_t p = 0; p < d.P; ++p) {
        const int32_t base4 = p << 2;
        const int32_t wo = (p_ub[base4] << 1) + 1;
        const int32_t oo = p_ub[base4 + 3];
        const int32_t mo = target_col - oo;
        if (mo < 0 || mo >= wo) continue;
        const int32_t oa = p_ub[base4 + 1];
        const int32_t ob = p_ub[base4 + 2];
        const int64_t w_idx = (static_cast<int64_t>(p) * d.lo + mo) * d.K;
        copy_gm_to_ubuf_align_b32(w_ub, const_cast<__gm__ float*>(d.W + w_idx),
                                  0, 1, static_cast<uint32_t>(d.K) << 2, 0, 0, 0, 0);
        pipe_sync<PIPE_MTE2, PIPE_S, EVENT_ID2>();
        total += eval_mo_bilinear_scalar(w_ub, a_ub, b_ub, oa, ob, d.w1, d.w2);
    }
    return total;
}

static __aicore__ __attribute__((noinline)) void cold_rescue_scalar_fallback(
    const GemmDesc& d, int32_t p_cap, int32_t n_cand,
    const __ubuf__ int32_t* cand_rows, const __ubuf__ int16_t* cand_cols)
{
    __ubuf__ int32_t* p_ub = ub_ptr<int32_t>(0ULL);
    __ubuf__ float*   a_ub = ub_ptr<float>(4096ULL);
    __ubuf__ float*   b_ub = ub_ptr<float>(4352ULL);
    __ubuf__ float*   w_ub = ub_ptr<float>(4608ULL);
    __ubuf__ float*   o_ub = ub_ptr<float>(8192ULL);

    copy_gm_to_ubuf_align_b32(p_ub, const_cast<__gm__ int32_t*>(d.path),
                              0, 1, static_cast<uint32_t>(p_cap) << 4, 0, 0, 0, 0);
    pipe_sync<PIPE_MTE2, PIPE_S, EVENT_ID0>();

    for (int32_t j = 0; j < n_cand; ++j) {
        const int64_t rn = static_cast<int64_t>(cand_rows[j]);
        const int32_t ro = static_cast<int32_t>(cand_cols[j]);
        copy_gm_to_ubuf_align_b32(a_ub, const_cast<__gm__ float*>(d.a + rn * d.w1),
                                  0, 1, static_cast<uint32_t>(d.w1) << 2, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(b_ub, const_cast<__gm__ float*>(d.b + rn * d.w2),
                                  0, 1, static_cast<uint32_t>(d.w2) << 2, 0, 0, 0, 0);
        pipe_sync<PIPE_MTE2, PIPE_S, EVENT_ID1>();
        o_ub[0] = eval_channel_dot_scalar(d, p_ub, a_ub, b_ub, w_ub, ro);
        pipe_sync<PIPE_S, PIPE_MTE3, EVENT_ID1>();
        copy_ubuf_to_gm_align_b32(d.out + rn * d.width + ro, o_ub, 0, 1, 4u, 0, 0, 0, 0);
        pipe_sync<PIPE_MTE3, PIPE_S, EVENT_ID1>();
    }
}

struct ScanCtx {
    static constexpr int32_t kMaxCands = 1152;
    __ubuf__ float*    y_buf;
    __ubuf__ uint64_t* cmp_bits;
    __ubuf__ float*    bit_f32;
    __ubuf__ uint64_t* word_bits;
    __ubuf__ float*    row_norm[4];
    const __ubuf__ float* w_norm;
    __ubuf__ int32_t*  cand_rows;
    __ubuf__ int16_t*  cand_cols;
    float              tile_max_th[4];
    uint32_t           recip_width;
    bool               use_sq;
    bool               small_w;
    int32_t            n_cand;
};

static __aicore__ __attribute__((always_inline)) inline void record_cancel_entry(
    ScanCtx& ctx, int64_t row_id, int32_t col_id)
{
    if (ctx.n_cand < ScanCtx::kMaxCands) {
        const int32_t idx = ctx.n_cand;
        ctx.cand_rows[idx] = static_cast<int32_t>(row_id);
        ctx.cand_cols[idx] = static_cast<int16_t>(col_id);
        ctx.n_cand = idx + 1;
    }
}

static __aicore__ __attribute__((always_inline)) inline void decode_cancel_word(
    ScanCtx& ctx, int32_t word_idx, int64_t row_base, int32_t ne,
    int32_t width, const __ubuf__ float* r_norm)
{
    for (uint64_t mask = ctx.cmp_bits[word_idx]; mask != 0ULL; mask &= (mask - 1ULL)) {
        const int32_t flat = (word_idx << 6) + __builtin_ctzll(mask);
        if (flat >= ne) return;
        int32_t r = static_cast<int32_t>((static_cast<uint32_t>(flat) * ctx.recip_width) >> 16);
        int32_t o = flat - r * width;
        while (o >= width) { ++r; o -= width; }
        while (o < 0)      { --r; o += width; }
        if (ctx.y_buf[flat] < r_norm[r] * ctx.w_norm[o]) {
            record_cancel_entry(ctx, row_base + r, o);
        }
    }
}

static __aicore__ __attribute__((noinline)) void scan_output_tile_sync(
    const GemmDesc& d, ScanCtx& ctx, int64_t row_base, int32_t nrows,
    int32_t ring_slot, float tile_th)
{
    const int32_t ne = nrows * d.width;
    const int32_t nw = (ne + 63) >> 6;
    const uint8_t nr = static_cast<uint8_t>(nw);

    if (!ctx.small_w) {
        pipe_sync<PIPE_V, PIPE_MTE2, EVENT_ID3>();
    }
    dma_load<false>(ctx.y_buf, d.out + row_base * d.width, ne);
    pipe_sync<PIPE_MTE2, PIPE_V, EVENT_ID3>();

    set_vector_mask(-1ULL, -1ULL);
    if (ctx.use_sq) vec_mul(ctx.y_buf, ctx.y_buf, ctx.y_buf, nr);
    else            vec_abs(ctx.y_buf, ctx.y_buf, nr);
    vec_fence();
    vec_cmp_lt(ub_ptr<uint8_t>(ctx.cmp_bits), ctx.y_buf, tile_th, nr);
    pipe_sync<PIPE_V, PIPE_S, EVENT_ID3>();

    bool any_hit = false;
    const __ubuf__ float* r_norm = ctx.row_norm[ring_slot];
    for (int32_t w = 0; w < nw; ++w) {
        if (ctx.cmp_bits[w] == 0ULL) continue;
        any_hit = true;
        decode_cancel_word(ctx, w, row_base, ne, d.width, r_norm);
    }
    if (any_hit) {
        if (ctx.small_w) {
            pipe_sync<PIPE_S, PIPE_MTE2, EVENT_ID3>();
        } else {
            pipe_sync<PIPE_S, PIPE_V, EVENT_ID3>();
        }
    }
}

__aicore__ inline void run_general_fallback(
    __gm__ const float* a_gm, __gm__ const float* b_gm, __gm__ const float* W_gm,
    __gm__ const int32_t* path_gm, __gm__ float* out_gm,
    int64_t BN, const PackedDims& pd)
{
    const int64_t vid = static_cast<int64_t>(get_block_idx()) * 2 + static_cast<int64_t>(get_subblockid());
    const int64_t nvec = static_cast<int64_t>(get_block_num()) * 2;
    int64_t per_core = ceil_div_i64(BN, nvec);
    if (nvec > 1) per_core = (per_core + 63) & ~63LL;
    const int64_t row_lo = vid * per_core;
    if (row_lo >= BN) {
        all_fence();
        return;
    }
    const int64_t row_hi = (row_lo + per_core < BN) ? (row_lo + per_core) : BN;
    GemmDesc d;
    d.a = a_gm; d.b = b_gm; d.W = W_gm; d.path = path_gm; d.out = out_gm;
    d.BN = BN; d.w1 = pd.w1; d.w2 = pd.w2; d.K = pd.w1 * pd.w2;
    d.P = pd.P; d.lo = pd.lo; d.width = pd.width; d.w_stride = pd.lo * d.K;

    __ubuf__ int32_t* p_ub = ub_ptr<int32_t>(0ULL);
    __ubuf__ float*   a_ub = ub_ptr<float>(36864ULL);
    __ubuf__ float*   b_ub = ub_ptr<float>(37120ULL);
    __ubuf__ float*   o_ub = ub_ptr<float>(37376ULL);
    __ubuf__ float*   w_ub = ub_ptr<float>(41472ULL);

    for (int64_t row = row_lo; row < row_hi; ++row) {
        eval_single_row_scalar(d, row, p_ub, a_ub, b_ub, o_ub, w_ub);
    }
    all_fence();
}

#endif // __DAV_C220_VEC__

} // namespace cgtp_v4_ns

#endif  // CGTP_SCALAR_SCAN_H_

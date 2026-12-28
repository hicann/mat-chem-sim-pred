/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_WIDE_GEN_H_
#define COALESCE_WIDE_GEN_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline void wide_gen_prefix_sum_grp(__ubuf__ float* gP, __ubuf__ float* hP,
                                               __ubuf__ float* bufA, __ubuf__ uint8_t* mF,
                                               __ubuf__ uint32_t* idx4, __ubuf__ uint32_t* grpU)
{
    __ubuf__ float* gF = gP + 128;
    __ubuf__ float* hF = hP + 128;
    vector_dup(bufA, 1.0f, 8, 1, 1, 8, 0);
    set_cmpmask(gP);
    pipe_barrier(PIPE_V);
    vsel(gF, bufA, mF, 8, 1, 1, 1, 8, 8, 8, 1);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 1ULL);
    vector_dup(gF, 0.0f, 1, 1, 1, 8, 0);
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    auto* h32 = reinterpret_cast<__ubuf__ uint32_t*>(hF);
    vgather(h32, idx4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(gF - 1)), 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gF, gF, hF, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(h32, idx4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(gF - 2)), 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gF, gF, hF, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(h32, idx4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(gF - 4)), 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gF, gF, hF, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(hF, gF, gF - 8, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gF, hF, hF - 16, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(hF, gF, gF - 32, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gF, hF, hF - 64, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(hF, gF, gF - 128, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gF + 256, hF + 256, hF, 4, 1, 1, 1, 8, 8, 8);
    vadds(gF, hF, 0.0f, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(grpU), gF, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void wide_gen_bid0_emit_inv(__gm__ int32_t* inverse, int32_t k)
{
    wide_gen_prefix_sum_grp(ub<float>(26880), ub<float>(29440), ub<float>(14592),
                            ub<uint8_t>(32768), ub<uint32_t>(22784), ub<uint32_t>(39168));
    if (k < 512) { pad_tail<512>(ub<float>(12544), k, -3.4e38f); }
    __ubuf__ float* p2 = rsort<512>(ub<float>(14592), ub<float>(18688), ub<float>(12544), ub<uint32_t>(39168));
    ext_idx<512>(ub<uint32_t>(37120), p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(inverse, ub<int32_t>(37120), 0, 1, static_cast<uint32_t>(k * 4), 0, 0, 0, 0);
}

__aicore__ inline void wide_gen_bid0(__gm__ int32_t* inverse, __gm__ int32_t* outSrc, __gm__ int32_t* outDst,
                                     int32_t k, int32_t kp, int32_t nodes)
{
    __ubuf__ float* scP = ub<float>(4096);
    __ubuf__ float* sc = scP + 8;
    iota_dual_fast<512>(ub<uint32_t>(10496), ub<float>(24832));
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(scP, 3.4e38f, 1, 1, 1, 8, 0);
    set_vector_mask(-1ULL, -1ULL);
    vmuls(ub<int32_t>(22784), ub<int32_t>(10496), 4, 8, 1, 1, 8, 8);
    vector_dup(ub<float>(26880), 0.0f, 2, 1, 1, 8, 0);
    vector_dup(ub<float>(29440), 0.0f, 2, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(35072), 0U, 8, 1, 1, 8, 0);
    build_neg_keys_512_full(sc, ub<float>(6400), ub<float>(8448), ub<int32_t>(0), ub<int32_t>(2048), k, nodes);
    __ubuf__ float* props = rsort<512>(ub<float>(14592), ub<float>(18688), sc, ub<uint32_t>(24832));
    ext_idx<512>(ub<uint32_t>(12544), props);
    ext_val<512>(sc, props);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(14592), ub<uint32_t>(22784), 4124U, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpv_ne(ub<uint8_t>(32768), sc, ub<float>(14592), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(ub<float>(14592), ub<float>(12544), -4.0f, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(ub<int32_t>(14592), ub<float>(14592), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(ub<uint32_t>(35072), ub<uint32_t>(14592), ub<uint32_t>(32768), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(41216), ub<uint32_t>(35072), 0U, 8, 8);
    vgather(ub<uint32_t>(43264), ub<uint32_t>(35072), 2048U, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(outSrc, ub<int32_t>(41216), 0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, ub<int32_t>(43264), 0, 1, static_cast<uint32_t>(kp * 4), 0, 0, 0, 0);
    wide_gen_bid0_emit_inv(inverse, k);
}

__aicore__ inline int32_t wide_gen_popcount_prefix(const uint64_t* mw, int32_t pos)
{
    const int32_t w = pos >> 6;
    const int32_t b = pos & 63;
    int32_t acc = 0;
    for (int32_t wi = 0; wi < w; ++wi) { acc += static_cast<int32_t>(bcnt1(mw[wi])); }
    if (b > 0) { acc += static_cast<int32_t>(bcnt1(mw[w] & ((1ULL << b) - 1ULL))); }
    return acc;
}

__aicore__ inline int32_t wide_gen_advance_to_head(const uint64_t* mw, int32_t pos, int32_t limit)
{
    while (pos < limit && ((mw[pos >> 6] >> (pos & 63)) & 1ULL) == 0ULL) { ++pos; }
    return pos;
}

__aicore__ inline int32_t wide_gen_filter_half(int32_t halfId, int32_t k, int32_t nodes)
{
    __ubuf__ float* scP = ub<float>(4096);
    __ubuf__ float* sc = scP + 8;
    float midF = static_cast<float>((nodes * 5) / 9);
    iota_i32_fast<512>(ub<uint32_t>(10496));
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(scP, 3.4e38f, 1, 1, 1, 8, 0);
    set_vector_mask(-1ULL, -1ULL);
    vmuls(ub<int32_t>(22784), ub<int32_t>(10496), 4, 8, 1, 1, 8, 8);
    vector_dup(ub<float>(33024), -3.4e38f, 8, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(35072), 0U, 8, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(ub<float>(6400), ub<int32_t>(0), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (halfId == 0) { vcmpvs_lt(ub<uint8_t>(32000), ub<float>(6400), midF, 8, 1, 1, 8, 8); }
    else { vcmpvs_ge(ub<uint8_t>(32000), ub<float>(6400), midF, 8, 1, 1, 8, 8); }
    vmuls(sc, ub<float>(6400), -static_cast<float>(nodes), 8, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vconv_s322f32(ub<float>(8448), ub<int32_t>(2048), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(sc, sc, ub<float>(8448), 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(ub<uint32_t>(33024), reinterpret_cast<__ubuf__ uint32_t*>(sc), ub<uint32_t>(32000), 1, 1, 0, 8, 8);
    vreducev2(ub<uint32_t>(35072), ub<uint32_t>(10496), ub<uint32_t>(32000), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    return static_cast<int32_t>(get_rsvd_cnt());
}

template <int32_t N, uint8_t REP>
__aicore__ inline void wide_gen_sort_mark_ne()
{
    __ubuf__ float* sc = ub<float>(4096) + 8;
    __ubuf__ float* p2 = rsort<N>(ub<float>(14592), ub<float>(18688), ub<float>(33024), ub<uint32_t>(35072));
    ext_idx<N>(ub<uint32_t>(12544), p2);
    ext_val<N>(sc, p2);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(14592), ub<uint32_t>(22784), 4124U, 8, REP);
    pipe_barrier(PIPE_V);
    vcmpv_ne(ub<uint8_t>(32768), sc, ub<float>(14592), REP, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void wide_gen_stream_fallback(__gm__ const float* attr, __gm__ float* outAttr,
                                                const uint64_t* mw, int32_t aR0, int32_t aR1, int32_t gCur)
{
    static constexpr uint16_t DBLK = 32;
    __ubuf__ uint32_t* ord = ub<uint32_t>(12544);
    __ubuf__ float* aa = ub<float>(45312);
    for (int32_t k = aR0; k < aR1; )
    {
        int32_t q = wide_gen_advance_to_head(mw, k + 1, aR1);
        auto* p0 = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(ord[k]) << 8));
        copy_gm_to_ubuf(aa, p0, 0, 1, DBLK, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        for (int32_t kk = k + 1; kk < q; ++kk)
        {
            auto* pk = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(ord[kk]) << 8));
            copy_gm_to_ubuf(aa + 256, pk, 0, 1, DBLK, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            vadd(aa, aa, aa + 256, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(outAttr + (gCur << 8), aa, 0, 1, DBLK, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        ++gCur;
        k = q;
    }
}

__aicore__ inline void wide_gen_sum_dups(__ubuf__ float* aa, int32_t base, int32_t len, uint64_t m, uint64_t dups)
{
    uint64_t d1 = dups;
    while (d1 != 0ULL)
    {
        int32_t nd = __builtin_ctzll(d1);
        int32_t q = nd + 1;
        while (q < len && ((m >> q) & 1ULL) == 0ULL) { ++q; }
        int32_t hd = base + nd - 1;
        for (int32_t kk = nd; kk < q; ++kk)
        {
            vadd(aa + (hd << 8), aa + (hd << 8), aa + ((base + kk) << 8), 4, 1, 1, 1, 8, 8, 8);
            if (kk + 1 < q) { pipe_barrier(PIPE_V); }
        }
        d1 &= (q < 64) ? (~0ULL << q) : 0ULL;
    }
}

__aicore__ inline void wide_gen_reduce_and_emit(__gm__ float* outAttr, __ubuf__ float* aa,
                                                int32_t aR0, int32_t curS, int32_t len,
                                                uint64_t m, uint64_t dups, int32_t& gCur)
{
    static constexpr uint16_t DBLK = 32;
    const int32_t base = curS - aR0;
    if (dups == 0ULL)
    {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(outAttr + (gCur << 8), aa + (base << 8), 0, 1, static_cast<uint16_t>(len * DBLK), 0, 0);
        gCur += len;
        return;
    }
    wide_gen_sum_dups(aa, base, len, m, dups);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    int32_t cur = 0;
    uint64_t d2 = dups;
    while (cur < len)
    {
        int32_t nd = (d2 != 0ULL) ? __builtin_ctzll(d2) : len;
        int32_t run = nd - cur;
        if (run > 0)
        {
            copy_ubuf_to_gm(outAttr + (gCur << 8), aa + ((base + cur) << 8), 0, 1,
                            static_cast<uint16_t>(run * DBLK), 0, 0);
            gCur += run;
        }
        if (nd >= len) { break; }
        int32_t q = nd + 1;
        while (q < len && ((m >> q) & 1ULL) == 0ULL) { ++q; }
        cur = q;
        d2 &= (q < 64) ? (~0ULL << q) : 0ULL;
    }
}

__aicore__ inline void wide_gen_pipelined_emit(__gm__ const float* attr, __gm__ float* outAttr,
                                               const uint64_t* mw, int32_t aR0, int32_t aR1, int32_t gCur)
{
    static constexpr int32_t CH = 32;
    __ubuf__ uint32_t* ord = ub<uint32_t>(12544);
    __ubuf__ float* aa = ub<float>(45312);
    const __ubuf__ uint64_t* o64 = reinterpret_cast<const __ubuf__ uint64_t*>(ord);
    int32_t curS = aR0;
    int32_t curE = wide_gen_advance_to_head(mw, (curS + CH < aR1) ? (curS + CH) : aR1, aR1);
    load_rows_d256(aa, attr, ord, o64, aR0, curS, curE);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    int32_t evCur = 0;
    while (curS < aR1)
    {
        int32_t nxtS = curE;
        int32_t nxtE = aR1;
        if (nxtS < aR1)
        {
            nxtE = wide_gen_advance_to_head(mw, (nxtS + CH < aR1) ? (nxtS + CH) : aR1, aR1);
            load_rows_d256(aa, attr, ord, o64, aR0, nxtS, nxtE);
            if (evCur == 0) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
            else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        }
        if (evCur == 0) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        const int32_t len = curE - curS;
        const int32_t w = curS >> 6;
        const int32_t b = curS & 63;
        uint64_t m = mw[w] >> b;
        if (b != 0 && w + 1 < 8) { m |= (mw[w + 1] << (64 - b)); }
        uint64_t valid = (len >= 64) ? ~0ULL : ((1ULL << len) - 1ULL);
        wide_gen_reduce_and_emit(outAttr, aa, aR0, curS, len, m, (~m) & valid, gCur);
        curS = nxtS;
        curE = nxtE;
        evCur ^= 1;
    }
}

__aicore__ inline bool wide_gen_needs_stream(const uint64_t* mw, int32_t aR0, int32_t aR1)
{
    if (aR1 - aR0 > 90) { return true; }
    for (int32_t cs = aR0; cs < aR1; )
    {
        int32_t ce = wide_gen_advance_to_head(mw, (cs + 32 < aR1) ? (cs + 32) : aR1, aR1);
        if (ce - cs > 64) { return true; }
        cs = ce;
    }
    return false;
}

__aicore__ inline void wide_gen_bkt_worker(__gm__ const float* attr, __gm__ float* outAttr,
                                           int32_t ab, int32_t k, int32_t kp, int32_t nodes)
{
    const int32_t halfId = (ab >= 5) ? 1 : 0;
    const int32_t hc = (halfId == 0) ? 5 : 4;
    const int32_t hb = (halfId == 0) ? ab : (ab - 5);
    const int32_t hCnt = wide_gen_filter_half(halfId, k, nodes);
    if (hCnt == 0) { return; }
    if (halfId == 0 && hCnt <= 320) { wide_gen_sort_mark_ne<320, 5>(); }
    else if (halfId == 1 && hCnt <= 256) { wide_gen_sort_mark_ne<256, 4>(); }
    else { wide_gen_sort_mark_ne<512, 8>(); }
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    __ubuf__ const uint64_t* mf64 = ub<const uint64_t>(32768);
    uint64_t mw[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int32_t wi = 0; wi < ((hCnt + 63) >> 6); ++wi) { mw[wi] = mf64[wi]; }
    const int32_t gBase = (halfId == 0) ? 0 : (kp - wide_gen_popcount_prefix(mw, hCnt));
    const int32_t r0 = safe_div_i32(hCnt * hb, hc);
    const int32_t r1 = safe_div_i32(hCnt * (hb + 1), hc);
    int32_t aR0 = wide_gen_advance_to_head(mw, r0, r1);
    int32_t aR1 = (aR0 < r1) ? ((r1 < hCnt) ? wide_gen_advance_to_head(mw, r1, hCnt) : r1) : aR0;
    if (aR0 >= aR1) { return; }
    int32_t gCur = gBase + wide_gen_popcount_prefix(mw, aR0);
    if (wide_gen_needs_stream(mw, aR0, aR1)) { wide_gen_stream_fallback(attr, outAttr, mw, aR0, aR1, gCur); return; }
    wide_gen_pipelined_emit(attr, outAttr, mw, aR0, aR1, gCur);
}

__aicore__ inline void g71c_wide_gen_d256_5b_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    static constexpr int32_t NA = 9;
    static constexpr int32_t PFA = 57;
    const int32_t bid = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
    const int32_t k = meta_K(meta);
    const int32_t kp = meta_Kp(meta);
    const int32_t nodes = meta_nodes(meta);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    copy_src_dst_to_ub(src, dst, 2048U, k);
    if (bid == 0) { wide_gen_bid0(inverse, outSrc, outDst, k, kp, nodes); return; }

    const int32_t ab = bid - 1;
    int32_t p0 = (k * ab) / NA;
    int32_t pn = (k * (ab + 1)) / NA - p0;
    if (pn > PFA) { pn = PFA; }
    if (pn > 0)
    {
        copy_gm_to_ubuf(ub<float>(137472), const_cast<__gm__ float*>(attr + (p0 << 8)), 0, 1,
                        static_cast<uint16_t>(pn * 32), 0, 0);
    }
    wide_gen_bkt_worker(attr, outAttr, ab, k, kp, nodes);
}

}  // namespace g71c

#endif  // COALESCE_WIDE_GEN_H_

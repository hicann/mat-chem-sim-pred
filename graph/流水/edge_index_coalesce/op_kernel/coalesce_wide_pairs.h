/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_WIDE_PAIRS_H_
#define COALESCE_WIDE_PAIRS_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline void wide_pairs_bid0(__gm__ int32_t* inverse, __gm__ const float* attr,
                                       __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
                                       int32_t k, int32_t kp, int32_t nodes)
{
    static constexpr int32_t PFI = 50;
    static constexpr uint16_t DBLK = 32;
    int32_t pn = (PFI < k) ? PFI : k;
    if (pn > 0)
    {
        copy_gm_to_ubuf(ub<float>(46080), const_cast<__gm__ float*>(attr), 0, 1,
                        static_cast<uint16_t>(pn * DBLK), 0, 0);
    }
    iota_pair_negf_fast<512>(ub<uint32_t>(22528), ub<float>(24576));
    build_neg_keys_512_full(ub<float>(8192), ub<float>(4096), ub<float>(6144),
                            ub<int32_t>(0), ub<int32_t>(2048), k, nodes);
    __ubuf__ float* props = rsort<512>(ub<float>(14336), ub<float>(18432), ub<float>(8192), ub<uint32_t>(24576));
    ext_idx<512>(ub<uint32_t>(12288), props);
    ext_val<512>(ub<float>(8192), props);
    pipe_barrier(PIPE_V);
    vreducev2(ub<uint32_t>(14336), ub<uint32_t>(8192), ub<uint32_t>(8192), 8, 1, 1, 8, 0);
    vreducev2(ub<uint32_t>(18432), ub<uint32_t>(8192), ub<uint32_t>(8192), 8, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    vcmpv_ne(ub<uint8_t>(27648), ub<float>(14336), ub<float>(18432), 4, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    pipe_barrier(PIPE_V);
    if (k < 512) { pad_tail<512>(ub<float>(12288), k, -3.4e38f); }
    __ubuf__ float* p2 = rsort<512>(ub<float>(14336), ub<float>(18432), ub<float>(12288), ub<uint32_t>(22528));
    ext_idx<512>(ub<uint32_t>(32768), p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    if (mask_any(ub<uint8_t>(27648), kp) != 0ULL)
    {
        pipe_barrier(PIPE_MTE2);
        __ubuf__ uint32_t* idx0 = ub<uint32_t>(10240);
        for (int32_t i = 0; i < k; ++i) { idx0[i] = static_cast<uint32_t>(i); }
        ub_shell_sort(ub<int32_t>(0), ub<int32_t>(2048), idx0, k);
        ub_emit_all_gm_attr(ub<int32_t>(0), ub<int32_t>(2048), idx0, inverse, attr, outSrc, outDst, outAttr,
                            ub<int32_t>(32768), ub<int32_t>(34816), ub<int32_t>(36864),
                            ub<float>(46080), ub<float>(91136), k, 256, 32);
        return;
    }
    copy_ubuf_to_gm_align_b32(inverse, ub<int32_t>(32768), 0, 1, static_cast<uint32_t>(k * 4), 0, 0, 0, 0);
}

__aicore__ inline int32_t wide_pairs_count_before(int32_t bkt)
{
    if (bkt <= 0) { return 0; }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    const __ubuf__ uint64_t* p = ub<const uint64_t>(26624);
    int32_t edgesBefore = 0;
    for (int32_t wi = 0; wi < 8; wi += 4)
    {
        edgesBefore += static_cast<int32_t>(
            bcnt1(p[wi]) + bcnt1(p[wi + 1]) + bcnt1(p[wi + 2]) + bcnt1(p[wi + 3]));
    }
    return edgesBefore;
}

__aicore__ inline void wide_pairs_filter_bkt(int32_t bkt, int32_t k, int32_t loS, int32_t hiS,
                                             int32_t& bktCnt, int32_t& edgesBefore)
{
    iota_i32_fast<512>(ub<uint32_t>(10240));
    vector_dup(ub<float>(28672), -3.4e38f, 2, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(30720), 0U, 2, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(32768), 0U, 1, 1, 1, 8, 0);
    vmuls(ub<int32_t>(45056), ub<int32_t>(10240), 4, 1, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(ub<float>(4096), ub<int32_t>(0), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (k < 512) { pad_tail<512>(ub<float>(4096), k, 1.0e20f); }
    if (bkt > 0) { vcmpvs_lt(ub<uint8_t>(26624), ub<float>(4096), static_cast<float>(loS), 8, 1, 1, 8, 8); }
    vcmpvs_lt(ub<uint8_t>(26880), ub<float>(4096), static_cast<float>(hiS), 8, 1, 1, 8, 8);
    if (bkt > 0)
    {
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        pipe_barrier(PIPE_V);
        vnot(ub<uint16_t>(27136), ub<uint16_t>(26624), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(ub<uint16_t>(27136), ub<uint16_t>(26880), ub<uint16_t>(27136), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* useM = ub<uint32_t>(bkt > 0 ? 27136 : 26880);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(ub<uint32_t>(14336), ub<uint32_t>(4096), useM, 1, 1, 0, 8, 8);
    vreducev2(ub<uint32_t>(30720), ub<uint32_t>(10240), useM, 1, 1, 0, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vreducev2(ub<uint32_t>(18432), ub<uint32_t>(2048), useM, 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    bktCnt = static_cast<int32_t>(get_rsvd_cnt());
    edgesBefore = wide_pairs_count_before(bkt);
}

__aicore__ inline void wide_pairs_sort_and_verify(int32_t k, int32_t nodes, int32_t bktCnt)
{
    vconv_s322f32(ub<float>(44032), ub<int32_t>(18432), 2, 1, 1, 8, 8);
    vmuls(ub<float>(43520), ub<float>(14336), -static_cast<float>(nodes), 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(bktCnt));
    vsub(ub<float>(28672), ub<float>(43520), ub<float>(44032), 1, 1, 1, 1, 8, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = rsort<96>(ub<float>(14336), ub<float>(18432), ub<float>(28672), ub<uint32_t>(30720));
    ext_idx<96>(ub<uint32_t>(30720), p2);
    ext_val<96>(ub<float>(43008), p2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    pipe_barrier(PIPE_V);
    vreducev2(ub<uint32_t>(43520), ub<uint32_t>(43008), ub<uint32_t>(43008), 2, 1, 1, 8, 0);
    vreducev2(ub<uint32_t>(44032), ub<uint32_t>(43008), ub<uint32_t>(43008), 2, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(44544), ub<uint32_t>(45056), 43524U, 8, 1);
    pipe_barrier(PIPE_V);
    vcmpv_eq(ub<uint8_t>(27392), ub<float>(44032), ub<float>(44544), 1, 1, 1, 1, 8, 8, 8);
    vcmpv_ne(ub<uint8_t>(27648), ub<float>(43520), ub<float>(44032), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    vreducev2(ub<uint32_t>(32768), ub<uint32_t>(30720), ub<uint32_t>(30720), 2, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(ub<int32_t>(32768), ub<int32_t>(32768), 4, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(34816), ub<uint32_t>(32768), 0U, 8, 1);
    vgather(ub<uint32_t>(36864), ub<uint32_t>(32768), 2048U, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    fast_xor_i32_to_u64<512>(ub<int32_t>(0), ub<int32_t>(2048), ub<int32_t>(38912), ub<int32_t>(40960), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
}

__aicore__ inline void wide_pairs_stream_attr(__gm__ const float* attr, __gm__ float* outAttr,
                                              int32_t octOff, int32_t octNg, int32_t c0End, int32_t c1End)
{
    static constexpr int32_t CH = 12;
    static constexpr uint16_t DBLK = 32;
    __ubuf__ float* a0 = ub<float>(46080);
    __ubuf__ float* a1 = ub<float>(91136);
    const __ubuf__ uint64_t* id64 = ub<const uint64_t>(30720);
    int32_t curS = 0;
    int32_t curE = c0End;
    int32_t nxtS = c0End;
    int32_t nxtE = c1End;
    int32_t evCur = 0;
    while (curS < octNg)
    {
        if (evCur == 0) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        int32_t cntC = curE - curS;
        vadd(a0 + (curS << 8), a0 + (curS << 8), a1 + (curS << 8),
             static_cast<uint8_t>(cntC << 2), 1, 1, 1, 8, 8, 8);
        if (evCur == 0) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); }
        else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); }
        copy_ubuf_to_gm(outAttr + ((octOff + curS) << 8), a0 + (curS << 8), 0, 1,
                        static_cast<uint16_t>(cntC * DBLK), 0, 0);
        int32_t nnS = nxtE;
        int32_t nnE = (nnS + CH < octNg) ? (nnS + CH) : octNg;
        if (nnS < nnE)
        {
            load_pairs_s<8, 32>(a0, a1, attr, id64, nnS, nnE);
            if (evCur == 0) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
            else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        }
        curS = nxtS;
        curE = nxtE;
        nxtS = nnS;
        nxtE = nnE;
        evCur ^= 1;
    }
}

__aicore__ inline void wide_pairs_bkt_fallback(__gm__ const float* attr, __gm__ int32_t* outSrc,
                                               __gm__ int32_t* outDst, __gm__ float* outAttr,
                                               int32_t k, int32_t loS, int32_t hiS, int32_t octOff,
                                               int32_t bktCnt, int32_t edgesBefore)
{
    fast_xor_i32_to_u64<512>(ub<int32_t>(0), ub<int32_t>(2048), ub<int32_t>(38912), ub<int32_t>(40960), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    if (reduce_u32_8(ub<int32_t>(38912)) != 0U || (bktCnt & 1) != 0 || (edgesBefore & 1) != 0) { return; }
    pipe_barrier(PIPE_MTE2);
    ub_bucket_pairs_emit(ub<int32_t>(0), ub<int32_t>(2048), ub<uint32_t>(30720), attr, outSrc, outDst, outAttr,
                         ub<int32_t>(34816), ub<int32_t>(36864), ub<float>(46080), ub<float>(91136),
                         k, loS, hiS, octOff, 256, 32);
}

__aicore__ inline void wide_pairs_bkt_verify_emit(__gm__ const float* attr, __gm__ int32_t* outSrc,
                                                  __gm__ int32_t* outDst, __gm__ float* outAttr,
                                                  int32_t octOff, int32_t octNg, int32_t c0End, int32_t c1End)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    const bool badXor = (reduce_u32_8(ub<int32_t>(38912)) != 0U);
    const bool badNe = (mask_any(ub<uint8_t>(27648), octNg) != 0ULL);
    const bool badEq = (octNg > 1) && (mask_any(ub<uint8_t>(27392), octNg - 1) != 0ULL);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (badXor || badNe || badEq)
    {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (c0End < c1End) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        return;
    }
    const uint32_t ngBytes = static_cast<uint32_t>(octNg * 4);
    copy_ubuf_to_gm_align_b32(outSrc + octOff, ub<int32_t>(34816), 0, 1, ngBytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst + octOff, ub<int32_t>(36864), 0, 1, ngBytes, 0, 0, 0, 0);
    wide_pairs_stream_attr(attr, outAttr, octOff, octNg, c0End, c1End);
}

__aicore__ inline void wide_pairs_bkt_worker(__gm__ const float* attr, __gm__ int32_t* outSrc,
                                             __gm__ int32_t* outDst, __gm__ float* outAttr,
                                             int32_t bkt, int32_t k, int32_t nodes)
{
    static constexpr int32_t NA = 9;
    static constexpr int32_t CH = 12;
    const int32_t loS = (nodes * bkt) / NA;
    const int32_t hiS = (nodes * (bkt + 1)) / NA;
    int32_t bktCnt = 0;
    int32_t edgesBefore = 0;
    wide_pairs_filter_bkt(bkt, k, loS, hiS, bktCnt, edgesBefore);
    if (bktCnt == 0) { return; }
    const int32_t octOff = edgesBefore >> 1;
    const int32_t octNg = bktCnt >> 1;
    if (bktCnt > 88 || (bktCnt & 1) != 0 || (edgesBefore & 1) != 0)
    {
        wide_pairs_bkt_fallback(attr, outSrc, outDst, outAttr, k, loS, hiS, octOff, bktCnt, edgesBefore);
        return;
    }
    wide_pairs_sort_and_verify(k, nodes, bktCnt);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    int32_t c0End = (CH < octNg) ? CH : octNg;
    int32_t c1End = (c0End + CH < octNg) ? (c0End + CH) : octNg;
    load_pairs_s<8, 32>(ub<float>(46080), ub<float>(91136), attr, ub<const uint64_t>(30720), 0, c0End);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (c0End < c1End)
    {
        load_pairs_s<8, 32>(ub<float>(46080), ub<float>(91136), attr, ub<const uint64_t>(30720), c0End, c1End);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    wide_pairs_bkt_verify_emit(attr, outSrc, outDst, outAttr, octOff, octNg, c0End, c1End);
}

__aicore__ inline void g71c_wide_pairs_d256_5b_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    static constexpr int32_t NA = 9;
    static constexpr int32_t PFI = 50;
    static constexpr int32_t PFA = 52;
    const int32_t bid = static_cast<int32_t>(get_block_idx()) * 2 + static_cast<int32_t>(get_subblockid());
    const int32_t k = meta_K(meta);
    const int32_t kp = meta_Kp(meta);
    const int32_t nodes = meta_nodes(meta);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    copy_src_dst_to_ub(src, dst, 2048U, k);
    if (bid == 0) { wide_pairs_bid0(inverse, attr, outSrc, outDst, outAttr, k, kp, nodes); return; }

    const int32_t bkt = bid - 1;
    int32_t rem = (k > PFI) ? (k - PFI) : 0;
    int32_t p0 = PFI + (rem * bkt) / NA;
    int32_t pn = PFI + (rem * (bkt + 1)) / NA - p0;
    if (pn > PFA) { pn = PFA; }
    if (pn > 0)
    {
        copy_gm_to_ubuf(ub<float>(136192), const_cast<__gm__ float*>(attr + (p0 << 8)), 0, 1,
                        static_cast<uint16_t>(pn * 32), 0, 0);
    }
    wide_pairs_bkt_worker(attr, outSrc, outDst, outAttr, bkt, k, nodes);
}

}  // namespace g71c

#endif  // COALESCE_WIDE_PAIRS_H_

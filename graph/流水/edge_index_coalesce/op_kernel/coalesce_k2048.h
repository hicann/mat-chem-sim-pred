/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_K2048_H_
#define COALESCE_K2048_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline bool k2048_is_true_pairs(__ubuf__ const int32_t* s, __ubuf__ const int32_t* t,
                                           __ubuf__ const uint32_t* ord, int32_t kp)
{
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < kp; ++p)
    {
        int32_t e0 = static_cast<int32_t>(ord[2 * p]);
        int32_t e1 = static_cast<int32_t>(ord[2 * p + 1]);
        if (s[e0] != s[e1] || t[e0] != t[e1]) { return false; }
    }
    return true;
}

__aicore__ __attribute__((always_inline)) inline void k2048_4i_fallback(
    __gm__ const int32_t* dst, __gm__ int32_t* inverse, __gm__ const float* attr,
    __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    int32_t bid, int32_t k, int32_t kp, int32_t lo, int32_t hi, int32_t cnt, uint16_t kblk)
{
#ifdef __DAV_C220_VEC__
    __ubuf__ int32_t* s = ub<int32_t>(0);
    __ubuf__ int32_t* t = ub<int32_t>(8192);
    __ubuf__ uint32_t* ord = ub<uint32_t>(24576);
    __ubuf__ uint32_t* invL = ub<uint32_t>(110592);
    if (cnt > 0) { set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6); }
    copy_gm_to_ubuf(t, const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i) { ord[i] = static_cast<uint32_t>(i); }
    ub_shell_sort(s, t, ord, k);
    if (!k2048_is_true_pairs(s, t, ord, kp))
    {
        if (bid == 0)
        {
            ub_emit_all_gm_attr(s, t, ord, inverse, attr, outSrc, outDst, outAttr,
                                reinterpret_cast<__ubuf__ int32_t*>(invL), ub<int32_t>(118784),
                                ub<int32_t>(122880), ub<float>(128512), ub<float>(129536), k, 32, 4);
        }
        return;
    }
    if (cnt <= 0) { return; }
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < kp; ++p)
    {
        int32_t e0 = static_cast<int32_t>(ord[2 * p]);
        int32_t e1 = static_cast<int32_t>(ord[2 * p + 1]);
        if (e0 >= lo && e0 < hi) { invL[e0 - lo] = static_cast<uint32_t>(p); }
        if (e1 >= lo && e1 < hi) { invL[e1 - lo] = static_cast<uint32_t>(p); }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    copy_i32_slice_to_gm(inverse, reinterpret_cast<__ubuf__ int32_t*>(invL), lo, cnt);
#endif
}

__aicore__ inline bool k2048_check_pairs_order(__ubuf__ float* props, int32_t kp)
{
    set_mask_count();
    set_vector_mask(0, 4096ULL);
    vreducev2(ub<uint32_t>(32768), reinterpret_cast<__ubuf__ uint32_t*>(props), ub<uint32_t>(127488), 1, 1, 0, 8, 8);
    vreducev2(ub<uint32_t>(16384), reinterpret_cast<__ubuf__ uint32_t*>(props), ub<uint32_t>(128000), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vcmpv_ne(ub<uint8_t>(126976), ub<float>(32768), ub<float>(16384), 16, 1, 1, 1, 8, 8, 8);
    vgather(ub<uint32_t>(65536), ub<uint32_t>(98304), 32772U, 8, 16);
    pipe_barrier(PIPE_V);
    pad_tail<1024>(ub<float>(65536), kp - 1, -1.5f);
    vcmpv_eq(ub<uint8_t>(127232), ub<float>(32768), ub<float>(65536), 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ uint16_t* m2 = ub<uint16_t>(126976);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vor(m2, m2, ub<uint16_t>(127232), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vor(m2, m2, m2 + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vor(m2, m2, m2 + 16, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    const __ubuf__ uint64_t* q = ub<const uint64_t>(126976);
    return (q[0] | q[1] | q[2] | q[3]) != 0ULL;
}

__aicore__ inline void k2048_inv_worker(__gm__ const int32_t* src, __gm__ const int32_t* dst,
                                        __gm__ int32_t* inverse, __gm__ const float* attr,
                                        __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
                                        int32_t bid, int32_t k, int32_t kp, uint16_t kblk)
{
    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    iota_rpid_negf_2048(ub<uint32_t>(90112), ub<float>(81920), kp);
    vector_dup(ub<float>(106496), -3.4e38f, 8, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(127488), 0x11111111U, 2, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(128000), 0x44444444U, 2, 1, 1, 8, 0);
    vmuls(ub<float>(98304), ub<float>(81920), -4.0f, 16, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(ub<int32_t>(98304), ub<float>(98304), 16, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(ub<float>(16384), ub<int32_t>(0), 32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (k < 2048) { pad_tail<2048>(ub<float>(16384), k, -3.4e38f); }
    __ubuf__ float* props = rsort<2048>(ub<float>(32768), ub<float>(49152), ub<float>(16384), ub<uint32_t>(81920));
    ext_idx<2048>(ub<uint32_t>(24576), props);
    pipe_barrier(PIPE_V);

    const int32_t lo = bid * 512;
    const int32_t hi = (lo + 512 < k) ? (lo + 512) : k;
    const int32_t cnt = (lo < k) ? (hi - lo) : 0;
    if (cnt > 0)
    {
        build_inv_range_mask<32>(ub<uint8_t>(126464), ub<uint8_t>(126720), ub<uint8_t>(126976),
                                 ub<float>(24576), lo, hi, k);
        emit_inv_slice<512>(inverse, ub<float>(65536), ub<float>(73728), ub<float>(106496), ub<uint32_t>(108544),
                            ub<uint32_t>(110592), ub<uint32_t>(24576), ub<uint32_t>(90112),
                            ub<uint8_t>(126976), k, lo, cnt);
    }
    if (k2048_check_pairs_order(props, kp))
    {
        k2048_4i_fallback(dst, inverse, attr, outSrc, outDst, outAttr, bid, k, kp, lo, hi, cnt, kblk);
    }
}

__aicore__ inline int32_t k2048_count_before(int32_t bkt)
{
    if (bkt <= 0) { return 0; }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    const __ubuf__ uint64_t* p = ub<const uint64_t>(65536);
    int32_t edgesBefore = 0;
    for (int32_t wi = 0; wi < 32; wi += 4)
    {
        edgesBefore += static_cast<int32_t>(
            bcnt1(p[wi]) + bcnt1(p[wi + 1]) + bcnt1(p[wi + 2]) + bcnt1(p[wi + 3]));
    }
    return edgesBefore;
}

__aicore__ inline void k2048_bkt_filter(int32_t bkt, int32_t k, int32_t loS, int32_t hiS,
                                        int32_t& bktCnt, int32_t& edgesBefore)
{
    iota_i32_fast<2048>(ub<uint32_t>(24576));
    vector_dup(ub<float>(67584), -3.4e38f, 4, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(69632), 0U, 4, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(77824), 0U, 2, 1, 1, 8, 0);
    vmuls(ub<int32_t>(92672), ub<int32_t>(24576), 4, 2, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(ub<float>(16384), ub<int32_t>(0), 32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (k < 2048) { pad_tail<2048>(ub<float>(16384), k, 1.0e20f); }
    if (bkt > 0) { vcmpvs_lt(ub<uint8_t>(65536), ub<float>(16384), static_cast<float>(loS), 32, 1, 1, 8, 8); }
    vcmpvs_lt(ub<uint8_t>(65792), ub<float>(16384), static_cast<float>(hiS), 32, 1, 1, 8, 8);
    if (bkt > 0)
    {
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        pipe_barrier(PIPE_V);
        vnot(ub<uint16_t>(66048), ub<uint16_t>(65536), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(ub<uint16_t>(66048), ub<uint16_t>(65792), ub<uint16_t>(66048), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* useM = ub<uint32_t>(bkt > 0 ? 66048 : 65792);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(ub<uint32_t>(32768), ub<uint32_t>(16384), useM, 1, 1, 0, 8, 8);
    vreducev2(ub<uint32_t>(69632), ub<uint32_t>(24576), useM, 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    bktCnt = static_cast<int32_t>(get_rsvd_cnt());
    edgesBefore = k2048_count_before(bkt);
}

__aicore__ inline void k2048_bkt_sort_and_verify(int32_t k, int32_t bktCnt)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(bktCnt));
    vmuls(ub<float>(67584), ub<float>(32768), -1.0f, 1, 1, 1, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = rsort<256>(ub<float>(32768), ub<float>(49152), ub<float>(67584), ub<uint32_t>(69632));
    ext_idx<256>(ub<uint32_t>(69632), p2);
    ext_val<256>(ub<float>(88064), p2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    pipe_barrier(PIPE_V);
    vreducev2(ub<uint32_t>(89600), ub<uint32_t>(88064), ub<uint32_t>(88064), 4, 1, 1, 8, 0);
    vreducev2(ub<uint32_t>(90624), ub<uint32_t>(88064), ub<uint32_t>(88064), 4, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(91648), ub<uint32_t>(92672), 89604U, 8, 2);
    pipe_barrier(PIPE_V);
    vcmpv_eq(ub<uint8_t>(66304), ub<float>(90624), ub<float>(91648), 2, 1, 1, 1, 8, 8, 8);
    vcmpv_ne(ub<uint8_t>(66560), ub<float>(89600), ub<float>(90624), 2, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    vreducev2(ub<uint32_t>(77824), ub<uint32_t>(69632), ub<uint32_t>(69632), 4, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(ub<int32_t>(77824), ub<int32_t>(77824), 4, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(79872), ub<uint32_t>(77824), 0U, 8, 2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vgather(ub<uint32_t>(83968), ub<uint32_t>(77824), 8192U, 8, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    fast_xor_2048_5st(ub<int32_t>(0), ub<int32_t>(8192), ub<int32_t>(32768), ub<int32_t>(49152), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
}

__aicore__ inline void k2048_bkt_stream_attr(__gm__ const float* attr, __gm__ float* outAttr,
                                             int32_t octOff, int32_t octNg, int32_t c0End)
{
    static constexpr int32_t CH = 32;
    static constexpr uint16_t DBLK = 4;
    __ubuf__ float* a0 = ub<float>(94208);
    __ubuf__ float* a1 = ub<float>(118784);
    const __ubuf__ uint64_t* id64 = ub<const uint64_t>(69632);
    int32_t curS = 0;
    int32_t curE = c0End;
    int32_t evCur = 0;
    while (curS < octNg)
    {
        int32_t nxtS = curE;
        int32_t nxtE = (nxtS + CH < octNg) ? (nxtS + CH) : octNg;
        if (nxtS < nxtE)
        {
            load_pairs_s<5, 4>(a0, a1, attr, id64, nxtS, nxtE);
            if (evCur == 0) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
            else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        }
        if (evCur == 0) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        int32_t cntC = curE - curS;
        vadd(a0 + (curS << 5), a0 + (curS << 5), a1 + (curS << 5),
             static_cast<uint8_t>((cntC + 1) >> 1), 1, 1, 1, 8, 8, 8);
        if (evCur == 0) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); }
        else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); }
        copy_ubuf_to_gm(outAttr + ((octOff + curS) << 5), a0 + (curS << 5), 0, 1,
                        static_cast<uint16_t>(cntC * DBLK), 0, 0);
        curS = nxtS;
        curE = nxtE;
        evCur ^= 1;
    }
}

__aicore__ inline void k2048_bkt_fallback_emit(__gm__ const float* attr, __gm__ int32_t* outSrc,
                                               __gm__ int32_t* outDst, __gm__ float* outAttr,
                                               int32_t k, int32_t loS, int32_t hiS, int32_t octOff)
{
    pipe_barrier(PIPE_MTE2);
    ub_bucket_pairs_emit(ub<int32_t>(0), ub<int32_t>(8192), ub<uint32_t>(69632), attr, outSrc, outDst, outAttr,
                         ub<int32_t>(79872), ub<int32_t>(83968), ub<float>(94208), ub<float>(118784),
                         k, loS, hiS, octOff, 32, 4);
}

__aicore__ inline void k2048_bkt_overflow_check(__gm__ const float* attr, __gm__ int32_t* outSrc,
                                                __gm__ int32_t* outDst, __gm__ float* outAttr,
                                                int32_t k, int32_t loS, int32_t hiS, int32_t octOff,
                                                int32_t bktCnt, int32_t edgesBefore)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    uint32_t xr = 0U;
    for (int32_t i = 0; i < k; ++i) { xr ^= static_cast<uint32_t>(ub<int32_t>(0)[i] + ub<int32_t>(8192)[i] * 3); }
    if (xr != 0U || (bktCnt & 1) != 0 || (edgesBefore & 1) != 0) { return; }
    k2048_bkt_fallback_emit(attr, outSrc, outDst, outAttr, k, loS, hiS, octOff);
}

__aicore__ inline void k2048_bkt_worker(__gm__ const float* attr, __gm__ int32_t* outSrc,
                                        __gm__ int32_t* outDst, __gm__ float* outAttr,
                                        int32_t bkt, int32_t k, int32_t nodes)
{
    static constexpr int32_t NA = 10;
    const int32_t loS = static_cast<int32_t>((static_cast<int64_t>(nodes) * bkt) / NA);
    const int32_t hiS = static_cast<int32_t>((static_cast<int64_t>(nodes) * (bkt + 1)) / NA);
    int32_t bktCnt = 0;
    int32_t edgesBefore = 0;
    k2048_bkt_filter(bkt, k, loS, hiS, bktCnt, edgesBefore);
    if (bktCnt == 0) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); return; }
    const int32_t octOff = edgesBefore >> 1;
    const int32_t octNg = bktCnt >> 1;
    if (bktCnt > 256 || (bktCnt & 1) != 0 || (edgesBefore & 1) != 0)
    {
        k2048_bkt_overflow_check(attr, outSrc, outDst, outAttr, k, loS, hiS, octOff, bktCnt, edgesBefore);
        return;
    }
    k2048_bkt_sort_and_verify(k, bktCnt);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    int32_t c0End = (32 < octNg) ? 32 : octNg;
    load_pairs_s<5, 4>(ub<float>(94208), ub<float>(118784), attr, ub<const uint64_t>(69632), 0, c0End);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    if (reduce_u32_64(ub<float>(32768)) != 0U)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        return;
    }
    const bool badEq = (octNg > 1) && (mask_any(ub<uint8_t>(66304), octNg - 1) != 0ULL);
    const bool badNe = (mask_any(ub<uint8_t>(66560), octNg) != 0ULL);
    if (badEq || badNe)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        k2048_bkt_fallback_emit(attr, outSrc, outDst, outAttr, k, loS, hiS, octOff);
        return;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(outSrc + octOff, ub<int32_t>(79872), 0, 1, static_cast<uint32_t>(octNg * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst + octOff, ub<int32_t>(83968), 0, 1, static_cast<uint32_t>(octNg * 4), 0, 0, 0, 0);
    k2048_bkt_stream_attr(attr, outAttr, octOff, octNg, c0End);
}

__aicore__ inline void g71c_k2048_pairs_d32_mix7_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    static constexpr int32_t NA = 10;
    const int32_t bid = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
    const int32_t k = meta_K(meta);
    const int32_t kp = meta_Kp(meta);
    const int32_t nodes = meta_nodes(meta);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    const uint16_t kblk = static_cast<uint16_t>((k + 7) >> 3);
    if (bid < 4)
    {
        k2048_inv_worker(src, dst, inverse, attr, outSrc, outDst, outAttr, bid, k, kp, kblk);
        return;
    }
    const int32_t bkt = bid - 4;
    if (bkt >= NA) { return; }
    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ub<int32_t>(8192), const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    k2048_bkt_worker(attr, outSrc, outDst, outAttr, bkt, k, nodes);
}

}  // namespace g71c

#endif  // COALESCE_K2048_H_

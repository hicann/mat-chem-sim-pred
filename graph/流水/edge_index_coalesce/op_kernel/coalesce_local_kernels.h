/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_LOCAL_KERNELS_H_
#define COALESCE_LOCAL_KERNELS_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline void lowm_d8_emit_attr(__gm__ float* outAttr, int32_t k, int32_t kp, int32_t m)
{
    __ubuf__ float* bufA = ub<float>(14592);
    __ubuf__ uint32_t* subG = ub<uint32_t>(30720);
    __ubuf__ uint32_t* invL = ub<uint32_t>(32768);
    __ubuf__ float* aa = ub<float>(40960);
    __ubuf__ float* oo = ub<float>(57600);
    __ubuf__ uint32_t* dposu = ub<uint32_t>(28160);

    vmuls(bufA, ub<float>(12544), -1.0f, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(bufA), bufA, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(subG, reinterpret_cast<__ubuf__ uint32_t*>(bufA), ub<uint32_t>(27648), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(invL), reinterpret_cast<__ubuf__ int32_t*>(subG), 32, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(oo), invL, 40960U, 8, 1, static_cast<uint8_t>((kp + 7) >> 3));
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    __ubuf__ const int32_t* ordi = reinterpret_cast<__ubuf__ const int32_t*>(bufA);
    set_vector_mask(0ULL, 0xFFULL);
    int32_t prevG = -1;
    for (int32_t u = 0; u < m; ++u)
    {
        int32_t pos = static_cast<int32_t>(dposu[u]);
        int32_t grp = pos - 1 - u;
        int32_t e = ordi[pos];
        if (grp == prevG) { pipe_barrier(PIPE_V); }
        vadd(oo + (grp << 3), oo + (grp << 3), aa + (e << 3), 1, 1, 1, 1, 8, 8, 8);
        prevG = grp;
    }
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(outAttr, oo, 0, 1, static_cast<uint16_t>(kp), 0, 0);
}

__aicore__ inline void lowm_d8_gather_edge(int32_t bid, int32_t k, int32_t kp)
{
    __ubuf__ float* bufA = ub<float>(14592);
    __ubuf__ uint32_t* subG = ub<uint32_t>(30720);
    vmuls(bufA, ub<float>(12544), -4.0f, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(bufA), bufA, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(subG, reinterpret_cast<__ubuf__ uint32_t*>(bufA), ub<uint32_t>(27648), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(kp));
    if (bid == 1) { vgather(ub<uint32_t>(6400), subG, 0U, 8, 1); }
    else { vgather(ub<uint32_t>(8448), subG, 2048U, 8, 1); }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void lowm_subtract_dup_idx(__ubuf__ uint32_t* idx0, __ubuf__ uint32_t* dposu, int32_t m)
{
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(idx0);
    for (int32_t u = 0; u < m; ++u)
    {
        int32_t p = static_cast<int32_t>(dposu[u]);
        int32_t blk = p >> 6;
        int32_t off = p & 63;
        set_vector_mask(0ULL, ~((1ULL << off) - 1ULL));
        vadds(ip + (blk << 6), ip + (blk << 6), -1, 1, 1, 1, 8, 8);
        if (blk + 1 < 8)
        {
            set_vector_mask(-1ULL, -1ULL);
            vadds(ip + ((blk + 1) << 6), ip + ((blk + 1) << 6), -1,
                  static_cast<uint8_t>(7 - blk), 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(-1ULL, -1ULL);
}

__aicore__ inline void lowm_d8_sort_and_dups(int32_t bid, int32_t k, int32_t nodes)
{
    __ubuf__ float* scP = ub<float>(4096);
    __ubuf__ float* sc = scP + 8;
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(scP, 3.4e38f, 1, 1, 1, 8, 0);
    set_vector_mask(-1ULL, -1ULL);
    pad_tail_high512(sc, k, -3.4e38f);
    iota_dual_fast<512>(ub<uint32_t>(10496), ub<float>(24832));
    vmuls(ub<int32_t>(22784), ub<int32_t>(10496), 4, 8, 1, 1, 8, 8);
    vector_dup(ub<float>(28672), -3.4e38f, 2, 1, 1, 8, 0);
    if (bid < 3) { vector_dup(ub<uint32_t>(30720), 0U, 8, 1, 1, 8, 0); }

    build_neg_keys_512(sc, ub<float>(6400), ub<float>(8448), ub<int32_t>(0), ub<int32_t>(2048), k, nodes);
    __ubuf__ float* props = rsort<512>(ub<float>(14592), ub<float>(18688), sc, ub<uint32_t>(24832));
    ext_idx<512>(ub<uint32_t>(12544), props);
    ext_val<512>(sc, props);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(14592), ub<uint32_t>(22784), 4124U, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpv_eq(ub<uint8_t>(27904), sc, ub<float>(14592), 8, 1, 1, 1, 8, 8, 8);
    if (bid < 3) { vcmpv_ne(ub<uint8_t>(27648), sc, ub<float>(14592), 8, 1, 1, 1, 8, 8, 8); }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(ub<uint32_t>(28160), ub<uint32_t>(10496), ub<uint32_t>(27904), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
}

__aicore__ inline void lowm_d8_finish(__gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                      __gm__ int32_t* outDst, int32_t bid, int32_t ig,
                                      int32_t k, int32_t kp, int32_t m)
{
    static constexpr int32_t INV_B = 128;
    const int32_t lo = ig * INV_B;
    const int32_t hi = (lo + INV_B < k) ? (lo + INV_B) : k;
    const int32_t cnt = (lo < k) ? (hi - lo) : 0;
    if (cnt > 0)
    {
        build_inv_range_mask<8>(ub<uint8_t>(26880), ub<uint8_t>(27136), ub<uint8_t>(27392),
                                ub<float>(12544), lo, hi, k);
    }
    const uint32_t kpb = static_cast<uint32_t>(kp * 4);
    if (bid == 1)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outSrc, ub<int32_t>(6400), 0, 1, kpb, 0, 0, 0, 0);
    }
    else if (bid == 2)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outDst, ub<int32_t>(8448), 0, 1, kpb, 0, 0, 0, 0);
    }
    if (bid != 0) { wait_flag(PIPE_V, PIPE_S, EVENT_ID5); }
    if (cnt > 0)
    {
        lowm_subtract_dup_idx(ub<uint32_t>(10496), ub<uint32_t>(28160), m);
        emit_inv_slice<INV_B>(inverse, ub<float>(14592), ub<float>(18688), ub<float>(28672), ub<uint32_t>(30720),
                              ub<uint32_t>(32768), ub<uint32_t>(12544), ub<uint32_t>(10496),
                              ub<uint8_t>(27392), k, lo, cnt);
    }
}

__aicore__ inline void g71c_local_lowm_d8_2b_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    const int32_t bid = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
    const int32_t ig = (bid == 0) ? 3 : (bid - 1);
    const int32_t k = meta_K(meta);
    const int32_t kp = meta_Kp(meta);
    const uint16_t kblk = static_cast<uint16_t>((k + 7) >> 3);

    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ub<int32_t>(2048), const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    if (bid == 0)
    {
        copy_gm_to_ubuf(ub<float>(40960), const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>(k), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    lowm_d8_sort_and_dups(bid, k, meta_nodes(meta));

    const int32_t m = k - kp;
    if (bid == 0) { lowm_d8_emit_attr(outAttr, k, kp, m); }
    else if (bid == 1 || bid == 2) { lowm_d8_gather_edge(bid, k, kp); }
    lowm_d8_finish(inverse, outSrc, outDst, bid, ig, k, kp, m);
}

__aicore__ inline void local_pairs_d16_oa(int32_t pLo, int32_t pCnt)
{
    if (pCnt <= 0)
    {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        return;
    }
    vreducev2(ub<uint32_t>(31744), ub<uint32_t>(12288), ub<uint32_t>(12288), 8, 1, 1, 8, 0);
    vreducev2(ub<uint32_t>(33792), ub<uint32_t>(12288), ub<uint32_t>(12288), 8, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    const uint8_t vr = static_cast<uint8_t>((pCnt + 63) >> 6);
    vmuls(ub<float>(31744) + pLo, ub<float>(31744) + pLo, -64.0f, vr, 1, 1, 8, 8);
    vmuls(ub<float>(33792) + pLo, ub<float>(33792) + pLo, -64.0f, vr, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(ub<int32_t>(31744) + pLo, ub<float>(31744) + pLo, vr, 1, 1, 8, 8);
    vconv_f322s32r(ub<int32_t>(33792) + pLo, ub<float>(33792) + pLo, vr, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    const uint8_t gr = static_cast<uint8_t>((pCnt + 7) >> 3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(ub<uint32_t>(69888), ub<uint32_t>(31744) + pLo, 36864U, 16, 2, gr);
    vgatherb(ub<uint32_t>(69888) + 8, ub<uint32_t>(31744) + pLo, 36896U, 16, 2, gr);
    vgatherb(ub<uint32_t>(86528), ub<uint32_t>(33792) + pLo, 36864U, 16, 2, gr);
    vgatherb(ub<uint32_t>(86528) + 8, ub<uint32_t>(33792) + pLo, 36896U, 16, 2, gr);
    pipe_barrier(PIPE_V);
    vadd(ub<float>(69888), ub<float>(69888), ub<float>(86528),
         static_cast<uint8_t>((pCnt * 16 + 63) >> 6), 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
}

__aicore__ inline void local_pairs_d16_fb_store(__gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                                __gm__ int32_t* outDst, __gm__ float* outAttr,
                                                int32_t k, int32_t kp)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    const uint32_t kpb = static_cast<uint32_t>(kp * 4);
    copy_ubuf_to_gm_align_b32(inverse, ub<int32_t>(29696), 0, 1, static_cast<uint32_t>(k * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outSrc, ub<int32_t>(4096), 0, 1, kpb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, ub<int32_t>(6144), 0, 1, kpb, 0, 0, 0, 0);
    copy_ubuf_to_gm(outAttr, ub<float>(69888), 0, 1, static_cast<uint16_t>(kp * 2), 0, 0);
}

__aicore__ inline void local_pairs_d16_fallback(__gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                                __gm__ int32_t* outDst, __gm__ float* outAttr,
                                                int32_t k, int32_t kp)
{
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    __ubuf__ const float* nf = ub<const float>(12288);
    __ubuf__ uint32_t* fg = ub<uint32_t>(27648);
    __ubuf__ uint32_t* fi = ub<uint32_t>(29696);
    __ubuf__ const int32_t* fs = ub<const int32_t>(0);
    __ubuf__ const int32_t* ft = ub<const int32_t>(2048);
    __ubuf__ int32_t* os = ub<int32_t>(4096);
    __ubuf__ int32_t* od = ub<int32_t>(6144);
    __ubuf__ float* faa = ub<float>(36864);
    __ubuf__ float* fa0 = ub<float>(69888);
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i) { fg[i] = static_cast<uint32_t>(static_cast<int32_t>(-nf[i])); }
    int32_t grp = 0;
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; )
    {
        int32_t e0 = static_cast<int32_t>(fg[i]);
        os[grp] = fs[e0];
        od[grp] = ft[e0];
        fi[e0] = static_cast<uint32_t>(grp);
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < 16; ++c) { fa0[grp * 16 + c] = faa[e0 * 16 + c]; }
        int32_t q = i + 1;
        #pragma clang loop unroll(disable)
        while (q < k && fs[fg[q]] == os[grp] && ft[fg[q]] == od[grp])
        {
            int32_t ek = static_cast<int32_t>(fg[q]);
            fi[ek] = static_cast<uint32_t>(grp);
            #pragma clang loop unroll(disable)
            for (int32_t c = 0; c < 16; ++c) { fa0[grp * 16 + c] += faa[ek * 16 + c]; }
            ++q;
        }
        ++grp;
        i = q;
    }
    local_pairs_d16_fb_store(inverse, outSrc, outDst, outAttr, k, kp);
}

__aicore__ inline void local_pairs_d16_sort(int32_t k, int32_t nodes)
{
    pad_tail_high512(ub<float>(8192), k, -3.4e38f);
    iota_pair_negf_fast<512>(ub<uint32_t>(10240), ub<float>(22528));
    vector_dup(ub<float>(25600), -3.4e38f, 2, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(35840), 0x11111111U, 1, 1, 1, 8, 0);
    vector_dup(ub<uint32_t>(36096), 0x44444444U, 1, 1, 1, 8, 0);
    build_neg_keys_512(ub<float>(8192), ub<float>(4096), ub<float>(6144),
                       ub<int32_t>(0), ub<int32_t>(2048), k, nodes);
    __ubuf__ float* props = rsort<512>(ub<float>(14336), ub<float>(18432), ub<float>(8192), ub<uint32_t>(22528));
    set_mask_count();
    set_vector_mask(0, 1024ULL);
    vreducev2(ub<uint32_t>(8192), reinterpret_cast<__ubuf__ uint32_t*>(props), ub<uint32_t>(35840), 1, 1, 0, 8, 8);
    vreducev2(ub<uint32_t>(18432), reinterpret_cast<__ubuf__ uint32_t*>(props), ub<uint32_t>(36096), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    ext_idx<512>(ub<uint32_t>(12288), props);
    pipe_barrier(PIPE_V);
    vcmpv_ne(ub<uint8_t>(25344), ub<float>(8192), ub<float>(18432), 4, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
}

__aicore__ inline void local_pairs_d16_edge(int32_t bid, int32_t kp)
{
    vreducev2(ub<uint32_t>(31744), ub<uint32_t>(12288), ub<uint32_t>(12288), 8, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(ub<float>(27648), ub<float>(31744), -4.0f, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(ub<int32_t>(27648), ub<float>(27648), 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(kp));
    if (bid == 1) { vgather(ub<uint32_t>(4096), ub<uint32_t>(27648), 0U, 8, 1); }
    else { vgather(ub<uint32_t>(6144), ub<uint32_t>(27648), 2048U, 8, 1); }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void local_pairs_d16_finish(__gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                              __gm__ int32_t* outDst, __gm__ float* outAttr,
                                              int32_t bid, bool doesOa, int32_t k, int32_t kp,
                                              int32_t pLo, int32_t pCnt)
{
    static constexpr int32_t INV_B = 128;
    if (doesOa && pCnt > 0)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(outAttr + (pLo << 4), ub<float>(69888), 0, 1, static_cast<uint16_t>(pCnt * 2), 0, 0);
    }
    const int32_t ig = (bid == 0) ? 3 : (bid == 2) ? 0 : (bid == 1) ? 1 : 2;
    const int32_t lo = ig * INV_B;
    const int32_t hi = (lo + INV_B < k) ? (lo + INV_B) : k;
    const int32_t cnt = (lo < k) ? (hi - lo) : 0;
    if (cnt > 0)
    {
        build_inv_range_mask<8>(ub<uint8_t>(24576), ub<uint8_t>(24832), ub<uint8_t>(25088),
                                ub<float>(12288), lo, hi, k);
    }
    const uint32_t kpb = static_cast<uint32_t>(kp * 4);
    if (bid == 1)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outSrc, ub<int32_t>(4096), 0, 1, kpb, 0, 0, 0, 0);
    }
    else if (bid == 3)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outDst, ub<int32_t>(6144), 0, 1, kpb, 0, 0, 0, 0);
    }
    if (cnt > 0)
    {
        emit_inv_slice<INV_B>(inverse, ub<float>(14336), ub<float>(18432), ub<float>(25600), ub<uint32_t>(27648),
                              ub<uint32_t>(29696), ub<uint32_t>(12288), ub<uint32_t>(10240),
                              ub<uint8_t>(25088), k, lo, cnt);
    }
}

__aicore__ inline void g71c_local_pairs_d16_2b_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    const int32_t bid = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
    const int32_t k = meta_K(meta);
    const int32_t kp = meta_Kp(meta);
    const uint16_t kblk = static_cast<uint16_t>((k + 7) >> 3);

    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ub<int32_t>(2048), const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const bool doesOa = (bid == 0 || bid == 2);
    if (doesOa)
    {
        copy_gm_to_ubuf(ub<float>(36864), const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>(k * 2), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    local_pairs_d16_sort(k, meta_nodes(meta));

    int32_t h8 = ((kp >> 1) + 7) & ~7;
    if (h8 > kp) { h8 = kp; }
    int32_t pLo = (bid == 0) ? 0 : h8;
    int32_t pCnt = (bid == 0) ? h8 : (kp - h8);
    if (doesOa) { local_pairs_d16_oa(pLo, pCnt); }
    else { local_pairs_d16_edge(bid, kp); }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    if (mask_any(ub<uint8_t>(25344), kp) != 0ULL)
    {
        if (doesOa && pCnt > 0) { wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
        if (!doesOa) { wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
        if (bid == 0) { local_pairs_d16_fallback(inverse, outSrc, outDst, outAttr, k, kp); }
        return;
    }
    local_pairs_d16_finish(inverse, outSrc, outDst, outAttr, bid, doesOa, k, kp, pLo, pCnt);
}

}  // namespace g71c

#endif  // COALESCE_LOCAL_KERNELS_H_

/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_UNIQUE_KERNELS_H_
#define COALESCE_UNIQUE_KERNELS_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline void unique_d8_gather_edge(__ubuf__ float* s2A, __ubuf__ float* sf, __ubuf__ float* tf,
                                             __ubuf__ uint32_t* ord, int32_t g, int32_t k)
{
    vmuls(s2A, reinterpret_cast<__ubuf__ float*>(ord), -4.0f, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(s2A), s2A, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    if (g == 0)
    {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(sf), reinterpret_cast<__ubuf__ uint32_t*>(s2A), 0U, 8, 1);
    }
    else
    {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(tf), reinterpret_cast<__ubuf__ uint32_t*>(s2A), 2048U, 8, 1);
    }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

__aicore__ inline void unique_d8_gather_attr(__ubuf__ float* s2A, __ubuf__ float* s2B,
                                             __ubuf__ uint32_t* ord, int32_t g, int32_t k)
{
    int32_t h8 = ((k >> 1) + 7) & ~7;
    if (h8 > k) { h8 = k; }
    int32_t oaLo = (g == 2) ? 0 : h8;
    int32_t oaCnt = (g == 2) ? h8 : (k - h8);
    if (oaCnt <= 0)
    {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        return;
    }
    vmuls(s2A, reinterpret_cast<__ubuf__ float*>(ord) + oaLo, -32.0f, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(s2B), s2A, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(ub<uint32_t>(57600), reinterpret_cast<__ubuf__ uint32_t*>(s2B), 40960U, 8, 1,
             static_cast<uint8_t>((oaCnt + 7) >> 3));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

__aicore__ inline void unique_d8_fallback(__gm__ const float* attr, __gm__ int32_t* inverse,
                                          __gm__ int32_t* outSrc, __gm__ int32_t* outDst,
                                          __gm__ float* outAttr, int32_t k)
{
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    __ubuf__ float* faa = ub<float>(40960);
    __ubuf__ float* foo = ub<float>(57600);
    copy_gm_to_ubuf(faa, const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>(k), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    __ubuf__ int32_t* fs = ub<int32_t>(0);
    __ubuf__ int32_t* ft = ub<int32_t>(2048);
    __ubuf__ uint32_t* fo = ub<uint32_t>(12544);
    __ubuf__ uint32_t* fi = ub<uint32_t>(36352);
    __ubuf__ int32_t* os = ub<int32_t>(22784);
    __ubuf__ int32_t* od = ub<int32_t>(24832);
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i) { fo[i] = static_cast<uint32_t>(i); }
    ub_shell_sort(fs, ft, fo, k);
    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < k; ++r)
    {
        int32_t e = static_cast<int32_t>(fo[r]);
        fi[e] = static_cast<uint32_t>(r);
        os[r] = fs[e];
        od[r] = ft[e];
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < 8; ++c) { foo[r * 8 + c] = faa[e * 8 + c]; }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    const uint32_t kb = static_cast<uint32_t>(k * 4);
    copy_ubuf_to_gm_align_b32(inverse, reinterpret_cast<__ubuf__ int32_t*>(fi), 0, 1, kb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outSrc, os, 0, 1, kb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, od, 0, 1, kb, 0, 0, 0, 0);
    copy_ubuf_to_gm(outAttr, foo, 0, 1, static_cast<uint16_t>(k), 0, 0);
}

__aicore__ inline void unique_d8_emit_outputs(__gm__ int32_t* outSrc, __gm__ int32_t* outDst,
                                              __gm__ float* outAttr, __ubuf__ float* sf,
                                              __ubuf__ float* tf, int32_t g, int32_t k)
{
    const uint32_t kb = static_cast<uint32_t>(k * 4);
    if (g == 0)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outSrc, reinterpret_cast<__ubuf__ int32_t*>(sf), 0, 1, kb, 0, 0, 0, 0);
        return;
    }
    if (g == 1)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outDst, reinterpret_cast<__ubuf__ int32_t*>(tf), 0, 1, kb, 0, 0, 0, 0);
        return;
    }
    int32_t h8 = ((k >> 1) + 7) & ~7;
    if (h8 > k) { h8 = k; }
    int32_t oaLo = (g == 2) ? 0 : h8;
    int32_t oaCnt = (g == 2) ? h8 : (k - h8);
    if (oaCnt > 0)
    {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outAttr + (oaLo << 3), ub<float>(57600), 0, 1, static_cast<uint16_t>(oaCnt), 0, 0);
    }
}

__aicore__ inline __ubuf__ float* unique_d8_sort_keys(int32_t g, int32_t k, int32_t nodes, float negHalfInvN)
{
    __ubuf__ float* scP = ub<float>(4096);
    __ubuf__ float* sc = scP + 8;
    __ubuf__ float* sf = ub<float>(6400);
    __ubuf__ float* tf = ub<float>(8448);
    __ubuf__ uint32_t* idx0 = ub<uint32_t>(10496);
    __ubuf__ float* negF = ub<float>(28928);

    iota_dual_fast<512>(idx0, negF);
    vector_dup(sc, static_cast<float>(nodes - 1), 8, 1, 1, 8, 0);
    if (g == 0)
    {
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(scP, 3.4e38f, 1, 1, 1, 8, 0);
        set_vector_mask(-1ULL, -1ULL);
        vmuls(ub<int32_t>(26880), reinterpret_cast<__ubuf__ int32_t*>(idx0), 4, 8, 1, 1, 8, 8);
    }
    pad_tail_high512(sc, k, -3.4e38f);
    vector_dup(ub<float>(32256), -3.4e38f, 2, 1, 1, 8, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(sf, ub<int32_t>(0), 8, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vconv_s322f32(tf, ub<int32_t>(2048), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vsub(sc, sc, sf, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(sc, tf, negHalfInvN, 1, 1, 1, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    if (k < 448) { pad_tail<512>(sc, k, -3.4e38f); }

    __ubuf__ float* props = rsort<512>(
        ub<float>(14592), ub<float>(18688), sc, reinterpret_cast<__ubuf__ uint32_t*>(negF));
    ext_idx<512>(ub<uint32_t>(12544), props);
    pipe_barrier(PIPE_V);
    return props;
}

__aicore__ inline void unique_d8_verify_fallback(__ubuf__ float* props, __gm__ const float* attr,
                                                 __gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                                 __gm__ int32_t* outDst, __gm__ float* outAttr,
                                                 int32_t k, int32_t nodes)
{
    ext_val<512>(ub<float>(4096) + 8, props);
    pipe_barrier(PIPE_V);
    vgather(ub<uint32_t>(18688), ub<uint32_t>(26880), 4124U, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpv_eq(ub<uint8_t>(32000), ub<float>(4096) + 8, ub<float>(18688), 8, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    if (mask_any(ub<uint8_t>(32000), k) != 0ULL || nodes > 2097152)
    {
        unique_d8_fallback(attr, inverse, outSrc, outDst, outAttr, k);
    }
}

__aicore__ inline void g71c_unique_d8_2b_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t u8Word)
{
    if ASCEND_IS_AIC { return; }
    static constexpr int32_t INV_B = 128;
    const int32_t g = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
    const int32_t k = u8_K(u8Word);
    const int32_t nodes = u8_nodes(u8Word);
    if (g > 0 && nodes > 2097152) { return; }
    const uint16_t kblk = static_cast<uint16_t>((k + 7) >> 3);

    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ub<int32_t>(2048), const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    if (g >= 2)
    {
        copy_gm_to_ubuf(ub<float>(40960), const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>(k), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    __ubuf__ float* props = unique_d8_sort_keys(g, k, nodes, u8_nhi(u8Word));

    const int32_t ig = (g == 0) ? 1 : (g == 1) ? 2 : (g == 2) ? 0 : 3;
    const int32_t lo = ig * INV_B;
    const int32_t hi = (lo + INV_B < k) ? (lo + INV_B) : k;
    const int32_t cnt = (lo < k) ? (hi - lo) : 0;
    if (g < 2) { unique_d8_gather_edge(ub<float>(22784), ub<float>(6400), ub<float>(8448), ub<uint32_t>(12544), g, k); }
    else { unique_d8_gather_attr(ub<float>(22784), ub<float>(24832), ub<uint32_t>(12544), g, k); }

    if (cnt > 0)
    {
        build_inv_range_mask<8>(ub<uint8_t>(31232), ub<uint8_t>(31488), ub<uint8_t>(31744),
                                ub<float>(12544), lo, hi, k);
    }
    unique_d8_emit_outputs(outSrc, outDst, outAttr, ub<float>(6400), ub<float>(8448), g, k);
    if (cnt > 0)
    {
        emit_inv_slice<INV_B>(inverse, ub<float>(22784), ub<float>(24832), ub<float>(32256), ub<uint32_t>(34304),
                              ub<uint32_t>(36352), ub<uint32_t>(12544), ub<uint32_t>(10496),
                              ub<uint8_t>(31744), k, lo, cnt);
    }
    if (g == 0) { unique_d8_verify_fallback(props, attr, inverse, outSrc, outDst, outAttr, k, nodes); }
}

__aicore__ inline void unique_d4_prep_offsets(int32_t g, int32_t k, int32_t lo, int32_t cnt)
{
    __ubuf__ float* bufA = ub<float>(14336);
    __ubuf__ float* bufB = ub<float>(18432);
    __ubuf__ uint32_t* ord = ub<uint32_t>(12288);
    if (g < 2)
    {
        vmuls(bufA, reinterpret_cast<__ubuf__ float*>(ord), -4.0f, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(bufA), bufA, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(k));
        if (g == 0) { vgather(ub<uint32_t>(6144), reinterpret_cast<__ubuf__ uint32_t*>(bufA), 0U, 8, 1); }
        else { vgather(ub<uint32_t>(8192), reinterpret_cast<__ubuf__ uint32_t*>(bufA), 2048U, 8, 1); }
        set_mask_norm();
        set_vector_mask(-1ULL, -1ULL);
        if (cnt > 0)
        {
            vmuls(reinterpret_cast<__ubuf__ int32_t*>(bufB),
                  reinterpret_cast<__ubuf__ int32_t*>(bufA) + lo, 4, 2, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        return;
    }
    if (cnt > 0)
    {
        vmuls(bufA, reinterpret_cast<__ubuf__ float*>(ord) + lo, -16.0f, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(bufB), bufA, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void unique_d4_gather_rows(int32_t cnt)
{
    if (cnt <= 0)
    {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        return;
    }
    const int32_t rows8 = (cnt + 7) & ~7;
    const int32_t rows16 = (cnt + 15) & ~15;
    __ubuf__ uint32_t* btmp = ub<uint32_t>(49664);
    __ubuf__ uint32_t* byte4 = btmp + 1024;
    vbrcb(btmp, ub<uint32_t>(18432), 1, 8, static_cast<uint8_t>(rows8 >> 3));
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(rows8 * 8));
    vreducev2(byte4, btmp, ub<uint32_t>(31552), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vadd(reinterpret_cast<__ubuf__ int32_t*>(byte4), reinterpret_cast<__ubuf__ int32_t*>(byte4),
         ub<int32_t>(31488), static_cast<uint8_t>(rows16 >> 4), 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(cnt * 4));
    vgather(ub<uint32_t>(41216), byte4, 32768U, 8, 1);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

__aicore__ inline void unique_d4_emit_outputs(__gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                              __gm__ int32_t* outDst, __gm__ float* outAttr,
                                              int32_t g, int32_t k, int32_t lo, int32_t hi, int32_t cnt)
{
    static constexpr int32_t INV_B = 128;
    if (cnt > 0)
    {
        build_inv_range_mask<8>(ub<uint8_t>(24576), ub<uint8_t>(24832), ub<uint8_t>(25088),
                                ub<float>(12288), lo, hi, k);
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (cnt > 0)
    {
        if ((cnt & 1) == 0 && (lo & 1) == 0)
        {
            copy_ubuf_to_gm(outAttr + (lo << 2), ub<float>(41216), 0, 1, static_cast<uint16_t>(cnt >> 1), 0, 0);
        }
        else
        {
            copy_ubuf_to_gm_align_b32(outAttr + (lo << 2), ub<float>(41216), 0, 1,
                                      static_cast<uint32_t>(cnt * 16), 0, 0, 0, 0);
        }
    }
    const uint32_t kb = static_cast<uint32_t>(k * 4);
    if (g == 0) { copy_ubuf_to_gm_align_b32(outSrc, ub<int32_t>(6144), 0, 1, kb, 0, 0, 0, 0); }
    else if (g == 1) { copy_ubuf_to_gm_align_b32(outDst, ub<int32_t>(8192), 0, 1, kb, 0, 0, 0, 0); }
    if (cnt > 0)
    {
        emit_inv_slice<INV_B>(inverse, ub<float>(14336), ub<float>(18432), ub<float>(25344), ub<uint32_t>(27392),
                              ub<uint32_t>(29440), ub<uint32_t>(12288), ub<uint32_t>(10240),
                              ub<uint8_t>(25088), k, lo, cnt);
    }
}

__aicore__ inline void g71c_unique_d4_2b_k(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    static constexpr int32_t INV_B = 128;
    const int32_t g = static_cast<int32_t>(get_block_idx() * 2 + get_subblockid());
    const int32_t k = meta_K(meta);
    const uint16_t kblk = static_cast<uint16_t>((k + 7) >> 3);

    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ub<int32_t>(2048), const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    auto aBlk = static_cast<uint16_t>((k * 4 + 7) >> 3);
    copy_gm_to_ubuf(ub<float>(32768), const_cast<__gm__ float*>(attr), 0, 1, aBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    __ubuf__ int32_t* colb = ub<int32_t>(31488);
    for (int32_t i = 0; i < 8; ++i) { colb[i] = (i & 3) * 4; }
    iota_dual_fast<512>(ub<uint32_t>(10240), ub<float>(22528));
    vector_dup(ub<uint32_t>(31552), 0x0f0f0f0fU, 4, 1, 1, 8, 0);
    vector_dup(ub<float>(25344), -3.4e38f, 2, 1, 1, 8, 0);
    pad_tail_high512(ub<float>(4096), k, -3.4e38f);
    build_neg_keys_512(ub<float>(4096), ub<float>(6144), ub<float>(8192),
                       ub<int32_t>(0), ub<int32_t>(2048), k, meta_nodes(meta));

    __ubuf__ float* props = rsort<512>(ub<float>(14336), ub<float>(18432), ub<float>(4096), ub<uint32_t>(22528));
    ext_idx<512>(ub<uint32_t>(12288), props);
    pipe_barrier(PIPE_V);

    const int32_t ig = (g == 0) ? 0 : (g == 1) ? 3 : (g == 2) ? 1 : 2;
    const int32_t lo = ig * INV_B;
    const int32_t hi = (lo + INV_B < k) ? (lo + INV_B) : k;
    const int32_t cnt = (lo < k) ? (hi - lo) : 0;
    unique_d4_prep_offsets(g, k, lo, cnt);
    unique_d4_gather_rows(cnt);
    unique_d4_emit_outputs(inverse, outSrc, outDst, outAttr, g, k, lo, hi, cnt);
}

}  // namespace g71c

#endif  // COALESCE_UNIQUE_KERNELS_H_

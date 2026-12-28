/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_EMIT_UTILS_H_
#define COALESCE_EMIT_UTILS_H_

#include "coalesce_sort_utils.h"

namespace g71c
{

__aicore__ inline bool edge_less_u32(int32_t sp, int32_t tp, uint32_t p,
                                     int32_t se, int32_t te, uint32_t e)
{
    if (sp != se) { return sp < se; }
    if (tp != te) { return tp < te; }
    return p < e;
}

__aicore__ __attribute__((always_inline)) inline void ub_shell_sort(
    __ubuf__ const int32_t* s, __ubuf__ const int32_t* t, __ubuf__ uint32_t* ord, int32_t n)
{
    #pragma clang loop unroll(disable)
    for (int32_t gap = n >> 1; gap > 0; gap >>= 1)
    {
        #pragma clang loop unroll(disable)
        for (int32_t i = gap; i < n; ++i)
        {
            uint32_t e = ord[i];
            int32_t se = s[e];
            int32_t te = t[e];
            int32_t j = i;
            #pragma clang loop unroll(disable)
            while (j >= gap)
            {
                uint32_t p = ord[j - gap];
                if (edge_less_u32(s[p], t[p], p, se, te, e)) { break; }
                ord[j] = p;
                j -= gap;
            }
            ord[j] = e;
        }
    }
}

__aicore__ inline void copy_src_dst_to_ub(__gm__ const int32_t* src, __gm__ const int32_t* dst,
                                          uint64_t dstOff, int32_t k)
{
    const uint16_t kblk = static_cast<uint16_t>((k + 7) >> 3);
    copy_gm_to_ubuf(ub<int32_t>(0), const_cast<__gm__ int32_t*>(src), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(ub<int32_t>(dstOff), const_cast<__gm__ int32_t*>(dst), 0, 1, kblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
}

__aicore__ inline void copy_i32_slice_to_gm(__gm__ int32_t* dst, __ubuf__ int32_t* src,
                                            int32_t lo, int32_t cnt)
{
    if ((cnt & 7) == 0 && (lo & 7) == 0)
    {
        copy_ubuf_to_gm(dst + lo, src, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
    }
    else
    {
        copy_ubuf_to_gm_align_b32(dst + lo, src, 0, 1, static_cast<uint32_t>(cnt * 4), 0, 0, 0, 0);
    }
}

template <uint8_t REP>
__aicore__ inline void build_inv_range_mask(__ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1,
                                            __ubuf__ uint8_t* m2, __ubuf__ float* negOrd,
                                            int32_t lo, int32_t hi, int32_t k)
{
    if (lo == 0)
    {
        vcmpvs_gt(m2, negOrd, -static_cast<float>(hi) + 0.5f, REP, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    if (hi == k)
    {
        vcmpvs_lt(m2, negOrd, -static_cast<float>(lo) + 0.5f, REP, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    vcmpvs_lt(m0, negOrd, -static_cast<float>(lo) + 0.5f, REP, 1, 1, 8, 8);
    vcmpvs_gt(m1, negOrd, -static_cast<float>(hi) + 0.5f, REP, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(m2), reinterpret_cast<__ubuf__ uint16_t*>(m0),
         reinterpret_cast<__ubuf__ uint16_t*>(m1), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t INV_B>
__aicore__ inline void emit_inv_slice(__gm__ int32_t* inverse, __ubuf__ float* sA, __ubuf__ float* sB,
                                      __ubuf__ float* subS, __ubuf__ uint32_t* subG, __ubuf__ uint32_t* invL,
                                      __ubuf__ uint32_t* ord, __ubuf__ uint32_t* gid, __ubuf__ uint8_t* m2,
                                      int32_t k, int32_t lo, int32_t cnt)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(subS), ord,
              reinterpret_cast<__ubuf__ uint32_t*>(m2), 1, 1, 0, 8, 8);
    vreducev2(subG, gid, reinterpret_cast<__ubuf__ uint32_t*>(m2), 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = rsort<INV_B>(sA, sB, subS, subG);
    ext_idx<INV_B>(invL, p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_i32_slice_to_gm(inverse, reinterpret_cast<__ubuf__ int32_t*>(invL), lo, cnt);
}

__aicore__ inline void build_neg_keys_512(__ubuf__ float* sc, __ubuf__ float* sf, __ubuf__ float* tf,
                                          __ubuf__ int32_t* s, __ubuf__ int32_t* t,
                                          int32_t k, int32_t nodes)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(sf, s, 8, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vconv_s322f32(tf, t, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(k));
    vmuls(sc, sf, -static_cast<float>(nodes), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(sc, sc, tf, 1, 1, 1, 1, 8, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    if (k < 448) { pad_tail<512>(sc, k, -3.4e38f); }
}

__aicore__ inline void build_neg_keys_512_full(__ubuf__ float* sc, __ubuf__ float* sf, __ubuf__ float* tf,
                                               __ubuf__ int32_t* s, __ubuf__ int32_t* t,
                                               int32_t k, int32_t nodes)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_s322f32(sf, s, 8, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vconv_s322f32(tf, t, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(sc, sf, -static_cast<float>(nodes), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(sc, sc, tf, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (k < 512) { pad_tail<512>(sc, k, -3.4e38f); }
}

__aicore__ inline void ub_accum_group_gm_attr(__gm__ const float* attr, __ubuf__ const uint32_t* ord,
                                              __ubuf__ float* a0, __ubuf__ float* a1,
                                              int32_t e0, int32_t i, int32_t q, int32_t d, uint16_t dblk)
{
    copy_gm_to_ubuf(a0, const_cast<__gm__ float*>(attr + e0 * d), 0, 1, dblk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    #pragma clang loop unroll(disable)
    for (int32_t k = i + 1; k < q; ++k)
    {
        int32_t ek = static_cast<int32_t>(ord[k]);
        copy_gm_to_ubuf(a1, const_cast<__gm__ float*>(attr + ek * d), 0, 1, dblk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(d));
        vadd(a0, a0, a1, 1, 1, 1, 1, 8, 8, 8);
        set_mask_norm();
        set_vector_mask(-1ULL, -1ULL);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void ub_emit_all_gm_attr(
    __ubuf__ const int32_t* s, __ubuf__ const int32_t* t, __ubuf__ const uint32_t* ord,
    __gm__ int32_t* inverse, __gm__ const float* attr,
    __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    __ubuf__ int32_t* invL, __ubuf__ int32_t* os, __ubuf__ int32_t* od,
    __ubuf__ float* a0, __ubuf__ float* a1, int32_t k, int32_t d, uint16_t dblk)
{
#ifdef __DAV_C220_VEC__
    int32_t g = 0;
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; )
    {
        int32_t e0 = static_cast<int32_t>(ord[i]);
        int32_t s0 = s[e0];
        int32_t t0 = t[e0];
        os[g] = s0;
        od[g] = t0;
        invL[e0] = g;
        int32_t q = i + 1;
        #pragma clang loop unroll(disable)
        while (q < k && s[ord[q]] == s0 && t[ord[q]] == t0) { invL[ord[q]] = g; ++q; }
        ub_accum_group_gm_attr(attr, ord, a0, a1, e0, i, q, d, dblk);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(outAttr + g * d, a0, 0, 1, dblk, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        ++g;
        i = q;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(inverse, invL, 0, 1, static_cast<uint32_t>(k * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outSrc, os, 0, 1, static_cast<uint32_t>(g * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, od, 0, 1, static_cast<uint32_t>(g * 4), 0, 0, 0, 0);
#endif
}

__aicore__ __attribute__((always_inline)) inline void ub_bucket_pairs_emit(
    __ubuf__ const int32_t* s, __ubuf__ const int32_t* t, __ubuf__ uint32_t* subG,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    __ubuf__ int32_t* os, __ubuf__ int32_t* od, __ubuf__ float* a0, __ubuf__ float* a1,
    int32_t k, int32_t loS, int32_t hiS, int32_t octOff, int32_t d, uint16_t dblk)
{
#ifdef __DAV_C220_VEC__
    int32_t n = 0;
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i)
    {
        if (s[i] >= loS && s[i] < hiS) { subG[n++] = static_cast<uint32_t>(i); }
    }
    ub_shell_sort(s, t, subG, n);
    int32_t ng = n >> 1;
    #pragma clang loop unroll(disable)
    for (int32_t j = 0; j < ng; ++j)
    {
        int32_t e0 = static_cast<int32_t>(subG[2 * j]);
        int32_t e1 = static_cast<int32_t>(subG[2 * j + 1]);
        os[j] = s[e0];
        od[j] = t[e0];
        copy_gm_to_ubuf(a0, const_cast<__gm__ float*>(attr + e0 * d), 0, 1, dblk, 0, 0);
        copy_gm_to_ubuf(a1, const_cast<__gm__ float*>(attr + e1 * d), 0, 1, dblk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(d));
        vadd(a0, a0, a1, 1, 1, 1, 1, 8, 8, 8);
        set_mask_norm();
        set_vector_mask(-1ULL, -1ULL);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(outAttr + (octOff + j) * d, a0, 0, 1, dblk, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(outSrc + octOff, os, 0, 1, static_cast<uint32_t>(ng * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst + octOff, od, 0, 1, static_cast<uint32_t>(ng * 4), 0, 0, 0, 0);
#endif
}

template <int32_t SHIFT, uint16_t DBLK>
__aicore__ inline void load_pair_one(__ubuf__ float* a0, __ubuf__ float* a1,
                                     __gm__ const float* attr, uint64_t pr, int32_t j)
{
    auto* p0 = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(pr) << SHIFT));
    auto* p1 = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(pr >> 32) << SHIFT));
    copy_gm_to_ubuf(a0 + (j << SHIFT), p0, 0, 1, DBLK, 0, 0);
    copy_gm_to_ubuf(a1 + (j << SHIFT), p1, 0, 1, DBLK, 0, 0);
}

template <int32_t SHIFT, uint16_t DBLK>
__aicore__ inline void load_pairs_s(__ubuf__ float* a0, __ubuf__ float* a1, __gm__ const float* attr,
                                    const __ubuf__ uint64_t* id64, int32_t j0, int32_t j1)
{
    int32_t j = j0;
    for (; j + 3 < j1; j += 4)
    {
        load_pair_one<SHIFT, DBLK>(a0, a1, attr, id64[j], j);
        load_pair_one<SHIFT, DBLK>(a0, a1, attr, id64[j + 1], j + 1);
        load_pair_one<SHIFT, DBLK>(a0, a1, attr, id64[j + 2], j + 2);
        load_pair_one<SHIFT, DBLK>(a0, a1, attr, id64[j + 3], j + 3);
    }
    for (; j < j1; ++j) { load_pair_one<SHIFT, DBLK>(a0, a1, attr, id64[j], j); }
}

__aicore__ inline void load_row_pair_d256(__ubuf__ float* aa, __gm__ const float* attr,
                                          uint64_t pr, int32_t baseOff)
{
    auto* p0 = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(pr) << 8));
    auto* p1 = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(pr >> 32) << 8));
    copy_gm_to_ubuf(aa + (baseOff << 8), p0, 0, 1, 32, 0, 0);
    copy_gm_to_ubuf(aa + ((baseOff + 1) << 8), p1, 0, 1, 32, 0, 0);
}

__aicore__ inline void load_rows_d256(__ubuf__ float* aa, __gm__ const float* attr,
                                      const __ubuf__ uint32_t* ord, const __ubuf__ uint64_t* o64,
                                      int32_t aR0, int32_t k0, int32_t k1)
{
    int32_t k = k0;
    if ((k & 1) != 0 && k < k1)
    {
        auto* p = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(ord[k]) << 8));
        copy_gm_to_ubuf(aa + ((k - aR0) << 8), p, 0, 1, 32, 0, 0);
        ++k;
    }
    for (; k + 7 < k1; k += 8)
    {
        int32_t h = k >> 1;
        load_row_pair_d256(aa, attr, o64[h], k - aR0);
        load_row_pair_d256(aa, attr, o64[h + 1], k + 2 - aR0);
        load_row_pair_d256(aa, attr, o64[h + 2], k + 4 - aR0);
        load_row_pair_d256(aa, attr, o64[h + 3], k + 6 - aR0);
    }
    for (; k + 1 < k1; k += 2) { load_row_pair_d256(aa, attr, o64[k >> 1], k - aR0); }
    if (k < k1)
    {
        auto* p = const_cast<__gm__ float*>(attr + (static_cast<uint32_t>(ord[k]) << 8));
        copy_gm_to_ubuf(aa + ((k - aR0) << 8), p, 0, 1, 32, 0, 0);
    }
}

}  // namespace g71c

#endif  // COALESCE_EMIT_UTILS_H_

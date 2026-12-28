/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COALESCE_SMALL_KERNELS_H_
#define COALESCE_SMALL_KERNELS_H_

#include "coalesce_emit_utils.h"

namespace g71c
{

__aicore__ inline void swap_key_ord(uint64_t& a, uint64_t& b, int32_t& oa, int32_t& ob)
{
    if (b < a)
    {
        uint64_t tk = a;
        a = b;
        b = tk;
        int32_t to = oa;
        oa = ob;
        ob = to;
    }
}

__aicore__ inline void tiny_k3_fast_path(__ubuf__ uint32_t* s, __ubuf__ uint32_t* t, __ubuf__ float* a,
                                         __ubuf__ int32_t* os, __ubuf__ int32_t* od,
                                         __ubuf__ float* oa, __ubuf__ int32_t* inv,
                                         __gm__ int32_t* outSrc, __gm__ int32_t* outDst,
                                         __gm__ int32_t* inverse, __gm__ float* outAttr)
{
    uint64_t k0 = (static_cast<uint64_t>(s[0]) << 32) | t[0];
    uint64_t k1 = (static_cast<uint64_t>(s[1]) << 32) | t[1];
    uint64_t k2 = (static_cast<uint64_t>(s[2]) << 32) | t[2];
    int32_t o0 = 0;
    int32_t o1 = 1;
    int32_t o2 = 2;
    swap_key_ord(k0, k1, o0, o1);
    swap_key_ord(k1, k2, o1, o2);
    swap_key_ord(k0, k1, o0, o1);

    int32_t eq1 = (k1 == k0) ? 1 : 0;
    int32_t eq2 = (k2 == k1) ? 1 : 0;
    int32_t g1 = 1 - eq1;
    int32_t g2 = g1 + (1 - eq2);
    inv[o0] = 0;
    inv[o1] = g1;
    inv[o2] = g2;
    os[0] = static_cast<int32_t>(k0 >> 32);
    od[0] = static_cast<int32_t>(k0);
    if (eq1 == 0) { os[1] = static_cast<int32_t>(k1 >> 32); od[1] = static_cast<int32_t>(k1); }
    if (eq2 == 0) { os[g2] = static_cast<int32_t>(k2 >> 32); od[g2] = static_cast<int32_t>(k2); }
    const uint32_t nb = static_cast<uint32_t>((g2 + 1) * 4);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(outSrc, os, 0, 1, nb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, od, 0, 1, nb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(inverse, inv, 0, 1, 12U, 0, 0, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    float r[3] = { a[o0], 0.0f, 0.0f };
    r[g1] += a[o1];
    r[g2] += a[o2];
    oa[0] = r[0];
    oa[1] = r[1];
    oa[2] = r[2];
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(outAttr, oa, 0, 1, nb, 0, 0, 0, 0);
}

__aicore__ inline int32_t tiny_k4_sort_group(__ubuf__ uint32_t* s, __ubuf__ uint32_t* t,
                                             __ubuf__ int32_t* os, __ubuf__ int32_t* od,
                                             __ubuf__ int32_t* inv, int32_t* ord, int32_t* grp, int32_t k)
{
    uint64_t keys[4];
    int32_t ng = 0;
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i)
    {
        keys[i] = (static_cast<uint64_t>(s[i]) << 32) | t[i];
        ord[i] = i;
    }
    #pragma clang loop unroll(disable)
    for (int32_t i = 1; i < k; ++i)
    {
        uint64_t kv = keys[i];
        int32_t ov = ord[i];
        int32_t j = i - 1;
        while (j >= 0 && keys[j] > kv) { keys[j + 1] = keys[j]; ord[j + 1] = ord[j]; --j; }
        keys[j + 1] = kv;
        ord[j + 1] = ov;
    }
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i)
    {
        if (i == 0 || keys[i] != keys[i - 1])
        {
            os[ng] = static_cast<int32_t>(keys[i] >> 32);
            od[ng] = static_cast<int32_t>(keys[i]);
            ++ng;
        }
        grp[i] = ng - 1;
        inv[ord[i]] = ng - 1;
    }
    return ng;
}

__aicore__ inline void g71c_tiny_k3_1b(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    if (get_subblockid() != 0) { return; }
    const int32_t k = meta_K(meta);
    __ubuf__ uint32_t* s = ub<uint32_t>(0);
    __ubuf__ uint32_t* t = ub<uint32_t>(32);
    __ubuf__ float* a = ub<float>(64);
    __ubuf__ int32_t* os = ub<int32_t>(96);
    __ubuf__ int32_t* od = ub<int32_t>(128);
    __ubuf__ float* oa = ub<float>(160);
    __ubuf__ int32_t* inv = ub<int32_t>(192);

    copy_gm_to_ubuf(s, const_cast<__gm__ int32_t*>(src), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(t, const_cast<__gm__ int32_t*>(dst), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(a, const_cast<__gm__ float*>(attr), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (k == 3)
    {
        tiny_k3_fast_path(s, t, a, os, od, oa, inv, outSrc, outDst, inverse, outAttr);
        return;
    }
    int32_t ord[4];
    int32_t grp[4];
    int32_t ng = tiny_k4_sort_group(s, t, os, od, inv, ord, grp, k);
    const uint32_t nb = static_cast<uint32_t>(ng * 4);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(outSrc, os, 0, 1, nb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, od, 0, 1, nb, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(inverse, inv, 0, 1, static_cast<uint32_t>(k * 4), 0, 0, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    #pragma clang loop unroll(disable)
    for (int32_t g = 0; g < ng; ++g) { oa[g] = 0.0f; }
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < k; ++i) { oa[grp[i]] += a[ord[i]]; }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(outAttr, oa, 0, 1, nb, 0, 0, 0, 0);
}

__aicore__ inline void kp1_emit_indices(__gm__ const int32_t* src, __gm__ const int32_t* dst,
                                        __gm__ int32_t* inverse, __gm__ int32_t* outSrc,
                                        __gm__ int32_t* outDst, int32_t k, bool isN1)
{
    __ubuf__ int32_t* zp = ub<int32_t>(0);
    __ubuf__ int32_t* sp = ub<int32_t>(8192);
    __ubuf__ int32_t* tp = ub<int32_t>(8224);
    if (!isN1)
    {
        copy_gm_to_ubuf(sp, const_cast<__gm__ int32_t*>(src), 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(tp, const_cast<__gm__ int32_t*>(dst), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    vector_dup(zp, 0, static_cast<uint8_t>((k + 63) >> 6), 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_i32_slice_to_gm(inverse, zp, 0, k);
    if (isN1)
    {
        copy_ubuf_to_gm_align_b32(outSrc, zp, 0, 1, 4U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(outDst, zp, 0, 1, 4U, 0, 0, 0, 0);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(outSrc, sp, 0, 1, 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, tp, 0, 1, 4U, 0, 0, 0, 0);
}

__aicore__ inline void kp1_reduce_256_to_8(__ubuf__ float* b0)
{
    vadd(b0, b0, b0 + 256, 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b0, b0, b0 + 128, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b0, b0, b0 + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadd(b0, b0, b0 + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadd(b0, b0, b0 + 16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    vadd(b0, b0, b0 + 8, 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void kp1_d8_load_hi(__gm__ const float* attr, __ubuf__ float* b0, int32_t k)
{
    __ubuf__ float* b1 = ub<float>(4352);
    __ubuf__ float* b2 = ub<float>(8704);
    __ubuf__ float* b3 = ub<float>(13056);
    copy_gm_to_ubuf(b0, const_cast<__gm__ float*>(attr), 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(b1, const_cast<__gm__ float*>(attr + 1024), 0, 1, 128, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(b2, const_cast<__gm__ float*>(attr + 2048), 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(b3, const_cast<__gm__ float*>(attr + 3072), 0, 1, static_cast<uint16_t>(k - 384), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vadd(b0, b0, b1, 16, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>((k - 384) * 8));
    vadd(b2, b2, b3, 1, 1, 1, 1, 8, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vadd(b0, b0, b2, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void kp1_d8_load_lo(__gm__ const float* attr, __ubuf__ float* b0, int32_t k)
{
    copy_gm_to_ubuf(b0, const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>(k), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (k > 256)
    {
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>((k - 256) * 8));
        vadd(b0, b0, b0 + 2048, 1, 1, 1, 1, 8, 8, 8);
        set_mask_norm();
        set_vector_mask(-1ULL, -1ULL);
        pipe_barrier(PIPE_V);
    }
    vadd(b0, b0, b0 + 1024, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void g71c_kp1_d8_1b(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    uint64_t meta)
{
    if ASCEND_IS_AIC { return; }
    const int32_t k = meta_K(meta);
    if (get_subblockid() == 1) { kp1_emit_indices(src, dst, inverse, outSrc, outDst, k, meta_Kp(meta) != 0); return; }
    __ubuf__ float* b0 = ub<float>(0);
    if (k > 384) { kp1_d8_load_hi(attr, b0, k); } else { kp1_d8_load_lo(attr, b0, k); }
    vadd(b0, b0, b0 + 512, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    kp1_reduce_256_to_8(b0);
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outAttr, b0, 0, 1, 1, 0, 0);
}

__aicore__ inline void kp1_d4_load_hi(__gm__ const float* attr, __ubuf__ float* b0,
                                      __ubuf__ float* b1, __ubuf__ uint64_t* g64, int32_t k)
{
    __ubuf__ float* b2 = ub<float>(4608);
    __ubuf__ float* b3 = ub<float>(6912);
    copy_gm_to_ubuf(b0, const_cast<__gm__ float*>(attr), 0, 1, 64, 0, 0);
    copy_gm_to_ubuf(b1, const_cast<__gm__ float*>(attr + 512), 0, 1, 64, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(b2, const_cast<__gm__ float*>(attr + 1024), 0, 1, 64, 0, 0);
    auto tailBlk = static_cast<uint16_t>(((k - 384) * 4 + 7) >> 3);
    copy_gm_to_ubuf(b3, const_cast<__gm__ float*>(attr + 1536), 0, 1, tailBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    g64[0] = 0x0000001400000010ULL;
    g64[1] = 0x0000001C00000018ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vadd(b0, b0, b1, 8, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>((k - 384) * 4));
    vadd(b2, b2, b3, 1, 1, 1, 1, 8, 8, 8);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    pipe_barrier(PIPE_V);
    vadd(b0, b0, b2, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void kp1_d4_load_lo(__gm__ const float* attr, __ubuf__ float* b0,
                                      __ubuf__ uint64_t* g64, int32_t k)
{
    copy_gm_to_ubuf(b0, const_cast<__gm__ float*>(attr), 0, 1, static_cast<uint16_t>((k * 4 + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    g64[0] = 0x0000001400000010ULL;
    g64[1] = 0x0000001C00000018ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (k > 256)
    {
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>((k - 256) * 4));
        vadd(b0, b0, b0 + 1024, 1, 1, 1, 1, 8, 8, 8);
        set_mask_norm();
        set_vector_mask(-1ULL, -1ULL);
        pipe_barrier(PIPE_V);
    }
    vadd(b0, b0, b0 + 512, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void g71c_kp1_d4_1b(
    __gm__ const int32_t* src, __gm__ const int32_t* dst, __gm__ int32_t* inverse,
    __gm__ const float* attr, __gm__ int32_t* outSrc, __gm__ int32_t* outDst, __gm__ float* outAttr,
    int32_t k)
{
    if ASCEND_IS_AIC { return; }
    if (get_subblockid() == 1)
    {
        kp1_emit_indices(src, dst, inverse, outSrc, outDst, k, false);
        return;
    }
    __ubuf__ float* b0 = ub<float>(0);
    __ubuf__ float* b1 = ub<float>(2304);
    __ubuf__ uint32_t* goff = ub<uint32_t>(9216);
    __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(goff);
    if (k > 384) { kp1_d4_load_hi(attr, b0, b1, g64, k); }
    else { kp1_d4_load_lo(attr, b0, g64, k); }
    kp1_reduce_256_to_8(b0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    set_vector_mask(0ULL, 0xFULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(b1), goff,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(b0)), 8, 1);
    pipe_barrier(PIPE_V);
    vadd(b0, b0, b1, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(outAttr, b0, 0, 1, 16U, 0, 0, 0, 0);
}

}  // namespace g71c

#endif  // COALESCE_SMALL_KERNELS_H_

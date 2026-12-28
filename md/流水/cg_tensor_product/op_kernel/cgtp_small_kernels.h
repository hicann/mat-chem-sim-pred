/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_SMALL_KERNELS_H_
#define CGTP_SMALL_KERNELS_H_

#include "cgtp_vbrcb.h"
#include "cgtp_cube5_aiv_rescue.h"
#include "cgtp_small_soa.h"

// Kernel 1: Unit Scalar
__aicore__ inline void k_v16_s1(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W, __gm__ float* out, int32_t out_n)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() != 0) return;
    {
#pragma clang fp contract(off)
        __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(0ULL);
        __ubuf__ float* ub = reinterpret_cast<__ubuf__ float*>(64ULL);
        __ubuf__ float* uw = reinterpret_cast<__ubuf__ float*>(128ULL);
        __ubuf__ float* uo = reinterpret_cast<__ubuf__ float*>(192ULL);
        copy_gm_to_ubuf(ua, const_cast<__gm__ float*>(a), 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(ub, const_cast<__gm__ float*>(b), 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(uw, const_cast<__gm__ float*>(W), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        uo[0] = (uw[0] * ub[0]) * ua[0];
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(out, uo, 0, 1, static_cast<uint32_t>(out_n * 4), 0, 0, 0u, 0u);
    }
#endif
}

#ifdef __DAV_C220_VEC__
__aicore__ inline void r1_scalar_scatter_and_store(
    __gm__ float* out, __ubuf__ float* uo, const __ubuf__ float* uPo,
    const __ubuf__ int32_t* up, int32_t P, int32_t lo, int32_t width)
{
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (int32_t i = 0; i < width; ++i) uo[i] = 0.0f;
    for (int32_t p = 0; p < P; ++p) {
        const int32_t wo = 2 * up[p * 4 + 0] + 1;
        const int32_t oo = up[p * 4 + 3];
        for (int32_t mo = 0; mo < wo; ++mo) uo[oo + mo] += uPo[p * lo + mo];
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(out, uo, 0, 1, static_cast<uint32_t>(width * 4), 0, 0, 0u, 0u);
}

__aicore__ inline bool r1_w2_1_try_fast_store(
    __gm__ float* out, __ubuf__ float* uWr, __ubuf__ float* uAB, __ubuf__ float* uPr,
    __ubuf__ float* uPo, __ubuf__ float* uo, const __ubuf__ int32_t* up,
    int32_t P, int32_t lo, int32_t width)
{
    if (P == 1 && lo == width) {
        vmul(uPr, uWr, uAB, static_cast<uint8_t>(width), 1, 1, 1, 1, 1, 0);
        pipe_barrier(PIPE_V);
        vcadd(uo, uPr, static_cast<uint8_t>(width), 1, 1, 1, false);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(out, uo, 0, 1, static_cast<uint32_t>(width * 4), 0, 0, 0u, 0u);
        return true;
    }
    if (P == 2 && lo == width) {
        vadd(uPo, uWr, uWr + lo * 8, static_cast<uint8_t>(width), 1, 1, 1, 1, 1, 1);
        pipe_barrier(PIPE_V);
        vmul(uPr, uPo, uAB, static_cast<uint8_t>(width), 1, 1, 1, 1, 1, 0);
        pipe_barrier(PIPE_V);
        vcadd(uo, uPr, static_cast<uint8_t>(width), 1, 1, 1, false);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const bool same_full = (up[3] == 0 && up[7] == 0 && (2 * up[0] + 1) == width && (2 * up[4] + 1) == width);
        if (same_full) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_b32(out, uo, 0, 1, static_cast<uint32_t>(width * 4), 0, 0, 0u, 0u);
            return true;
        }
    } else {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    return false;
}
#endif

// Kernel 2: Single-Row w2==1
__aicore__ inline void k_v16_r1_w2_1(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ const int32_t* path, __gm__ float* out, uint64_t shape_bits)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() != 0) return;
    const int32_t w1     = static_cast<int32_t>(shape_bits & 0x3FULL);
    const int32_t lo     = static_cast<int32_t>((shape_bits >> 12) & 0xFFFULL);
    const int32_t width  = static_cast<int32_t>((shape_bits >> 24) & 0xFFFFULL);
    const int32_t P      = static_cast<int32_t>((shape_bits >> 40) & 0xFFFFULL);
    const int32_t n_rows = P * lo;

    __ubuf__ float*   ua  = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float*   ub  = reinterpret_cast<__ubuf__ float*>(64ULL);
    __ubuf__ int32_t* up  = reinterpret_cast<__ubuf__ int32_t*>(128ULL);
    __ubuf__ float*   uAB = reinterpret_cast<__ubuf__ float*>(256ULL);
    __ubuf__ float*   uWr = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ float*   uPr = reinterpret_cast<__ubuf__ float*>(1024ULL);
    __ubuf__ float*   uPo = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float*   uo  = reinterpret_cast<__ubuf__ float*>(2048ULL);

    copy_gm_to_ubuf(ub, const_cast<__gm__ float*>(b), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    copy_gm_to_ubuf(ua, const_cast<__gm__ float*>(a), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint32_t w1_bytes = static_cast<uint32_t>(w1 * 4);
    copy_gm_to_ubuf_align_b32(uWr, const_cast<__gm__ float*>(W), 0, static_cast<uint16_t>(n_rows),
                              w1_bytes, 0, 0, 0u, 0u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (P > 1 || lo != width) {
        copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(path), 0, 1, static_cast<uint16_t>((P * 4 + 7) >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    float b0 = ub[0];
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_vector_mask(0ULL, (1ULL << w1) - 1ULL);
    vmuls(uAB, ua, b0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (r1_w2_1_try_fast_store(out, uWr, uAB, uPr, uPo, uo, up, P, lo, width)) return;

    vmul(uPr, uWr, uAB, static_cast<uint8_t>(n_rows), 1, 1, 1, 1, 1, 0);
    pipe_barrier(PIPE_V);
    vcadd(uPo, uPr, static_cast<uint8_t>(n_rows), 1, 1, 1, false);
    r1_scalar_scatter_and_store(out, uo, uPo, up, P, lo, width);
#endif
}

#ifdef __DAV_C220_VEC__
__aicore__ inline void r1_k9_init_gather_offs(__ubuf__ uint64_t* u_o64, int32_t w1, int32_t w2, int32_t K) {
    const uint32_t s = static_cast<uint32_t>(w2 * 4);
    const uint32_t r1 = static_cast<uint32_t>(K * 4);
    const int32_t h = w1 * 4;
    u_o64[0] = 0ULL | (4ULL << 32);
    u_o64[1] = 8ULL;
    u_o64[4] = static_cast<uint64_t>(s) | (static_cast<uint64_t>(s + 4u) << 32);
    u_o64[5] = static_cast<uint64_t>(s + 8u);
    u_o64[8] = static_cast<uint64_t>(2u * s) | (static_cast<uint64_t>(2u * s + 4u) << 32);
    u_o64[9] = static_cast<uint64_t>(2u * s + 8u);
    u_o64[h + 0] = static_cast<uint64_t>(r1) | (static_cast<uint64_t>(r1 + 4u) << 32);
    u_o64[h + 1] = static_cast<uint64_t>(r1 + 8u);
    u_o64[h + 4] = static_cast<uint64_t>(r1 + s) | (static_cast<uint64_t>(r1 + s + 4u) << 32);
    u_o64[h + 5] = static_cast<uint64_t>(r1 + s + 8u);
    u_o64[h + 8] = static_cast<uint64_t>(r1 + 2u * s) | (static_cast<uint64_t>(r1 + 2u * s + 4u) << 32);
    u_o64[h + 9] = static_cast<uint64_t>(r1 + 2u * s + 8u);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

__aicore__ inline void r1_k9_dma_and_outer_ab(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W, __gm__ const int32_t* path,
    int32_t w1, int32_t w2, int32_t K, int32_t P, int32_t n_rows, bool direct_p1, uint64_t m_w2)
{
    __ubuf__ float*    ua    = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float*    ub    = reinterpret_cast<__ubuf__ float*>(256ULL);
    __ubuf__ int32_t*  up    = reinterpret_cast<__ubuf__ int32_t*>(512ULL);
    __ubuf__ uint64_t* u_o64 = reinterpret_cast<__ubuf__ uint64_t*>(768ULL);
    __ubuf__ float*    uA_b  = reinterpret_cast<__ubuf__ float*>(1280ULL);
    __ubuf__ float*    uAB   = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float*    uw    = reinterpret_cast<__ubuf__ float*>(2048ULL);

    copy_gm_to_ubuf(ub, const_cast<__gm__ float*>(b), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(ua, const_cast<__gm__ float*>(a), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(uw, const_cast<__gm__ float*>(W), 0, 1, static_cast<uint16_t>((n_rows * K + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (!direct_p1) {
        copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(path), 0, 1, static_cast<uint16_t>((P * 4 + 7) >> 3), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }

    r1_k9_init_gather_offs(u_o64, w1, w2, K);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uA_b), reinterpret_cast<__ubuf__ uint32_t*>(ua), 1, 8, 1);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, m_w2);
    vmul(uAB, uA_b, ub, static_cast<uint8_t>(w1), 1, 1, 1, 1, 1, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void r1_k9_gather_w(
    __ubuf__ float* uWr, __ubuf__ uint32_t* u_off, __ubuf__ float* uw,
    int32_t w1, int32_t K, int32_t n_rows, uint64_t gmask1, uint64_t gmask2)
{
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t wbase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uw));
    set_vector_mask(0ULL, gmask2);
    int32_t r = 0;
    for (; r + 1 < n_rows; r += 2) {
        const uint32_t addr = wbase + static_cast<uint32_t>(r * K * 4);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(uWr + r * w1 * 8), u_off, addr, 1, 1);
    }
    if (r < n_rows) {
        set_vector_mask(0ULL, gmask1);
        const uint32_t addr = wbase + static_cast<uint32_t>(r * K * 4);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(uWr + r * w1 * 8), u_off, addr, 1, 1);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline bool r1_k9_try_p2_reduce(
    __gm__ float* out, __ubuf__ float* uo, __ubuf__ float* uPo,
    const __ubuf__ int32_t* up, __ubuf__ uint64_t* u_pm, int32_t lo, int32_t width)
{
    const int32_t wo0 = 2 * up[0] + 1;
    const int32_t oo0 = up[3];
    const int32_t wo1 = 2 * up[4] + 1;
    const int32_t oo1 = up[7];
    const uint64_t m0 = (((1ULL << wo0) - 1ULL) << oo0);
    const uint64_t m1 = (((1ULL << wo1) - 1ULL) << oo1);
    if ((m0 & m1) != 0ULL || (m0 | m1) != ((1ULL << width) - 1ULL) || oo0 != 0) {
        return false;
    }
    u_pm[0] = ((1ULL << wo0) - 1ULL) | (((1ULL << wo1) - 1ULL) << lo);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);
    set_vector_mask(-1ULL, -1ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(uo), reinterpret_cast<__ubuf__ uint32_t*>(uPo),
              reinterpret_cast<__ubuf__ uint32_t*>(u_pm), 1, 1, 0, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(out, uo, 0, 1, static_cast<uint32_t>(width * 4), 0, 0, 0u, 0u);
    return true;
}
__aicore__ inline void r1_k9_contract_and_store(
    __gm__ float* out, int32_t w1, int32_t P, int32_t lo, int32_t width, int32_t n_rows, bool direct_p1)
{
    __ubuf__ int32_t*  up   = reinterpret_cast<__ubuf__ int32_t*>(512ULL);
    __ubuf__ uint64_t* u_pm = reinterpret_cast<__ubuf__ uint64_t*>(1024ULL);
    __ubuf__ float*    uAB  = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float*    uWr  = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float*    uPr  = reinterpret_cast<__ubuf__ float*>(6144ULL);
    __ubuf__ float*    uPo  = reinterpret_cast<__ubuf__ float*>(8192ULL);
    __ubuf__ float*    uo   = reinterpret_cast<__ubuf__ float*>(8448ULL);
    const uint8_t r_st = static_cast<uint8_t>(w1);

    if (direct_p1) {
        vmul(uPr, uWr, uAB, static_cast<uint8_t>(width), 1, 1, 1, r_st, r_st, 0);
        pipe_barrier(PIPE_V);
        vcadd(uo, uPr, static_cast<uint8_t>(width), 1, 1, r_st, false);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(out, uo, 0, 1, static_cast<uint32_t>(width * 4), 0, 0, 0u, 0u);
        return;
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    vmul(uPr, uWr, uAB, static_cast<uint8_t>(n_rows), 1, 1, 1, r_st, r_st, 0);
    pipe_barrier(PIPE_V);
    vcadd(uPo, uPr, static_cast<uint8_t>(n_rows), 1, 1, r_st, false);
    if (P == 2 && r1_k9_try_p2_reduce(out, uo, uPo, up, u_pm, lo, width)) return;
    r1_scalar_scatter_and_store(out, uo, uPo, up, P, lo, width);
}
#endif

// Kernel 3: Single-Row w2>1
__aicore__ inline void k_v16_r1_k9(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ const int32_t* path, __gm__ float* out, uint64_t shape_bits)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() != 0) return;
    const int32_t w1     = static_cast<int32_t>(shape_bits & 0x3FULL);
    const int32_t w2     = static_cast<int32_t>((shape_bits >> 6) & 0x3FULL);
    const int32_t lo     = static_cast<int32_t>((shape_bits >> 12) & 0xFFFULL);
    const int32_t width  = static_cast<int32_t>((shape_bits >> 24) & 0xFFFFULL);
    const int32_t P      = static_cast<int32_t>((shape_bits >> 40) & 0xFFFFULL);
    const int32_t K      = w1 * w2;
    const int32_t n_rows = P * lo;
    const bool direct_p1 = (P == 1 && lo == width);
    const uint64_t m_w2  = (1ULL << w2) - 1ULL;
    uint64_t gmask1 = m_w2;
    if (w1 >= 2) gmask1 |= (m_w2 << 8);
    if (w1 >= 3) gmask1 |= (m_w2 << 16);
    const uint64_t gmask2 = gmask1 | (gmask1 << (w1 * 8));

    r1_k9_dma_and_outer_ab(a, b, W, path, w1, w2, K, P, n_rows, direct_p1, m_w2);

    __ubuf__ uint32_t* u_off = reinterpret_cast<__ubuf__ uint32_t*>(768ULL);
    __ubuf__ float*    uw    = reinterpret_cast<__ubuf__ float*>(2048ULL);
    __ubuf__ float*    uWr   = reinterpret_cast<__ubuf__ float*>(4096ULL);
    r1_k9_gather_w(uWr, u_off, uw, w1, K, n_rows, gmask1, gmask2);
    set_vector_mask(0ULL, gmask1);
    r1_k9_contract_and_store(out, w1, P, lo, width, n_rows, direct_p1);
#endif
}

// Kernel 5: Unified 3x3 Batched VBRCB
__aicore__ inline void k_v16_vbrcb(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ const int32_t* path, __gm__ float* out, int64_t BN, uint64_t meta)
{
#ifdef __DAV_C220_VEC__
    const cgtp_v4_ns::PackedDims d = cgtp_v4_ns::decode_dims_wide(meta);
    cgtp_v4_ns::run_vbrcb_3x3(a, b, W, path, out, BN, d);
#endif
}

// Kernel 6: Large Batched 5-MAD Cube+AIV
__aicore__ inline void k_v16_cube5(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ const int32_t* path, __gm__ float* out, __gm__ uint8_t* ws,
    int64_t BN, uint64_t meta)
{
    const cgtp_v4_ns::PackedDims d = cgtp_v4_ns::decode_dims_wide(meta);
    cgtp_v4_ns::run_cube5_pipeline(a, b, W, path, out, ws, BN, d);
}

// Kernel 7: Universal MIX_AIC_1_2 Fallback
__aicore__ inline void k_v16_general(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ const int32_t* path, __gm__ float* out, int64_t BN, uint64_t meta)
{
#ifdef __DAV_C220_VEC__
    const cgtp_v4_ns::PackedDims d = cgtp_v4_ns::decode_dims_wide(meta);
    cgtp_v4_ns::run_general_fallback(a, b, W, path, out, BN, d);
#endif
}

#endif  // CGTP_SMALL_KERNELS_H_

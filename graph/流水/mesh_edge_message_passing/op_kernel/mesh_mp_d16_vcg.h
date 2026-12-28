/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D16_VCG_H
#define MESH_MP_D16_VCG_H

#include "mesh_mp_aiv_utils.h"

namespace mesh_mp_aiv {

#ifdef __DAV_C220_VEC__

struct D16VcgBufs {
    __ubuf__ float* u_be;
    __ubuf__ float* u_bn;
    __ubuf__ float* u_Wes;
    __ubuf__ float* u_Wed;
    __ubuf__ float* u_Wea;
    __ubuf__ float* u_Wnn;
    __ubuf__ float* u_Wng;
    __ubuf__ float* u_node;
    __ubuf__ int32_t* u_esrc;
    __ubuf__ int32_t* u_edst;
    __ubuf__ float* u_df;
    __ubuf__ uint8_t* u_m0;
    __ubuf__ uint8_t* u_m1;
    __ubuf__ uint32_t* u_soff;
    __ubuf__ uint32_t* u_eoff;
    __ubuf__ float* u_Pdst;
    __ubuf__ float* u_no_base;
    __ubuf__ float* u_agg;
    __ubuf__ float* u_no;
    __ubuf__ uint32_t* u_iota;
    __ubuf__ int32_t* u_my_e;
    __ubuf__ int32_t* u_my_dst;
    __ubuf__ float* u_ea_all;
    __ubuf__ float* u_ns;
    __ubuf__ float* u_ea_p;
    __ubuf__ float* u_eo;
    __ubuf__ float* u_p0;
    __ubuf__ float* u_p1;
};

__aicore__ __attribute__((always_inline)) inline D16VcgBufs d16_vcg_init_bufs()
{
    D16VcgBufs b = {
        (__ubuf__ float*)0, (__ubuf__ float*)256, (__ubuf__ float*)512,
        (__ubuf__ float*)1536, (__ubuf__ float*)2560, (__ubuf__ float*)3584,
        (__ubuf__ float*)4608, (__ubuf__ float*)5632, (__ubuf__ int32_t*)7680,
        (__ubuf__ int32_t*)7936, (__ubuf__ float*)8192, (__ubuf__ uint8_t*)8448,
        (__ubuf__ uint8_t*)8704, (__ubuf__ uint32_t*)8960, (__ubuf__ uint32_t*)9216,
        (__ubuf__ float*)9472, (__ubuf__ float*)9984, (__ubuf__ float*)10496,
        (__ubuf__ float*)11008, (__ubuf__ uint32_t*)11520, (__ubuf__ int32_t*)11776,
        (__ubuf__ int32_t*)12032, (__ubuf__ float*)12288, (__ubuf__ float*)16384,
        (__ubuf__ float*)20480, (__ubuf__ float*)24576, (__ubuf__ float*)32768,
        (__ubuf__ float*)98304
    };
    return b;
}

__aicore__ __attribute__((always_inline)) inline void d16_vcg_issue_loads(
    const D16VcgBufs& b, GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn, int32_t N, int32_t E)
{
    copy_gm_to_ubuf(b.u_esrc, (__gm__ int32_t*)gm_ei, 0, 1, (uint16_t)(E >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_edst, (__gm__ int32_t*)gm_ei + E, 0, 1, (uint16_t)(E >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(b.u_be, (__gm__ float*)gm_be, 0, 1, 2, 0, 0);
    copy_gm_to_ubuf(b.u_bn, (__gm__ float*)gm_bn, 0, 1, 2, 0, 0);
    copy_gm_to_ubuf(b.u_Wes, (__gm__ float*)gm_We, 0, 1, 96, 0, 0);
    copy_gm_to_ubuf(b.u_Wnn, (__gm__ float*)gm_Wn, 0, 1, 64, 0, 0);
    copy_gm_to_ubuf(b.u_node, (__gm__ float*)gm_node, 0, 1, (uint16_t)(N * 2), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(b.u_ea_all, (__gm__ float*)gm_ea, 0, 1, (uint16_t)(E * 2), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}

__aicore__ __attribute__((always_inline)) inline int32_t d16_vcg_filter_edges(
    const D16VcgBufs& b, int32_t E, int32_t n_lo, int32_t n_hi, int32_t my_n)
{
    vfill_f32(b.u_agg, 0.0f, my_n * 16);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup((__ubuf__ uint32_t*)b.u_soff, 0u, 1, 1, 1, 8, 8);
    vector_dup((__ubuf__ uint32_t*)b.u_eoff, 0u, 1, 1, 1, 8, 8);
    vector_dup((__ubuf__ uint32_t*)b.u_my_e, 0u, 1, 1, 1, 8, 8);
    vec_build_iota_u32(b.u_iota, b.u_df, E);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vec_range_mask_u16(b.u_m0, b.u_m1, b.u_df, b.u_edst, E, n_lo, n_hi);
    set_mask_count();
    set_vector_mask(0, (uint64_t)E);
    vreducev2((__ubuf__ uint32_t*)b.u_my_e, b.u_iota, (__ubuf__ uint32_t*)b.u_m1, 1, 1, 0, 8, 8);
    vreducev2((__ubuf__ uint32_t*)b.u_soff, (__ubuf__ uint32_t*)b.u_esrc,
              (__ubuf__ uint32_t*)b.u_m1, 1, 1, 0, 8, 8);
    vreducev2((__ubuf__ uint32_t*)b.u_my_dst, (__ubuf__ uint32_t*)b.u_edst,
              (__ubuf__ uint32_t*)b.u_m1, 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t tot = (int32_t)get_rsvd_cnt();
    if (tot > 0) {
        vconv_s322f32(b.u_df, (__ubuf__ int32_t*)b.u_soff, 1, 1, 1, 8, 8);
        vconv_s322f32(b.u_p0, b.u_my_e, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(b.u_df, b.u_df, 64.0f, 1, 1, 1, 8, 8);
        vmuls(b.u_p0, b.u_p0, 64.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r((__ubuf__ int32_t*)b.u_soff, b.u_df, 1, 1, 1, 8, 8);
        vconv_f322s32r((__ubuf__ int32_t*)b.u_eoff, b.u_p0, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    return tot;
}

__aicore__ __attribute__((always_inline)) inline void d16_vcg_node_base(
    const D16VcgBufs& b, int32_t n_lo, int32_t my_n)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint8_t rN = (uint8_t)my_n;
    uint8_t rN2 = (uint8_t)(my_n * 2);
    __ubuf__ float* my_nd = b.u_node + n_lo * 16;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vbrcb((__ubuf__ uint32_t*)(b.u_p0 + 0), (__ubuf__ uint32_t*)my_nd, 2, 16, rN2);
    vbrcb((__ubuf__ uint32_t*)(b.u_p0 + 8), (__ubuf__ uint32_t*)my_nd, 2, 16, rN2);
    pipe_barrier(PIPE_V);
    for (int32_t c = 0; c < 256; c += 64) {
        vmul(b.u_p1 + c, b.u_p0 + c, b.u_Wnn + c, rN, 1, 1, 1, 32, 32, 0);
        vmul(b.u_p0 + c, b.u_p0 + c, b.u_Wed + c, rN, 1, 1, 1, 32, 32, 0);
    }
    pipe_barrier(PIPE_V);
    vadd(b.u_p0, b.u_p0, b.u_p0 + 128, rN, 1, 1, 1, 32, 32, 32);
    vadd(b.u_p0 + 64, b.u_p0 + 64, b.u_p0 + 192, rN, 1, 1, 1, 32, 32, 32);
    vadd(b.u_p1, b.u_p1, b.u_p1 + 128, rN, 1, 1, 1, 32, 32, 32);
    vadd(b.u_p1 + 64, b.u_p1 + 64, b.u_p1 + 192, rN, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    vadd(b.u_p0, b.u_p0, b.u_p0 + 64, rN, 1, 1, 1, 32, 32, 32);
    vadd(b.u_p1, b.u_p1, b.u_p1 + 64, rN, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 32) - 1ULL);
    vadd(b.u_p0, b.u_p0, b.u_p0 + 32, rN, 1, 1, 1, 32, 32, 32);
    vadd(b.u_p1, b.u_p1, b.u_p1 + 32, rN, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 16) - 1ULL);
    vadd(b.u_Pdst, b.u_p0, b.u_p0 + 16, rN, 1, 1, 1, 2, 32, 32);
    vadd(b.u_no_base, b.u_p1, b.u_p1 + 16, rN, 1, 1, 1, 2, 32, 32);
    pipe_barrier(PIPE_V);
    vadd(b.u_Pdst, b.u_Pdst, b.u_be, rN, 1, 1, 1, 2, 2, 0);
    vadd(b.u_no_base, b.u_no_base, b.u_bn, rN, 1, 1, 1, 2, 2, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void d16_vcg_reduce256_to_16(
    __ubuf__ float* dst, __ubuf__ float* u_p, uint8_t rep)
{
    vadd(u_p, u_p, u_p + 128, rep, 1, 1, 1, 32, 32, 32);
    vadd(u_p + 64, u_p + 64, u_p + 192, rep, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    vadd(u_p, u_p, u_p + 64, rep, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 32) - 1ULL);
    vadd(u_p, u_p, u_p + 32, rep, 1, 1, 1, 32, 32, 32);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 16) - 1ULL);
    vadd(dst, u_p, u_p + 16, rep, 1, 1, 1, 2, 32, 32);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void d16_vcg_edge_forward(
    const D16VcgBufs& b, GM_ADDR gm_eout, int32_t n_lo, int32_t my_n, int32_t tot)
{
    vgather_rows_f32(b.u_ns, b.u_node, b.u_soff, tot, 16);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vgather_rows_f32(b.u_ea_p, b.u_ea_all, b.u_eoff, tot, 16);
    pipe_barrier(PIPE_V);
    uint8_t rT = (uint8_t)tot;
    uint8_t rT2 = (uint8_t)(tot * 2);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vbrcb((__ubuf__ uint32_t*)(b.u_p0 + 0), (__ubuf__ uint32_t*)b.u_ns, 2, 16, rT2);
    vbrcb((__ubuf__ uint32_t*)(b.u_p0 + 8), (__ubuf__ uint32_t*)b.u_ns, 2, 16, rT2);
    vbrcb((__ubuf__ uint32_t*)(b.u_p1 + 0), (__ubuf__ uint32_t*)b.u_ea_p, 2, 16, rT2);
    vbrcb((__ubuf__ uint32_t*)(b.u_p1 + 8), (__ubuf__ uint32_t*)b.u_ea_p, 2, 16, rT2);
    pipe_barrier(PIPE_V);
    for (int32_t c = 0; c < 256; c += 64) {
        vmul(b.u_p0 + c, b.u_p0 + c, b.u_Wes + c, rT, 1, 1, 1, 32, 32, 0);
    }
    pipe_barrier(PIPE_V);
    for (int32_t c = 0; c < 256; c += 64) {
        vmla(b.u_p0 + c, b.u_p1 + c, b.u_Wea + c, rT, 1, 1, 1, 32, 32, 0);
    }
    pipe_barrier(PIPE_V);
    d16_vcg_reduce256_to_16(b.u_eo, b.u_p0, rT);
    if (my_n == 1) {
        vadd(b.u_eo, b.u_eo, b.u_Pdst, rT, 1, 1, 1, 2, 2, 0);
    } else {
        for (int32_t i = 0; i < tot; ++i) {
            int32_t r = b.u_my_dst[i] - n_lo;
            vadd(b.u_eo + i * 16, b.u_eo + i * 16, b.u_Pdst + r * 16, 1, 1, 1, 1, 2, 2, 2);
        }
    }
    pipe_barrier(PIPE_V);
    vmaxs(b.u_eo, b.u_eo, 0.0f, rT, 1, 1, 2, 2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int32_t i = 0; i < tot; ++i) {
        copy_ubuf_to_gm((__gm__ float*)gm_eout + (int64_t)b.u_my_e[i] * 16, b.u_eo + i * 16, 0, 1, 2, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void d16_vcg_agg_and_node(
    const D16VcgBufs& b, int32_t n_lo, int32_t my_n, int32_t tot)
{
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << 16) - 1ULL);
    uint32_t seen = 0u;
    for (int32_t i = 0; i < tot; ++i) {
        int32_t r = b.u_my_dst[i] - n_lo;
        if (seen & (1u << r)) {
            pipe_barrier(PIPE_V);
            seen = 0u;
        }
        vadd(b.u_agg + r * 16, b.u_agg + r * 16, b.u_eo + i * 16, 1, 1, 1, 1, 2, 2, 2);
        seen |= (1u << r);
    }
    pipe_barrier(PIPE_V);
    uint8_t rN = (uint8_t)my_n;
    uint8_t rN2 = (uint8_t)(my_n * 2);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vbrcb((__ubuf__ uint32_t*)(b.u_p0 + 0), (__ubuf__ uint32_t*)b.u_agg, 2, 16, rN2);
    vbrcb((__ubuf__ uint32_t*)(b.u_p0 + 8), (__ubuf__ uint32_t*)b.u_agg, 2, 16, rN2);
    pipe_barrier(PIPE_V);
    for (int32_t c = 0; c < 256; c += 64) {
        vmul(b.u_p0 + c, b.u_p0 + c, b.u_Wng + c, rN, 1, 1, 1, 32, 32, 0);
    }
    pipe_barrier(PIPE_V);
    d16_vcg_reduce256_to_16(b.u_no, b.u_p0, rN);
    vadd(b.u_no, b.u_no, b.u_no_base, rN, 1, 1, 1, 2, 2, 2);
    pipe_barrier(PIPE_V);
}

#endif

MESH_ALIGN_4K
__aicore__ inline void k_mesh_d16_vcg_0bar(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn,
    GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t E, int32_t res)
{
    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    int32_t bid = (int32_t)get_block_idx() * 2 + (int32_t)get_subblockid();
    int32_t G = (int32_t)get_block_num() * 2;
    int32_t n_lo = safe_div_i32(N * bid, G);
    int32_t n_hi = safe_div_i32(N * (bid + 1), G);
    int32_t my_n = n_hi - n_lo;
    if (my_n <= 0) {
        return;
    }
    D16VcgBufs b = d16_vcg_init_bufs();
    d16_vcg_issue_loads(b, gm_node, gm_ei, gm_ea, gm_We, gm_be, gm_Wn, gm_bn, N, E);
    int32_t tot = d16_vcg_filter_edges(b, E, n_lo, n_hi, my_n);
    d16_vcg_node_base(b, n_lo, my_n);
    if (tot > 0) {
        d16_vcg_edge_forward(b, gm_eout, n_lo, my_n, tot);
        d16_vcg_agg_and_node(b, n_lo, my_n, tot);
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        set_vector_mask(0, (1ULL << 16) - 1ULL);
        vadds(b.u_no, b.u_no_base, 0.0f, (uint8_t)my_n, 1, 1, 2, 2);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0, (1ULL << 16) - 1ULL);
    vmaxs(b.u_no, b.u_no, 0.0f, (uint8_t)my_n, 1, 1, 2, 2);
    if (res) {
        pipe_barrier(PIPE_V);
        vadd(b.u_no, b.u_no, b.u_node + n_lo * 16, (uint8_t)my_n, 1, 1, 1, 2, 2, 2);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm((__gm__ float*)gm_nout + n_lo * 16, b.u_no, 0, 1, (uint16_t)(my_n * 2), 0, 0);
#endif
}

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_D16_VCG_H

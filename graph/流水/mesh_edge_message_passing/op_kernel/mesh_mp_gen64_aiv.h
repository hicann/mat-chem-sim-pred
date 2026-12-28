/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_GEN64_AIV_H
#define MESH_MP_GEN64_AIV_H

#include "mesh_mp_aiv_utils.h"

namespace mesh_mp_aiv {

#ifdef __DAV_C220_VEC__

struct Gen64Bufs {
    __ubuf__ float* u_Wn_fus;
    __ubuf__ float* u_We_fus;
    __ubuf__ float* u_Wed_tr;
    __ubuf__ float* u_hin64;
    __ubuf__ float* u_ein64;
    __ubuf__ float* u_pdst64;
    __ubuf__ float* u_eo_ring;
    __ubuf__ float* u_eo_pk;
    __ubuf__ float* u_no_pk;
    __ubuf__ float* u_t1;
    __ubuf__ float* u_t2;
    __ubuf__ float* u_be;
    __ubuf__ float* u_bn;
    __ubuf__ uint32_t* u_seq0;
    __ubuf__ uint32_t* u_seq4;
    __ubuf__ int32_t* u_esrc;
    __ubuf__ int32_t* u_edst;
    __ubuf__ float* u_df;
    __ubuf__ uint8_t* u_m0;
    __ubuf__ uint8_t* u_m1;
    __ubuf__ uint32_t* u_unpk_e;
    __ubuf__ uint32_t* u_unpk_n;
    __ubuf__ float* u_node_f;
    __ubuf__ float* u_ea_all;
    __ubuf__ float* u_Wn_raw;
    __ubuf__ float* u_We_raw;
    __ubuf__ uint32_t* u_tr_n;
    __ubuf__ uint32_t* u_tr_e;
    __ubuf__ float* u_vtmp;
    __ubuf__ float* u_prod;
    __ubuf__ float* u_red;
};

struct Gen64Dims {
    int32_t N;
    int32_t E;
    int32_t dn;
    int32_t de;
    int32_t n_lo;
    int32_t n_hi;
    int32_t my_n;
    int32_t ea_off;
    int32_t BS;
    int32_t res;
    uint64_t mask_dn;
    uint64_t mask_de;
    uint64_t mask_fus;
};

__aicore__ __attribute__((always_inline)) inline Gen64Bufs gen64_init_bufs()
{
    Gen64Bufs b = {
        (__ubuf__ float*)0, (__ubuf__ float*)10240, (__ubuf__ float*)16384,
        (__ubuf__ float*)22528, (__ubuf__ float*)23552, (__ubuf__ float*)26624,
        (__ubuf__ float*)27648, (__ubuf__ float*)33792, (__ubuf__ float*)35328,
        (__ubuf__ float*)36352, (__ubuf__ float*)39424, (__ubuf__ float*)42496,
        (__ubuf__ float*)42752, (__ubuf__ uint32_t*)43008, (__ubuf__ uint32_t*)43264,
        (__ubuf__ int32_t*)43520, (__ubuf__ int32_t*)44544, (__ubuf__ float*)45568,
        (__ubuf__ uint8_t*)46592, (__ubuf__ uint8_t*)46848, (__ubuf__ uint32_t*)47616,
        (__ubuf__ uint32_t*)50688, (__ubuf__ float*)51712, (__ubuf__ float*)61952,
        (__ubuf__ float*)84480, (__ubuf__ float*)94720, (__ubuf__ uint32_t*)104960,
        (__ubuf__ uint32_t*)115200, (__ubuf__ float*)121344,
        (__ubuf__ float*)84480, (__ubuf__ float*)152064
    };
    return b;
}

__aicore__ __attribute__((always_inline)) inline void gen64_issue_loads(
    const Gen64Bufs& b, const Gen64Dims& d,
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn)
{
    auto* gn = (__gm__ const float*)gm_node;
    auto* gei = (__gm__ const int32_t*)gm_ei;
    auto* gea = (__gm__ const float*)gm_ea;
    auto* gWe = (__gm__ const float*)gm_We;
    auto* gbe = (__gm__ const float*)gm_be;
    auto* gWn = (__gm__ const float*)gm_Wn;
    auto* gbn = (__gm__ const float*)gm_bn;
    copy_gm_to_ubuf(b.u_esrc, const_cast<__gm__ int32_t*>(gei), 0, 1, (uint16_t)(d.E >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_edst, const_cast<__gm__ int32_t*>(gei + d.E), 0, 1, (uint16_t)(d.E >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    copy_gm_to_ubuf_align_b32(b.u_be, const_cast<__gm__ float*>(gbe), 0, 1,
                              (uint32_t)(d.de * 4), 0, (uint8_t)(ALIGN8(d.de) - d.de), 0, 0);
    copy_gm_to_ubuf_align_b32(b.u_bn, const_cast<__gm__ float*>(gbn), 0, 1,
                              (uint32_t)(d.dn * 4), 0, (uint8_t)(ALIGN8(d.dn) - d.dn), 0, 0);
    copy_gm_to_ubuf(b.u_We_raw, const_cast<__gm__ float*>(gWe), 0, 1,
                    (uint16_t)(((2 * d.dn + d.de) * d.de) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_Wn_raw, const_cast<__gm__ float*>(gWn), 0, 1,
                    (uint16_t)(((d.dn + d.de) * d.dn) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_node_f, const_cast<__gm__ float*>(gn), 0, 1, (uint16_t)((d.N * d.dn) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_ea_all, const_cast<__gm__ float*>(gea), 0, 1, (uint16_t)((d.E * d.de) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void gen64_build_seq_tables(const Gen64Bufs& b)
{
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(b.u_Wn_fus, 0.0f, 108, 1, 1, 8, 8);
    __ubuf__ float* u_ramp = b.u_vtmp + 3072;
    #pragma clang loop unroll(disable)
    for (int32_t j = 0; j < 64; ++j) {
        u_ramp[j] = (float)j;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vmuls(b.u_t1, u_ramp, 4.0f, 1, 1, 1, 8, 8);
    vadds(b.u_t1 + 64, u_ramp, 4.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(b.u_t1 + 64, b.u_t1 + 64, 4.0f, 1, 1, 1, 8, 8);
    vconv_f322s32r((__ubuf__ int32_t*)b.u_seq0, b.u_t1, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r((__ubuf__ int32_t*)b.u_seq4, b.u_t1 + 64, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void gen64_build_pack_tables(
    const Gen64Bufs& b, const Gen64Dims& d)
{
    __ubuf__ float* u_ramp = b.u_vtmp + 3072;
    #pragma clang loop unroll(disable)
    for (int32_t ps = 0; ps < 2; ++ps) {
        int32_t dm = (ps == 0) ? d.de : d.dn;
        int32_t sh = (ps == 0) ? (2 * d.dn - d.ea_off) : (d.dn - d.ea_off);
        float sd = (float)(dm * 4);
        __ubuf__ uint32_t* u_tr = (ps == 0) ? b.u_tr_e : b.u_tr_n;
        __ubuf__ uint32_t* u_up = (ps == 0) ? b.u_unpk_e : b.u_unpk_n;
        int32_t nup = (ps == 0) ? d.BS : 4;
        set_vector_mask(0, ~0ULL);
        vmuls(b.u_vtmp, u_ramp, sd, 1, 1, 1, 8, 8);
        vadds(b.u_t2, u_ramp, (float)sh, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, d.mask_de << d.ea_off);
        vmuls(b.u_vtmp, b.u_t2, sd, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, ~0ULL);
        vadds(b.u_t2, b.u_t1, 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        #pragma clang loop unroll(disable)
        for (int32_t k = 1; k < nup; k <<= 1) {
            int32_t cnt = (k + k <= nup) ? k : (nup - k);
            vadds(b.u_t2 + k * 64, b.u_t2, sd * (float)k, (uint8_t)cnt, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vconv_f322s32r((__ubuf__ int32_t*)u_up, b.u_t2, (uint8_t)nup, 1, 1, 8, 8);
        #pragma clang loop unroll(disable)
        for (int32_t k = 1; k < dm; k <<= 1) {
            int32_t cnt = (k + k <= dm) ? k : (dm - k);
            vadds(b.u_vtmp + k * 64, b.u_vtmp, 4.0f * (float)k, (uint8_t)cnt, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vconv_f322s32r((__ubuf__ int32_t*)u_tr, b.u_vtmp, (uint8_t)dm, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline int32_t gen64_filter_edges(
    const Gen64Bufs& b, const Gen64Dims& d, int16_t* my_e, uint8_t* my_r)
{
    __ubuf__ uint32_t* u_iota = (__ubuf__ uint32_t*)b.u_t1;
    __ubuf__ int32_t* u_my_e = (__ubuf__ int32_t*)(b.u_t1 + 256);
    __ubuf__ int32_t* u_my_dst = (__ubuf__ int32_t*)(b.u_t1 + 512);
    vec_build_iota_u32(u_iota, b.u_df, d.E);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    vec_range_mask_u16(b.u_m0, b.u_m1, b.u_df, b.u_edst, d.E, d.n_lo, d.n_hi);
    set_mask_count();
    set_vector_mask(0, (uint64_t)d.E);
    vreducev2((__ubuf__ uint32_t*)u_my_e, u_iota, (__ubuf__ uint32_t*)b.u_m1, 1, 1, 0, 8, 8);
    vreducev2((__ubuf__ uint32_t*)u_my_dst, (__ubuf__ uint32_t*)b.u_edst,
              (__ubuf__ uint32_t*)b.u_m1, 1, 1, 0, 8, 8);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t me = (int32_t)get_rsvd_cnt();
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < me; ++i) {
        my_e[i] = (int16_t)u_my_e[i];
        my_r[i] = (uint8_t)(u_my_dst[i] - d.n_lo);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    return me;
}

__aicore__ __attribute__((always_inline)) inline void gen64_prepare_weights_nodes(
    const Gen64Bufs& b, const Gen64Dims& d)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0, d.mask_fus);
    vgather((__ubuf__ uint32_t*)b.u_We_fus, b.u_tr_e, (uint32_t)(uintptr_t)b.u_We_raw, 8, (uint8_t)d.de);
    vgather((__ubuf__ uint32_t*)b.u_Wn_fus, b.u_tr_n, (uint32_t)(uintptr_t)b.u_Wn_raw, 8, (uint8_t)d.dn);
    set_vector_mask(0, d.mask_dn);
    vgather((__ubuf__ uint32_t*)b.u_Wed_tr, b.u_tr_e,
            (uint32_t)(uintptr_t)(b.u_We_raw + d.dn * d.de), 8, (uint8_t)d.de);
    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < d.my_n; ++r) {
        int32_t nf = (d.n_lo + r) * d.dn;
        vgather((__ubuf__ uint32_t*)(b.u_hin64 + r * 64), (nf & 4) ? b.u_seq4 : b.u_seq0,
                (uint32_t)(uintptr_t)(b.u_node_f + (nf & ~7)), 8, 1);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void gen64_precompute_pdst(
    const Gen64Bufs& b, const Gen64Dims& d)
{
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < d.my_n; ++r) {
        vmul(b.u_prod + r * d.de * 64, b.u_hin64 + r * 64, b.u_Wed_tr, (uint8_t)d.de, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
    const int32_t c_pd = d.my_n * d.de;
    vcgadd(b.u_red, b.u_prod, (uint8_t)c_pd, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(b.u_eo_pk, b.u_red, (uint8_t)((c_pd + 7) >> 3), 1, 1, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, d.mask_de);
    vgather((__ubuf__ uint32_t*)b.u_pdst64, b.u_unpk_e, (uint32_t)(uintptr_t)b.u_eo_pk, 8, (uint8_t)d.my_n);
    pipe_barrier(PIPE_V);
    vadd(b.u_pdst64, b.u_pdst64, b.u_be, (uint8_t)d.my_n, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void gen64_edge_batch_compute(
    const Gen64Bufs& b, const Gen64Dims& d, __ubuf__ float* cur_eo,
    const int16_t* my_e, const uint8_t* my_r, int32_t off, int32_t cur)
{
    set_mask_norm();
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < cur; ++i) {
        int32_t ei = my_e[off + i];
        int32_t sf = b.u_esrc[ei] * d.dn;
        int32_t ef = ei * d.de;
        set_vector_mask(0, d.mask_dn);
        vgather((__ubuf__ uint32_t*)(b.u_ein64 + i * 64), (sf & 4) ? b.u_seq4 : b.u_seq0,
                (uint32_t)(uintptr_t)(b.u_node_f + (sf & ~7)), 8, 1);
        set_vector_mask(0, d.mask_de);
        vgather((__ubuf__ uint32_t*)(b.u_ein64 + i * 64 + d.ea_off), (ef & 4) ? b.u_seq4 : b.u_seq0,
                (uint32_t)(uintptr_t)(b.u_ea_all + (ef & ~7)), 8, 1);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < cur; ++i) {
        vmul(b.u_prod + i * d.de * 64, b.u_ein64 + i * 64, b.u_We_fus, (uint8_t)d.de, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
    const int32_t c_eo = cur * d.de;
    vcgadd(b.u_red, b.u_prod, (uint8_t)c_eo, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(b.u_eo_pk, b.u_red, (uint8_t)((c_eo + 7) >> 3), 1, 1, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, d.mask_de);
    vgather((__ubuf__ uint32_t*)cur_eo, b.u_unpk_e, (uint32_t)(uintptr_t)b.u_eo_pk, 8, (uint8_t)cur);
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < cur; ++i) {
        vadd(cur_eo + i * 64, cur_eo + i * 64, b.u_pdst64 + my_r[off + i] * 64, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    ls_vact32_t<ACT>(cur_eo, b.u_t1, b.u_t2, cur * 2);
}

__aicore__ __attribute__((always_inline)) inline void gen64_edge_batch_store_agg(
    const Gen64Bufs& b, const Gen64Dims& d, __gm__ float* geo, __ubuf__ float* cur_eo,
    const int16_t* my_e, const uint8_t* my_r, int32_t off, int32_t cur)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < cur; ++i) {
        copy_ubuf_to_gm_align_b32(geo + (int64_t)my_e[off + i] * d.de, cur_eo + i * 64,
                                  0, 1, (uint32_t)(d.de * 4), 0, 0, 0, 0);
    }
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, d.mask_de);
    uint32_t seen = 0u;
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < cur; ++i) {
        int32_t r = (int32_t)my_r[off + i];
        if (seen & (1u << r)) {
            pipe_barrier(PIPE_V);
            seen = 0u;
        }
        vadd(b.u_hin64 + r * 64 + d.ea_off, b.u_hin64 + r * 64 + d.ea_off,
             cur_eo + i * 64, 1, 1, 1, 1, 8, 8, 8);
        seen |= (1u << r);
    }
    pipe_barrier(PIPE_V);
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void gen64_node_finish(
    const Gen64Bufs& b, const Gen64Dims& d, __gm__ float* gno)
{
    const int32_t tot_no = d.my_n * d.dn;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < d.my_n; ++r) {
        vmul(b.u_prod + r * d.dn * 64, b.u_hin64 + r * 64, b.u_Wn_fus, (uint8_t)d.dn, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
    vcgadd(b.u_red, b.u_prod, (uint8_t)tot_no, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(b.u_no_pk, b.u_red, (uint8_t)((tot_no + 7) >> 3), 1, 1, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, d.mask_dn);
    vgather((__ubuf__ uint32_t*)b.u_pdst64, b.u_unpk_n, (uint32_t)(uintptr_t)b.u_no_pk, 8, (uint8_t)d.my_n);
    pipe_barrier(PIPE_V);
    vadd(b.u_pdst64, b.u_pdst64, b.u_bn, (uint8_t)d.my_n, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    ls_vact32_t<ACT>(b.u_pdst64, b.u_t1, b.u_t2, d.my_n * 2);
    if (d.res) {
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0, d.mask_dn);
        vadd(b.u_pdst64, b.u_pdst64, b.u_hin64, (uint8_t)d.my_n, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < d.my_n; ++r) {
        copy_ubuf_to_gm_align_b32(gno + (int64_t)(d.n_lo + r) * d.dn, b.u_pdst64 + r * 64,
                                  0, 1, (uint32_t)(d.dn * 4), 0, 0, 0, 0);
    }
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void gen64_edge_loop(
    const Gen64Bufs& b, const Gen64Dims& d, __gm__ float* geo,
    const int16_t* my_e, const uint8_t* my_r, int32_t me)
{
    gen64_precompute_pdst(b, d);
    int32_t slot = 0;
    #pragma clang loop unroll(disable)
    for (int32_t off = 0; off < me; off += d.BS) {
        const int32_t cur = (off + d.BS <= me) ? d.BS : (me - off);
        if (off >= 2 * d.BS) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        __ubuf__ float* cur_eo = b.u_eo_ring + slot * 768;
        slot ^= 1;
        gen64_edge_batch_compute<ACT>(b, d, cur_eo, my_e, my_r, off, cur);
        gen64_edge_batch_store_agg(b, d, geo, cur_eo, my_e, my_r, off, cur);
    }
}

#endif

template <int32_t ACT>
MESH_ALIGN_4K
__aicore__ inline void k_mesh_mix_aiv1bar_gen64(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn,
    GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t E, int32_t dn, int32_t de, int32_t res)
{
    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    const int32_t vid = (int32_t)get_block_idx() * 2 + (int32_t)get_subblockid();
    const int32_t nV = (int32_t)get_block_num() * 2;
    const int32_t n_lo = safe_div_i32(N * vid, nV);
    const int32_t n_hi = safe_div_i32(N * (vid + 1), nV);
    const int32_t my_n = n_hi - n_lo;
    if (my_n <= 0) {
        return;
    }
    const int32_t ea_off = ALIGN8(dn);
    const uint64_t mask_dn = (dn >= 64) ? ~0ULL : ((1ULL << dn) - 1ULL);
    const uint64_t mask_de = (de >= 64) ? ~0ULL : ((1ULL << de) - 1ULL);
    Gen64Dims d = {N, E, dn, de, n_lo, n_hi, my_n, ea_off, (de <= 20) ? 12 : 8, res,
                   mask_dn, mask_de, mask_dn | (mask_de << ea_off)};
    Gen64Bufs b = gen64_init_bufs();
    gen64_issue_loads(b, d, gm_node, gm_ei, gm_ea, gm_We, gm_be, gm_Wn, gm_bn);
    gen64_build_seq_tables(b);
    gen64_build_pack_tables(b, d);
    int16_t my_e[256];
    uint8_t my_r[256];
    int32_t me = gen64_filter_edges(b, d, my_e, my_r);
    gen64_prepare_weights_nodes(b, d);
    if (me > 0) {
        gen64_edge_loop<ACT>(b, d, (__gm__ float*)gm_eout, my_e, my_r, me);
    }
    gen64_node_finish<ACT>(b, d, (__gm__ float*)gm_nout);
#endif
}

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_GEN64_AIV_H

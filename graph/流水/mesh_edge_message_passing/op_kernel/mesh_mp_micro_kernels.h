/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_MICRO_KERNELS_H
#define MESH_MP_MICRO_KERNELS_H

#include "mesh_mp_aiv_utils.h"

namespace mesh_mp_aiv {

#ifdef __DAV_C220_VEC__

struct MicroE1Bufs {
    __ubuf__ float* u_node;
    __ubuf__ int32_t* u_ei;
    __ubuf__ float* u_ea;
    __ubuf__ float* u_We;
    __ubuf__ float* u_be;
    __ubuf__ float* u_Wn;
    __ubuf__ float* u_bn;
    __ubuf__ float* u_eo;
    __ubuf__ float* u_no;
};

__aicore__ __attribute__((always_inline)) inline void micro_e1_leaf_n2d2(
    const MicroE1Bufs& b, GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t s, int32_t d, float acc, int32_t res)
{
    float x00 = b.u_node[0];
    float x01 = b.u_node[1];
    float x10 = b.u_node[2];
    float x11 = b.u_node[3];
    float xs0 = (s == 0) ? x00 : x10;
    float xs1 = (s == 0) ? x01 : x11;
    float xd0 = (d == 0) ? x00 : x10;
    float xd1 = (d == 0) ? x01 : x11;
    acc += xs0 * b.u_We[0] + xs1 * b.u_We[1] + xd0 * b.u_We[2] + xd1 * b.u_We[3];
    acc = (acc > 0.0f) ? acc : 0.0f;
    b.u_eo[0] = acc;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_eout, b.u_eo, 0, 1, 4, 0, 0, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    float ag0 = (d == 0) ? acc : 0.0f;
    float ag1 = (d == 1) ? acc : 0.0f;
    float o00 = b.u_bn[0] + x00 * b.u_Wn[0] + x01 * b.u_Wn[2] + ag0 * b.u_Wn[4];
    float o01 = b.u_bn[1] + x00 * b.u_Wn[1] + x01 * b.u_Wn[3] + ag0 * b.u_Wn[5];
    float o10 = b.u_bn[0] + x10 * b.u_Wn[0] + x11 * b.u_Wn[2] + ag1 * b.u_Wn[4];
    float o11 = b.u_bn[1] + x10 * b.u_Wn[1] + x11 * b.u_Wn[3] + ag1 * b.u_Wn[5];
    o00 = (o00 > 0.0f) ? o00 : 0.0f;
    o01 = (o01 > 0.0f) ? o01 : 0.0f;
    o10 = (o10 > 0.0f) ? o10 : 0.0f;
    o11 = (o11 > 0.0f) ? o11 : 0.0f;
    if (res) {
        o00 += x00;
        o01 += x01;
        o10 += x10;
        o11 += x11;
    }
    b.u_no[0] = o00;
    b.u_no[1] = o01;
    b.u_no[2] = o10;
    b.u_no[3] = o11;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_nout, b.u_no, 0, 1, 16, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void micro_e1_leaf_generic(
    const MicroE1Bufs& b, GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t dn, int32_t s, int32_t d, float acc, int32_t res)
{
    for (int32_t k = 0; k < dn; ++k) {
        acc += b.u_node[s * dn + k] * b.u_We[k] + b.u_node[d * dn + k] * b.u_We[dn + k];
    }
    acc = (acc > 0.0f) ? acc : 0.0f;
    b.u_eo[0] = acc;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_eout, b.u_eo, 0, 1, 4, 0, 0, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    int32_t kn_g = dn * dn;
    for (int32_t n = 0; n < N; ++n) {
        float ag = (n == d) ? acc : 0.0f;
        for (int32_t c = 0; c < dn; ++c) {
            float o = b.u_bn[c] + ag * b.u_Wn[kn_g + c];
            for (int32_t k = 0; k < dn; ++k) {
                o += b.u_node[n * dn + k] * b.u_Wn[k * dn + c];
            }
            o = (o > 0.0f) ? o : 0.0f;
            if (res) {
                o += b.u_node[n * dn + c];
            }
            b.u_no[n * dn + c] = o;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_nout, b.u_no, 0, 1, (uint32_t)(N * dn * 4), 0, 0, 0, 0);
}

#endif

MESH_ALIGN_4K
__aicore__ inline void k_mesh_micro_e1_leaf(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn,
    GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t dn, int32_t res)
{
    if ASCEND_IS_AIC { return; }
    if (get_subblockid() != 0) { return; }
#ifdef __DAV_C220_VEC__
    MicroE1Bufs b = {
        (__ubuf__ float*)0, (__ubuf__ int32_t*)64, (__ubuf__ float*)128,
        (__ubuf__ float*)192, (__ubuf__ float*)256, (__ubuf__ float*)320,
        (__ubuf__ float*)448, (__ubuf__ float*)512, (__ubuf__ float*)576
    };
    copy_gm_to_ubuf(b.u_node, (__gm__ float*)gm_node, 0, 1, (uint16_t)((N * dn + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_ei, (__gm__ int32_t*)gm_ei, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(b.u_ea, (__gm__ float*)gm_ea, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(b.u_We, (__gm__ float*)gm_We, 0, 1, (uint16_t)((2 * dn + 8) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_be, (__gm__ float*)gm_be, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(b.u_Wn, (__gm__ float*)gm_Wn, 0, 1, (uint16_t)(((dn + 1) * dn + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_bn, (__gm__ float*)gm_bn, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int32_t s = b.u_ei[0];
    int32_t d = b.u_ei[1];
    float acc = b.u_be[0] + b.u_ea[0] * b.u_We[2 * dn];
    if (N == 2 && dn == 2) {
        micro_e1_leaf_n2d2(b, gm_nout, gm_eout, s, d, acc, res);
        return;
    }
    micro_e1_leaf_generic(b, gm_nout, gm_eout, N, dn, s, d, acc, res);
#endif
}

#ifdef __DAV_C220_VEC__

struct MicroAivBufs {
    __ubuf__ float* u_node;
    __ubuf__ int32_t* u_ei;
    __ubuf__ float* u_ea;
    __ubuf__ float* u_We;
    __ubuf__ float* u_be;
    __ubuf__ float* u_Wn;
    __ubuf__ float* u_bn;
    __ubuf__ float* u_agg;
    __ubuf__ float* u_eo;
    __ubuf__ float* u_no;
};

__aicore__ __attribute__((always_inline)) inline void micro_aiv_e1_fast(
    const MicroAivBufs& b, GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t dn, int32_t res)
{
    int32_t s = b.u_ei[0];
    int32_t d = b.u_ei[1];
    float acc = b.u_be[0] + b.u_ea[0] * b.u_We[2 * dn];
    for (int32_t k = 0; k < dn; ++k) {
        acc += b.u_node[s * dn + k] * b.u_We[k] + b.u_node[d * dn + k] * b.u_We[dn + k];
    }
    acc = (acc > 0.0f) ? acc : 0.0f;
    b.u_eo[0] = acc;

    int32_t kn_g = dn * dn;
    for (int32_t n = 0; n < N; ++n) {
        float ag = (n == d) ? acc : 0.0f;
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t k = 0; k < dn; ++k) {
            x[k] = b.u_node[n * dn + k];
        }
        for (int32_t c = 0; c < dn; ++c) {
            float o = b.u_bn[c] + ag * b.u_Wn[kn_g + c];
            for (int32_t k = 0; k < dn; ++k) {
                o += x[k] * b.u_Wn[k * dn + c];
            }
            o = (o > 0.0f) ? o : 0.0f;
            if (res) {
                o += x[c];
            }
            b.u_no[n * dn + c] = o;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_eout, b.u_eo, 0, 1, 4, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_nout, b.u_no, 0, 1, (uint32_t)(N * dn * 4), 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void micro_aiv_edge_loop(
    const MicroAivBufs& b, int32_t N, int32_t E, int32_t dn, int32_t de)
{
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < N * de; ++i) {
        b.u_agg[i] = 0.0f;
    }
    int32_t kw_d = dn * de;
    int32_t kw_a = 2 * dn * de;
    #pragma clang loop unroll(disable)
    for (int32_t e = 0; e < E; ++e) {
        int32_t s = b.u_ei[e];
        int32_t d = b.u_ei[E + e];
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < de; ++c) {
            float acc = b.u_be[c];
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < dn; ++k) {
                acc += b.u_node[s * dn + k] * b.u_We[k * de + c] +
                       b.u_node[d * dn + k] * b.u_We[kw_d + k * de + c];
            }
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < de; ++k) {
                acc += b.u_ea[e * de + k] * b.u_We[kw_a + k * de + c];
            }
            acc = (acc > 0.0f) ? acc : 0.0f;
            b.u_eo[e * de + c] = acc;
            b.u_agg[d * de + c] += acc;
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void micro_aiv_node_loop(
    const MicroAivBufs& b, int32_t N, int32_t dn, int32_t de, int32_t res)
{
    int32_t kn_g = dn * dn;
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < N; ++n) {
        #pragma clang loop unroll(disable)
        for (int32_t c = 0; c < dn; ++c) {
            float acc = b.u_bn[c];
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < dn; ++k) {
                acc += b.u_node[n * dn + k] * b.u_Wn[k * dn + c];
            }
            #pragma clang loop unroll(disable)
            for (int32_t k = 0; k < de; ++k) {
                acc += b.u_agg[n * de + k] * b.u_Wn[kn_g + k * dn + c];
            }
            acc = (acc > 0.0f) ? acc : 0.0f;
            if (res) {
                acc += b.u_node[n * dn + c];
            }
            b.u_no[n * dn + c] = acc;
        }
    }
}

#endif

MESH_ALIGN_4K
__aicore__ inline void k_mesh_micro_aiv(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn,
    GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t E, int32_t dn, int32_t de, int32_t res)
{
    if ASCEND_IS_AIC { return; }
    if (get_subblockid() != 0) { return; }
#ifdef __DAV_C220_VEC__
    MicroAivBufs b = {
        (__ubuf__ float*)0, (__ubuf__ int32_t*)512, (__ubuf__ float*)768,
        (__ubuf__ float*)1280, (__ubuf__ float*)2304, (__ubuf__ float*)2432,
        (__ubuf__ float*)3456, (__ubuf__ float*)3584, (__ubuf__ float*)4096,
        (__ubuf__ float*)4608
    };
    copy_gm_to_ubuf(b.u_node, (__gm__ float*)gm_node, 0, 1, (uint16_t)((N * dn + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_ei, (__gm__ int32_t*)gm_ei, 0, 1, (uint16_t)((2 * E + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_ea, (__gm__ float*)gm_ea, 0, 1, (uint16_t)((E * de + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_We, (__gm__ float*)gm_We, 0, 1, (uint16_t)(((2 * dn + de) * de + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_be, (__gm__ float*)gm_be, 0, 1, (uint16_t)((de + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_Wn, (__gm__ float*)gm_Wn, 0, 1, (uint16_t)(((dn + de) * dn + 7) >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_bn, (__gm__ float*)gm_bn, 0, 1, (uint16_t)((dn + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    if (E == 1 && de == 1 && N <= 4 && dn <= 4) {
        micro_aiv_e1_fast(b, gm_nout, gm_eout, N, dn, res);
        return;
    }
    micro_aiv_edge_loop(b, N, E, dn, de);
    micro_aiv_node_loop(b, N, dn, de, res);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_eout, b.u_eo, 0, 1, (uint32_t)(E * de * 4), 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32((__gm__ float*)gm_nout, b.u_no, 0, 1, (uint32_t)(N * dn * 4), 0, 0, 0, 0);
#endif
}

#ifdef __DAV_C220_VEC__

struct GenAivCtx {
    __gm__ const float* gn;
    __gm__ const int32_t* gei;
    __gm__ const float* gea;
    __gm__ const float* gWe;
    __gm__ const float* gWn;
    __gm__ float* gno;
    __gm__ float* geo;
    __ubuf__ int32_t* uSrc;
    __ubuf__ int32_t* uDst;
    __ubuf__ float* uNs;
    __ubuf__ float* uNd;
    __ubuf__ float* uEa;
    __ubuf__ float* uAgg;
    __ubuf__ float* uOut;
    __ubuf__ float* uWrow;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* uTmp0;
    __ubuf__ float* uTmp1;
    int32_t E;
    int32_t dn;
    int32_t de;
    int32_t dn_p;
    int32_t de_p;
    int32_t act;
    int32_t res;
};

__aicore__ __attribute__((always_inline)) inline void gen_aiv_gemv_accum(
    __ubuf__ float* uOut, const __ubuf__ float* uIn, __ubuf__ float* uWrow,
    __gm__ const float* gW, int32_t k_len, int32_t cols, int32_t cols_p)
{
    for (int32_t k = 0; k < k_len; ++k) {
        float x = uIn[k];
        ld_mat(uWrow, gW + (int64_t)k * cols, 1, cols, cols_p);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        for (int32_t c = 0; c < cols; ++c) {
            uOut[c] += x * uWrow[c];
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
    }
}

__aicore__ __attribute__((always_inline)) inline void gen_aiv_proc_edge(
    const GenAivCtx& ctx, int32_t eid, int32_t sc)
{
    ld_mat(ctx.uNs, ctx.gn + (int64_t)sc * ctx.dn, 1, ctx.dn, ctx.dn_p);
    ld_mat(ctx.uEa, ctx.gea + (int64_t)eid * ctx.de, 1, ctx.de, ctx.de_p);
    for (int32_t c = 0; c < ctx.de; ++c) {
        ctx.uOut[c] = ctx.uBe[c];
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    gen_aiv_gemv_accum(ctx.uOut, ctx.uNs, ctx.uWrow, ctx.gWe, ctx.dn, ctx.de, ctx.de_p);
    gen_aiv_gemv_accum(ctx.uOut, ctx.uNd, ctx.uWrow,
                       ctx.gWe + (int64_t)ctx.dn * ctx.de, ctx.dn, ctx.de, ctx.de_p);
    gen_aiv_gemv_accum(ctx.uOut, ctx.uEa, ctx.uWrow,
                       ctx.gWe + (int64_t)(2 * ctx.dn) * ctx.de, ctx.de, ctx.de, ctx.de_p);
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    vact_f32(ctx.uOut, ctx.uTmp0, ctx.uTmp1, ctx.de, ctx.act);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    st_mat(ctx.geo + (int64_t)eid * ctx.de, ctx.uOut, 1, ctx.de, ctx.de_p);
    for (int32_t c = 0; c < ctx.de; ++c) {
        ctx.uAgg[c] += ctx.uOut[c];
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
}

__aicore__ __attribute__((always_inline)) inline void gen_aiv_scan_edges(const GenAivCtx& ctx, int32_t n)
{
    for (int32_t e0 = 0; e0 < ctx.E; e0 += 256) {
        int32_t ec = (e0 + 256 <= ctx.E) ? 256 : (ctx.E - e0);
        int32_t ep = ALIGN8(ec);
        copy_gm_to_ubuf_align_b32(ctx.uSrc, const_cast<__gm__ int32_t*>(ctx.gei + e0),
                                  0, 1, (uint32_t)(ec * 4), 0, (uint8_t)(ep - ec), 0, 0);
        copy_gm_to_ubuf_align_b32(ctx.uDst, const_cast<__gm__ int32_t*>(ctx.gei + (int64_t)ctx.E + e0),
                                  0, 1, (uint32_t)(ec * 4), 0, (uint8_t)(ep - ec), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        for (int32_t i = 0; i < ec; ++i) {
            if (ctx.uDst[i] == n) {
                gen_aiv_proc_edge(ctx, e0 + i, ctx.uSrc[i]);
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
    }
}

__aicore__ __attribute__((always_inline)) inline void gen_aiv_proc_node(const GenAivCtx& ctx, int32_t n)
{
    ld_mat(ctx.uNd, ctx.gn + (int64_t)n * ctx.dn, 1, ctx.dn, ctx.dn_p);
    for (int32_t c = 0; c < ctx.de; ++c) {
        ctx.uAgg[c] = 0.0f;
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    gen_aiv_scan_edges(ctx, n);
    for (int32_t c = 0; c < ctx.dn; ++c) {
        ctx.uOut[c] = ctx.uBn[c];
    }
    gen_aiv_gemv_accum(ctx.uOut, ctx.uNd, ctx.uWrow, ctx.gWn, ctx.dn, ctx.dn, ctx.dn_p);
    gen_aiv_gemv_accum(ctx.uOut, ctx.uAgg, ctx.uWrow,
                       ctx.gWn + (int64_t)ctx.dn * ctx.dn, ctx.de, ctx.dn, ctx.dn_p);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    vact_f32(ctx.uOut, ctx.uTmp0, ctx.uTmp1, ctx.dn, ctx.act);
    pipe_barrier(PIPE_V);
    if (ctx.res) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        for (int32_t c = 0; c < ctx.dn; ++c) {
            ctx.uOut[c] += ctx.uNd[c];
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    }
    st_mat(ctx.gno + (int64_t)n * ctx.dn, ctx.uOut, 1, ctx.dn, ctx.dn_p);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
}

#endif

MESH_ALIGN_4K
__aicore__ inline void k_mesh_general_aiv(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn,
    GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t E, int32_t dn, int32_t de, int32_t act, int32_t res)
{
    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    set_atomic_none();
    const int32_t G_aiv = (int32_t)get_block_num() * 2;
    const int32_t vid = (int32_t)get_block_idx() * 2 + (int32_t)get_subblockid();
    const int32_t n_lo = safe_div_i32(N * vid, G_aiv);
    const int32_t n_hi = safe_div_i32(N * (vid + 1), G_aiv);
    if (n_lo >= n_hi) {
        return;
    }
    GenAivCtx ctx = {
        (__gm__ const float*)gm_node, (__gm__ const int32_t*)gm_ei, (__gm__ const float*)gm_ea,
        (__gm__ const float*)gm_We, (__gm__ const float*)gm_Wn,
        (__gm__ float*)gm_nout, (__gm__ float*)gm_eout,
        (__ubuf__ int32_t*)0u, (__ubuf__ int32_t*)1024u, (__ubuf__ float*)2048u,
        (__ubuf__ float*)10240u, (__ubuf__ float*)18432u, (__ubuf__ float*)26624u,
        (__ubuf__ float*)34816u, (__ubuf__ float*)43008u, (__ubuf__ float*)51200u,
        (__ubuf__ float*)59392u, (__ubuf__ float*)67584u, (__ubuf__ float*)75776u,
        E, dn, de, ALIGN8(dn), ALIGN8(de), act, res
    };
    ld_mat(ctx.uBe, (__gm__ const float*)gm_be, 1, de, ctx.de_p);
    ld_mat(ctx.uBn, (__gm__ const float*)gm_bn, 1, dn, ctx.dn_p);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    for (int32_t n = n_lo; n < n_hi; ++n) {
        gen_aiv_proc_node(ctx, n);
    }
    pipe_barrier(PIPE_ALL);
#endif
}

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_MICRO_KERNELS_H

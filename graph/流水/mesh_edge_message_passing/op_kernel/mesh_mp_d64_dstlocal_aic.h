/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MESH_MP_D64_DSTLOCAL_AIC_H
#define MESH_MP_D64_DSTLOCAL_AIC_H

#include "mesh_mp_d64_fused.h"

namespace mesh_mp_d64_dstlocal_detail {

#ifdef __DAV_C220_CUBE__

static __aicore__ inline int64_t dstlocal_aic_div64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

struct DstLocalAicCtx {
    __gm__ const float* node;
    __gm__ const float* ea;
    __gm__ const float* we;
    __gm__ const float* wn;
    __gm__ int32_t* gLoc;
    __gm__ float* gEoEx;
    __gm__ float* gAnz;
    __gm__ float* gmAg;
    __gm__ float* gmPag;
    __gm__ float* gmPs;
    __gm__ float* gmPd;
    __gm__ float* gPself;
    __gm__ float* gPea;
    __cbuf__ float* sWe0;
    __cbuf__ float* sWe1;
    __cbuf__ float* sWe2;
    __cbuf__ float* sWn0;
    __cbuf__ float* sWn1;
    __cbuf__ float* l1Ea;
    __cbuf__ float* l1Nd;
    __ca__ float* l0AEa;
    __ca__ float* l0ANd;
    __cb__ float* l0B0;
    __cb__ float* l0B1;
    __cb__ float* l0B2;
    __cb__ float* l0B3;
    __cc__ float* l0C0;
    __cc__ float* l0C1;
    __cc__ float* l0C2;
    __cc__ float* l0C3;
    int32_t aicId;
    int64_t nBegAic;
    int64_t myNAic;
    int64_t eBegAic;
    int64_t ecAic;
    int32_t cm;
    int32_t cm16;
    uint16_t cmad;
};

static __aicore__ inline void dstlocal_aic_init_bufs(DstLocalAicCtx& ctx)
{
    ls82_mm::ls82_c_init();
    ctx.sWe0 = reinterpret_cast<__cbuf__ float*>(0);
    ctx.sWe1 = reinterpret_cast<__cbuf__ float*>(16384);
    ctx.sWe2 = reinterpret_cast<__cbuf__ float*>(32768);
    ctx.sWn0 = reinterpret_cast<__cbuf__ float*>(49152);
    ctx.sWn1 = reinterpret_cast<__cbuf__ float*>(65536);
    ctx.l1Ea = reinterpret_cast<__cbuf__ float*>(81920);
    ctx.l1Nd = reinterpret_cast<__cbuf__ float*>(114688);
    ctx.l0AEa = reinterpret_cast<__ca__ float*>(0);
    ctx.l0ANd = reinterpret_cast<__ca__ float*>(32768);
    ctx.l0B0 = reinterpret_cast<__cb__ float*>(0);
    ctx.l0B1 = reinterpret_cast<__cb__ float*>(16384);
    ctx.l0B2 = reinterpret_cast<__cb__ float*>(32768);
    ctx.l0B3 = reinterpret_cast<__cb__ float*>(49152);
    ctx.l0C0 = reinterpret_cast<__cc__ float*>(0);
    ctx.l0C1 = reinterpret_cast<__cc__ float*>(32768);
    ctx.l0C2 = reinterpret_cast<__cc__ float*>(49152);
    ctx.l0C3 = reinterpret_cast<__cc__ float*>(65536);
}

static __aicore__ inline void dstlocal_aic_init_ranges(
    DstLocalAicCtx& ctx, int32_t aicNum, int64_t vNodes, int64_t vEdges)
{
    ctx.aicId = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int64_t den = static_cast<int64_t>(aicNum);
    ctx.nBegAic = dstlocal_aic_div64(vNodes * ctx.aicId, den);
    const int64_t nEndAic = dstlocal_aic_div64(vNodes * (ctx.aicId + 1), den);
    ctx.myNAic = nEndAic - ctx.nBegAic;
    ctx.eBegAic = dstlocal_aic_div64(vEdges * ctx.aicId, den);
    const int64_t eEndAic = dstlocal_aic_div64(vEdges * (ctx.aicId + 1), den);
    ctx.ecAic = eEndAic - ctx.eBegAic;
    ctx.cm = static_cast<int32_t>(ctx.myNAic);
    ctx.cm16 = (ctx.cm + 15) & ~15;
    ctx.cmad = static_cast<uint16_t>((ctx.cm == 1) ? 2 : ctx.cm);
}

static __aicore__ inline void dstlocal_aic_fast_load(
    const DstLocalAicCtx& ctx, __cbuf__ float* l1Ea1, int32_t ce0, int32_t ce1, int32_t ce016)
{
    ls82_mm::ls82_c_nd2nz(ctx.sWe2, ctx.we + 8192, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.l1Ea, ctx.ea + ctx.eBegAic * 64, ce0, 64);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    ls82_mm::ls82_c_nd2nz(ctx.sWe0, ctx.we, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWe1, ctx.we + 4096, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWn0, ctx.wn, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.l1Nd, ctx.node + ctx.nBegAic * 64, ctx.cm, 64);
    if (ce1 > 0) {
        ls82_mm::ls82_c_nd2nz(l1Ea1, ctx.ea + (ctx.eBegAic + ce0) * 64, ce1, 64);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    ls82_mm::ls82_c_w2l0b(ctx.l0B0, ctx.sWe2, 64, 64);
    m82_vu::lca<false, inc>(static_cast<uint8_t>((ce016 >> 4) * 8), 1, 0, 0, 0, ctx.l1Ea, ctx.l0AEa);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    ls82_mm::ls82_c_w2l0b(ctx.l0B1, ctx.sWe0, 64, 64);
    ls82_mm::ls82_c_w2l0b(ctx.l0B2, ctx.sWe1, 64, 64);
    ls82_mm::ls82_c_w2l0b(ctx.l0B3, ctx.sWn0, 64, 64);
    m82_vu::lca<false, inc>(static_cast<uint8_t>((ctx.cm16 >> 4) * 8), 1, 0, 0, 0, ctx.l1Nd, ctx.l0ANd);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
}

static __aicore__ inline void dstlocal_aic_fast_tail_ea(
    const DstLocalAicCtx& ctx, __cbuf__ float* l1Ea1, int32_t ce0, int32_t ce1)
{
    const int32_t ce116 = (ce1 + 15) & ~15;
    m82_vu::wf<PIPE_M, PIPE_MTE1>(EVENT_ID3);
    m82_vu::lca<false, inc>(static_cast<uint8_t>((ce116 >> 4) * 8), 1, 0, 0, 0, l1Ea1, ctx.l0AEa);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID3);
    m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID3);
    m82_vu::mm<true, false, true>(static_cast<uint16_t>((ce1 == 1) ? 2 : ce1), 64, 64, 0,
                                  ctx.l0AEa, ctx.l0B0, ctx.l0C0);
    m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID0);
    copy_matrix_cc_to_gm(ctx.gPea + (ctx.eBegAic + ce0) * 64, ctx.l0C0, 0, 64, static_cast<uint16_t>(ce1),
                         64, static_cast<uint16_t>(ce116), 0, NoQuant, 0, false, true);
    m82_vu::xs<0x0, PIPE_FIX>(9);
}

static __aicore__ inline void dstlocal_aic_stage1_fast(const DstLocalAicCtx& ctx)
{
    __cbuf__ float* l1Ea1 = reinterpret_cast<__cbuf__ float*>(131072);
    const int32_t ce0 = static_cast<int32_t>((ctx.ecAic <= 128) ? ctx.ecAic : 128);
    const int32_t ce1 = static_cast<int32_t>(ctx.ecAic - ce0);
    const int32_t ce016 = (ce0 + 15) & ~15;
    const uint16_t ce0md = static_cast<uint16_t>((ce0 == 1) ? 2 : ce0);
    dstlocal_aic_fast_load(ctx, l1Ea1, ce0, ce1, ce016);
    m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    m82_vu::mm<true, false, true>(ce0md, 64, 64, 0, ctx.l0AEa, ctx.l0B0, ctx.l0C0);
    if (ce1 > 0) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(EVENT_ID3);
    }
    m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID0);
    copy_matrix_cc_to_gm(ctx.gPea + ctx.eBegAic * 64, ctx.l0C0, 0, 64, static_cast<uint16_t>(ce0),
                         64, static_cast<uint16_t>(ce016), 0, NoQuant, 0, false, true);
    if (ce1 > 0) {
        m82_vu::sf<PIPE_FIX, PIPE_M>(EVENT_ID3);
    }
    m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
    m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0ANd, ctx.l0B1, ctx.l0C1);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID1);
    m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0ANd, ctx.l0B2, ctx.l0C2);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID2);
    m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0ANd, ctx.l0B3, ctx.l0C3);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID3);
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID1);
    copy_matrix_cc_to_gm(ctx.gmPs + ctx.nBegAic * 64, ctx.l0C1, 0, 64, static_cast<uint16_t>(ctx.cm),
                         64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
    if (ce1 == 0) {
        m82_vu::xs<0x0, PIPE_FIX>(9);
    }
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID2);
    copy_matrix_cc_to_gm(ctx.gmPd + ctx.nBegAic * 64, ctx.l0C2, 0, 64, static_cast<uint16_t>(ctx.cm),
                         64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID3);
    copy_matrix_cc_to_gm(ctx.gPself + ctx.nBegAic * 64, ctx.l0C3, 0, 64, static_cast<uint16_t>(ctx.cm),
                         64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
    if (ce1 > 0) {
        dstlocal_aic_fast_tail_ea(ctx, l1Ea1, ce0, ce1);
    }
    m82_vu::xw(9);
    m82_vu::xs<0x2, PIPE_FIX>(1);
}

static __aicore__ inline void dstlocal_aic_stage1_general(const DstLocalAicCtx& ctx)
{
    ls82_mm::ls82_c_nd2nz(ctx.sWe0, ctx.we, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWe1, ctx.we + 4096, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWe2, ctx.we + 8192, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWn0, ctx.wn, 64, 64);
    ls82_mm::ls82_c_syncl1();
    if (ctx.ecAic > 0) {
        ls82_mm::ls82_c_mm64_l1b(ctx.ea + ctx.eBegAic * 64, ctx.sWe2, ctx.gPea + ctx.eBegAic * 64, ctx.ecAic);
    }
    if (ctx.myNAic > 0) {
        ls82_mm::ls82_c_nd2nz(ctx.l1Ea, ctx.node + ctx.nBegAic * 64, ctx.cm, 64);
        m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        m82_vu::lca<false, inc>(static_cast<uint8_t>((ctx.cm16 >> 4) * 8), 1, 0, 0, 0, ctx.l1Ea, ctx.l0AEa);
        ls82_mm::ls82_c_w2l0b(ctx.l0B0, ctx.sWe0, 64, 64);
        ls82_mm::ls82_c_w2l0b(ctx.l0B1, ctx.sWe1, 64, 64);
        ls82_mm::ls82_c_w2l0b(ctx.l0B2, ctx.sWn0, 64, 64);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0AEa, ctx.l0B0, ctx.l0C0);
        m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID0);
        m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0AEa, ctx.l0B1, ctx.l0C1);
        m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID1);
        m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0AEa, ctx.l0B2, ctx.l0C2);
        m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID2);
        m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID0);
        copy_matrix_cc_to_gm(ctx.gmPs + ctx.nBegAic * 64, ctx.l0C0, 0, 64, static_cast<uint16_t>(ctx.cm),
                             64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
    }
    m82_vu::xs<0x0, PIPE_FIX>(9);
    if (ctx.myNAic > 0) {
        m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID1);
        copy_matrix_cc_to_gm(ctx.gmPd + ctx.nBegAic * 64, ctx.l0C1, 0, 64, static_cast<uint16_t>(ctx.cm),
                             64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
        m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID2);
        copy_matrix_cc_to_gm(ctx.gPself + ctx.nBegAic * 64, ctx.l0C2, 0, 64, static_cast<uint16_t>(ctx.cm),
                             64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
    }
    m82_vu::xw(9);
    m82_vu::xs<0x2, PIPE_FIX>(1);
}

static __aicore__ inline void dstlocal_aic_stage2(const DstLocalAicCtx& ctx)
{
    ls82_mm::ls82_c_nd2nz(ctx.sWn1, ctx.wn + 4096, 64, 64);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    m82_vu::sy<PIPE_M, PIPE_MTE1>(EVENT_ID2);
    m82_vu::sy<PIPE_FIX, PIPE_M>(EVENT_ID2);
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    ls82_mm::ls82_c_w2l0b(ctx.l0B0, ctx.sWn1, 64, 64);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
    m82_vu::xw(2);
    if (ctx.myNAic > 0) {
        ls82_mm::ls82_c_nd2nz(ctx.l1Ea, ctx.gmAg + ctx.nBegAic * 64, ctx.cm, 64);
        m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        m82_vu::lca<false, inc>(static_cast<uint8_t>((ctx.cm16 >> 4) * 8), 1, 0, 0, 0, ctx.l1Ea, ctx.l0AEa);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        m82_vu::mm<true, false, true>(ctx.cmad, 64, 64, 0, ctx.l0AEa, ctx.l0B0, ctx.l0C0);
        m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID0);
        copy_matrix_cc_to_gm(ctx.gmPag + ctx.nBegAic * 64, ctx.l0C0, 0, 64, static_cast<uint16_t>(ctx.cm),
                             64, static_cast<uint16_t>(ctx.cm16), 0, NoQuant, 0, false, true);
    }
    m82_vu::xs<0x2, PIPE_FIX>(3);
    ls82_mm::Ls82K1FixCfg ra{ ctx.sWe0, ctx.sWn0, ctx.gAnz, ctx.gEoEx, ctx.gLoc, ctx.aicId };
    ls82_mm::ls82_c_k1fix(ra);
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void dstlocal_aic_run(
    __gm__ const float* node, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* wn,
    __gm__ int32_t* gLoc, __gm__ float* gEoEx, __gm__ float* gAnz,
    __gm__ float* gmAg, __gm__ float* gmPag, __gm__ float* gmPs, __gm__ float* gmPd,
    __gm__ float* gPself, __gm__ float* gPea,
    int32_t aicNum, int64_t vNodes, int64_t vEdges)
{
    DstLocalAicCtx ctx{};
    ctx.node = node;
    ctx.ea = ea;
    ctx.we = we;
    ctx.wn = wn;
    ctx.gLoc = gLoc;
    ctx.gEoEx = gEoEx;
    ctx.gAnz = gAnz;
    ctx.gmAg = gmAg;
    ctx.gmPag = gmPag;
    ctx.gmPs = gmPs;
    ctx.gmPd = gmPd;
    ctx.gPself = gPself;
    ctx.gPea = gPea;
    dstlocal_aic_init_bufs(ctx);
    dstlocal_aic_init_ranges(ctx, aicNum, vNodes, vEdges);
    if (ctx.ecAic > 0 && ctx.ecAic <= 256 && ctx.myNAic > 0 && ctx.myNAic <= 64) {
        dstlocal_aic_stage1_fast(ctx);
    } else {
        dstlocal_aic_stage1_general(ctx);
    }
    dstlocal_aic_stage2(ctx);
}

#endif

}  // namespace mesh_mp_d64_dstlocal_detail

#endif  // MESH_MP_D64_DSTLOCAL_AIC_H

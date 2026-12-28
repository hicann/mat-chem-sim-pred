/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MESH_MP_D64_STREAM_AIC_H
#define MESH_MP_D64_STREAM_AIC_H

#include "mesh_mp_d64_fused.h"

namespace mesh_mp_d64_stream_detail {

#ifdef __DAV_C220_CUBE__

static __aicore__ inline int64_t stream_aic_div64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

struct StreamAicCtx {
    __gm__ const float* node;
    __gm__ const float* ea;
    __gm__ const float* we;
    __gm__ const float* wn;
    __gm__ float* no;
    __gm__ float* gmAg;
    __gm__ float* gmPag;
    __gm__ float* gmPs;
    __gm__ float* gmPd;
    __gm__ float* gPea;
    __gm__ float* gInc;
    __cbuf__ float* sWe0;
    __cbuf__ float* sWe1;
    __cbuf__ float* sWe2;
    __cbuf__ float* sWn0;
    __cbuf__ float* sWn1;
    __cbuf__ float* sBufA[2];
    __cbuf__ float* l1NodeCache;
    __ca__ float* cMatA[2];
    __cb__ float* l0B0;
    __cb__ float* l0B1;
    __cb__ float* l0B2;
    __cc__ float* l0C0;
    __cc__ float* l0C1;
    int64_t nBegAic;
    int64_t nEndAic;
    int64_t myNAic;
    int64_t nMidAic;
    int64_t myN0;
    int64_t myN1;
    int64_t eBegAic;
    int64_t eEndAic;
    int64_t eMidAic;
    int64_t ec0;
    int64_t ec1;
    int32_t nT0;
    int32_t nT1;
    int32_t nAllT;
    bool fuseStage2;
    bool cacheNode;
};

static __aicore__ inline void stream_aic_init_bufs(StreamAicCtx& ctx)
{
    ctx.sWe0 = reinterpret_cast<__cbuf__ float*>(0);
    ctx.sWe1 = reinterpret_cast<__cbuf__ float*>(16384);
    ctx.sWe2 = reinterpret_cast<__cbuf__ float*>(32768);
    ctx.sWn0 = reinterpret_cast<__cbuf__ float*>(49152);
    ctx.sWn1 = reinterpret_cast<__cbuf__ float*>(65536);
    ctx.sBufA[0] = reinterpret_cast<__cbuf__ float*>(81920);
    ctx.sBufA[1] = reinterpret_cast<__cbuf__ float*>(114688);
    ctx.l1NodeCache = reinterpret_cast<__cbuf__ float*>(147456);
    ctx.cMatA[0] = reinterpret_cast<__ca__ float*>(0);
    ctx.cMatA[1] = reinterpret_cast<__ca__ float*>(32768);
    ctx.l0B0 = reinterpret_cast<__cb__ float*>(0);
    ctx.l0B1 = reinterpret_cast<__cb__ float*>(16384);
    ctx.l0B2 = reinterpret_cast<__cb__ float*>(32768);
    ctx.l0C0 = reinterpret_cast<__cc__ float*>(0);
    ctx.l0C1 = reinterpret_cast<__cc__ float*>(32768);
}

static __aicore__ inline void stream_aic_init_ranges(
    StreamAicCtx& ctx, int32_t aicNum, int64_t vNodes, int64_t vEdges)
{
    const int32_t aicId = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int64_t den = static_cast<int64_t>(aicNum);
    ctx.nBegAic = stream_aic_div64(vNodes * aicId, den);
    ctx.nEndAic = stream_aic_div64(vNodes * (aicId + 1), den);
    ctx.myNAic = ctx.nEndAic - ctx.nBegAic;
    ctx.nMidAic = stream_aic_div64(vNodes * (aicId * 2 + 1), den * 2);
    ctx.eBegAic = stream_aic_div64(vEdges * aicId, den);
    ctx.eEndAic = stream_aic_div64(vEdges * (aicId + 1), den);
    const int64_t ecAic = ctx.eEndAic - ctx.eBegAic;
    ctx.eMidAic = ctx.eBegAic + (ecAic >> 1);
    ctx.ec0 = ctx.eMidAic - ctx.eBegAic;
    ctx.ec1 = ctx.eEndAic - ctx.eMidAic;
    ctx.fuseStage2 = (vEdges > 8192);
    ctx.myN0 = ctx.nMidAic - ctx.nBegAic;
    ctx.myN1 = ctx.nEndAic - ctx.nMidAic;
    ctx.nT0 = static_cast<int32_t>((ctx.myN0 + 127) >> 7);
    ctx.nT1 = static_cast<int32_t>((ctx.myN1 + 127) >> 7);
    ctx.nAllT = ctx.nT0 + ctx.nT1;
    ctx.cacheNode = (ctx.fuseStage2 && ctx.nAllT <= 8);
}

static __aicore__ inline void stream_aic_load_weights(const StreamAicCtx& ctx)
{
    ls82_mm::ls82_c_init();
    ls82_mm::ls82_c_nd2nz(ctx.sWe0, ctx.we, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWe1, ctx.we + 4096, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWe2, ctx.we + 8192, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWn0, ctx.wn, 64, 64);
    ls82_mm::ls82_c_nd2nz(ctx.sWn1, ctx.wn + 4096, 64, 64);
    ls82_mm::ls82_c_syncl1();
    ls82_mm::ls82_c_w2l0b(ctx.l0B0, ctx.sWe0, 64, 64);
    ls82_mm::ls82_c_w2l0b(ctx.l0B1, ctx.sWe1, 64, 64);
    ls82_mm::ls82_c_w2l0b(ctx.l0B2, ctx.sWe2, 64, 64);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
}

static __aicore__ inline void stream_aic_tile_range(
    const StreamAicCtx& ctx, int32_t t, bool splitHalf,
    int64_t& base, int64_t& tot, int32_t& ti)
{
    if (!splitHalf) {
        base = ctx.nBegAic;
        tot = ctx.myNAic;
        ti = t;
        return;
    }
    if (t < ctx.nT0) {
        base = ctx.nBegAic;
        tot = ctx.myN0;
        ti = t;
    } else {
        base = ctx.nMidAic;
        tot = ctx.myN1;
        ti = t - ctx.nT0;
    }
}

static __aicore__ inline void stream_aic_load_node_tile(
    const StreamAicCtx& ctx, int32_t t, int32_t slot)
{
    int64_t base = 0;
    int64_t tot = 0;
    int32_t ti = 0;
    stream_aic_tile_range(ctx, t, ctx.fuseStage2, base, tot, ti);
    __cbuf__ float* dst = ctx.cacheNode ? (ctx.l1NodeCache + t * 8192) : ctx.sBufA[slot];
    ls82_mm::ls82_c_ldta(dst, ctx.node, base, tot, 128, 64, ti);
}

static __aicore__ inline void stream_aic_stage1_fixout(
    const StreamAicCtx& ctx, int64_t rowOff, int32_t curM, int32_t curM16, bool hasNext)
{
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID2);
    copy_matrix_cc_to_gm(ctx.gmPs + rowOff, ctx.l0C0, 0, 64, static_cast<uint16_t>(curM),
                         64, static_cast<uint16_t>(curM16), 0, QuantMode_t::NoQuant, 0, false, true);
    if (hasNext) {
        m82_vu::sf<PIPE_FIX, PIPE_M>(EVENT_ID2);
    }
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID3);
    copy_matrix_cc_to_gm(ctx.gmPd + rowOff, ctx.l0C1, 0, 64, static_cast<uint16_t>(curM),
                         64, static_cast<uint16_t>(curM16), 0, QuantMode_t::NoQuant, 0, false, true);
    if (hasNext) {
        m82_vu::sf<PIPE_FIX, PIPE_M>(EVENT_ID3);
    }
}

static __aicore__ inline void stream_aic_stage1_tile(
    const StreamAicCtx& ctx, int32_t t, int32_t loopTiles)
{
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    int64_t base = 0;
    int64_t tot = 0;
    int32_t ti = 0;
    stream_aic_tile_range(ctx, t, ctx.fuseStage2, base, tot, ti);
    const int64_t mo = static_cast<int64_t>(ti) << 7;
    const int32_t curM = static_cast<int32_t>((tot - mo < 128) ? (tot - mo) : 128);
    const int32_t curM16 = (curM + 15) & ~15;
    const uint16_t curMad = static_cast<uint16_t>((curM == 1) ? 2 : curM);
    __cbuf__ float* curL1 = ctx.cacheNode ? (ctx.l1NodeCache + t * 8192) : ctx.sBufA[cs];
    if (t + 1 < loopTiles) {
        if (!ctx.cacheNode && t >= 1) {
            m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(ev[ns]);
        }
        stream_aic_load_node_tile(ctx, t + 1, ns);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(ev[ns]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[cs]);
    if (t >= 2) {
        m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[cs]);
    }
    m82_vu::lca<false, inc>(static_cast<uint8_t>((curM16 >> 4) * 8), 1, 0, 0, 0, curL1, ctx.cMatA[cs]);
    if (!ctx.cacheNode && t + 2 < loopTiles) {
        m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(ev[cs]);
    }
    m82_vu::sy<PIPE_MTE1, PIPE_M>(ev[cs]);
    if (t > 0) {
        m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID2);
        m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID3);
    }
    m82_vu::mm<true, false, true>(curMad, 64, 64, 0, ctx.cMatA[cs], ctx.l0B0, ctx.l0C0);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID2);
    m82_vu::mm<true, false, true>(curMad, 64, 64, 0, ctx.cMatA[cs], ctx.l0B1, ctx.l0C1);
    if (t + 2 < loopTiles) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cs]);
    }
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID3);
    stream_aic_stage1_fixout(ctx, (base + mo) * 64, curM, curM16, t + 1 < loopTiles);
}

static __aicore__ inline void stream_aic_stage1_nodes(const StreamAicCtx& ctx)
{
    const int32_t loopTiles = ctx.fuseStage2 ? ctx.nAllT : static_cast<int32_t>((ctx.myNAic + 127) >> 7);
    if (loopTiles > 0) {
        stream_aic_load_node_tile(ctx, 0, 0);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        for (int32_t t = 0; t < loopTiles; ++t) {
            stream_aic_stage1_tile(ctx, t, loopTiles);
        }
    }
    m82_vu::xs<0x0, PIPE_FIX>(9);
    m82_vu::sy<PIPE_MTE1, PIPE_MTE2>(EVENT_ID3);
    m82_vu::sy<PIPE_M, PIPE_MTE1>(EVENT_ID3);
    m82_vu::sy<PIPE_FIX, PIPE_M>(EVENT_ID0);
}

static __aicore__ inline void stream_aic_stage1_edges(const StreamAicCtx& ctx)
{
    const int64_t cuts0[4] = { 0, (ctx.ec0 < 128) ? ctx.ec0 : 128, (ctx.ec0 < 640) ? ctx.ec0 : 640, ctx.ec0 };
    const int64_t cuts1[4] = { 0, (ctx.ec1 < 128) ? ctx.ec1 : 128, (ctx.ec1 < 640) ? ctx.ec1 : 640, ctx.ec1 };
    for (int32_t w = 0; w < 3; ++w) {
        const int64_t a0 = ctx.eBegAic + cuts0[w];
        const int64_t a1 = ctx.eBegAic + cuts0[w + 1];
        const int64_t b0 = ctx.eMidAic + cuts1[w];
        const int64_t b1 = ctx.eMidAic + cuts1[w + 1];
        if (a1 > a0) {
            ls82_mm::ls82_c_mm64(ctx.ea + a0 * 64, ctx.l0B2, ctx.gPea + a0 * 64, a1 - a0);
        }
        if (b1 > b0) {
            ls82_mm::ls82_c_mm64(ctx.ea + b0 * 64, ctx.l0B2, ctx.gPea + b0 * 64, b1 - b0);
        }
        if (w == 0) {
            m82_vu::xw(9);
        }
        m82_vu::xs<0x2, PIPE_FIX>(4 + w);
    }
    ls82_mm::ls82_c_w2l0b(ctx.l0B0, ctx.sWn0, 64, 64);
    ls82_mm::ls82_c_w2l0b(ctx.l0B1, ctx.sWn1, 64, 64);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
}

static __aicore__ inline void stream_aic_stage2_node_mm(
    const StreamAicCtx& ctx, int32_t t, int64_t base, int64_t tot, int32_t ti,
    uint8_t blk16, uint16_t cmad, __cc__ float* l0CDst)
{
    __cbuf__ float* nSrc = ctx.cacheNode ? (ctx.l1NodeCache + t * 8192) : ctx.l1NodeCache;
    if (t == 0 && !ctx.cacheNode) {
        nSrc = ctx.sBufA[0];
    }
    if (!ctx.cacheNode) {
        ls82_mm::ls82_c_ldta(nSrc, ctx.node, base, tot, 128, 64, ti);
        ls82_mm::ls82_c_syncl1();
    }
    m82_vu::lca<false, inc>(blk16, 1, 0, 0, 0, nSrc, ctx.cMatA[0]);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
    m82_vu::mm<true, false, true>(cmad, 64, 64, 0, ctx.cMatA[0], ctx.l0B0, l0CDst);
    m82_vu::sy<PIPE_M, PIPE_MTE1>(EVENT_ID2);
}

static __aicore__ inline void stream_aic_stage2_prefetch_ag(
    const StreamAicCtx& ctx, int32_t t, int32_t ns, event_t evNs)
{
    if (t >= 1) {
        m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(evNs);
    }
    int64_t nBase = 0;
    int64_t nTot = 0;
    int32_t nTi = 0;
    stream_aic_tile_range(ctx, t + 1, true, nBase, nTot, nTi);
    ls82_mm::ls82_c_ldta(ctx.sBufA[ns], ctx.gmAg, nBase, nTot, 128, 64, nTi);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(evNs);
}

static __aicore__ inline void stream_aic_stage2_fused_tile(const StreamAicCtx& ctx, int32_t t)
{
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    __cc__ float* l0Cp[2] = { ctx.l0C0, ctx.l0C1 };
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    int64_t base = 0;
    int64_t tot = 0;
    int32_t ti = 0;
    stream_aic_tile_range(ctx, t, true, base, tot, ti);
    const int64_t mo = static_cast<int64_t>(ti) << 7;
    const int32_t curM = static_cast<int32_t>((tot - mo < 128) ? (tot - mo) : 128);
    const int32_t curM16 = (curM + 15) & ~15;
    const uint16_t cmad = static_cast<uint16_t>((curM == 1) ? 2 : curM);
    const uint8_t blk16 = static_cast<uint8_t>((curM16 >> 4) * 8);
    if (t + 1 < ctx.nAllT) {
        stream_aic_stage2_prefetch_ag(ctx, t, ns, ev[ns]);
    }
    if (t >= 2) {
        m82_vu::wf<PIPE_FIX, PIPE_M>(ev[cs]);
    }
    if (t > 0) {
        stream_aic_stage2_node_mm(ctx, t, base, tot, ti, blk16, cmad, l0Cp[cs]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[cs]);
    m82_vu::lca<false, inc>(blk16, 1, 0, 0, 0, ctx.sBufA[cs], ctx.cMatA[1]);
    m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(ev[cs]);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID3);
    m82_vu::pb<PIPE_M>();
    m82_vu::mm<true, false, false>(cmad, 64, 64, 0, ctx.cMatA[1], ctx.l0B1, l0Cp[cs]);
    m82_vu::sy<PIPE_M, PIPE_MTE1>(EVENT_ID3);
    m82_vu::sy<PIPE_M, PIPE_FIX>(ev[cs]);
    copy_matrix_cc_to_gm(ctx.no + (base + mo) * 64, l0Cp[cs], 0, 64, static_cast<uint16_t>(curM),
                         64, static_cast<uint16_t>(curM16), 0, QuantMode_t::NoQuant, 0, false, true);
    m82_vu::sf<PIPE_FIX, PIPE_M>(ev[cs]);
    if (t + 1 == ctx.nT0) {
        m82_vu::xs<0x2, PIPE_FIX>(3);
    }
}

static __aicore__ inline void stream_aic_stage2_fused(const StreamAicCtx& ctx)
{
    if (ctx.nAllT > 0) {
        int64_t base0 = 0;
        int64_t tot0 = 0;
        int32_t ti0 = 0;
        stream_aic_tile_range(ctx, 0, true, base0, tot0, ti0);
        const int32_t m0 = static_cast<int32_t>((tot0 < 128) ? tot0 : 128);
        const int32_t m016 = (m0 + 15) & ~15;
        stream_aic_stage2_node_mm(ctx, 0, base0, tot0, ti0, static_cast<uint8_t>((m016 >> 4) * 8),
                                  static_cast<uint16_t>((m0 == 1) ? 2 : m0), ctx.l0C0);
    }
    m82_vu::xw(2);
    if (ctx.nAllT > 0) {
        int64_t base0 = 0;
        int64_t tot0 = 0;
        int32_t ti0 = 0;
        stream_aic_tile_range(ctx, 0, true, base0, tot0, ti0);
        ls82_mm::ls82_c_ldta(ctx.sBufA[0], ctx.gmAg, base0, tot0, 128, 64, ti0);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
        for (int32_t t = 0; t < ctx.nAllT; ++t) {
            stream_aic_stage2_fused_tile(ctx, t);
        }
        m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID0);
        if (ctx.nAllT >= 2) {
            m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(EVENT_ID1);
        }
        m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID0);
        if (ctx.nAllT >= 2) {
            m82_vu::wf<PIPE_FIX, PIPE_M>(EVENT_ID1);
        }
    }
    if (ctx.nT0 == 0) {
        m82_vu::xs<0x2, PIPE_FIX>(3);
    }
    m82_vu::xs<0x2, PIPE_FIX>(6);
}

static __aicore__ inline void stream_aic_stage2(const StreamAicCtx& ctx)
{
    if (ctx.fuseStage2) {
        stream_aic_stage2_fused(ctx);
        return;
    }
    if (ctx.myNAic > 0) {
        ls82_mm::ls82_c_mm64(ctx.node + ctx.nBegAic * 64, ctx.l0B0, ctx.gInc + ctx.nBegAic * 64, ctx.myNAic);
    }
    m82_vu::xw(2);
    ls82_mm::ls82_c_mm64(ctx.gmAg + ctx.nBegAic * 64, ctx.l0B1,
                         ctx.gmPag + ctx.nBegAic * 64, ctx.nMidAic - ctx.nBegAic);
    m82_vu::xs<0x2, PIPE_FIX>(3);
    ls82_mm::ls82_c_mm64(ctx.gmAg + ctx.nMidAic * 64, ctx.l0B1,
                         ctx.gmPag + ctx.nMidAic * 64, ctx.nEndAic - ctx.nMidAic);
    m82_vu::xs<0x2, PIPE_FIX>(6);
}

static __aicore__ inline void stream_aic_run(
    __gm__ const float* node, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* wn,
    __gm__ float* no, __gm__ float* gmAg, __gm__ float* gmPag,
    __gm__ float* gmPs, __gm__ float* gmPd, __gm__ float* gPea, __gm__ float* gInc,
    int32_t aicNum, int64_t vNodes, int64_t vEdges)
{
    StreamAicCtx ctx{};
    ctx.node = node;
    ctx.ea = ea;
    ctx.we = we;
    ctx.wn = wn;
    ctx.no = no;
    ctx.gmAg = gmAg;
    ctx.gmPag = gmPag;
    ctx.gmPs = gmPs;
    ctx.gmPd = gmPd;
    ctx.gPea = gPea;
    ctx.gInc = gInc;
    stream_aic_init_bufs(ctx);
    stream_aic_init_ranges(ctx, aicNum, vNodes, vEdges);
    stream_aic_load_weights(ctx);
    stream_aic_stage1_nodes(ctx);
    stream_aic_stage1_edges(ctx);
    stream_aic_stage2(ctx);
    m82_vu::apb<PIPE_ALL>();
}

#endif

}  // namespace mesh_mp_d64_stream_detail

#endif  // MESH_MP_D64_STREAM_AIC_H

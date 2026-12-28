/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MESH_MP_D64_STREAM_AIV_H
#define MESH_MP_D64_STREAM_AIV_H

#include "mesh_mp_d64_fused.h"

namespace mesh_mp_d64_stream_detail {

#ifdef __DAV_C220_VEC__

static __aicore__ inline int64_t stream_aiv_div64(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    return num / den;
}

struct StreamAivCtx {
    __gm__ const float* node;
    __gm__ const int32_t* ei;
    __gm__ const float* be;
    __gm__ const float* bn;
    __gm__ float* no;
    __gm__ float* eo;
    __gm__ float* gmAg;
    __gm__ float* gmPag;
    __gm__ float* gmPs;
    __gm__ float* gmPd;
    __gm__ float* gPea;
    __gm__ float* gInc;
    int64_t vNodes;
    int64_t vEdges;
    int32_t act;
    int32_t vRes;
    __gm__ const uint8_t* psrcB;
    __gm__ const uint8_t* pdstB;
    __gm__ uint8_t* paggB;
    __ubuf__ int32_t* ubSrcAll;
    __ubuf__ int32_t* ubDstAll;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* ubPeaR[3];
    __ubuf__ float* ubSrcR[3];
    __ubuf__ float* ubDstR[3];
    int64_t nLo;
    int64_t nHi;
    int64_t eLo;
    int64_t eHi;
    int64_t cntE;
    int32_t vSub;
    bool preloadEi;
    bool useByteScale;
    bool hasBe;
    bool hasBn;
    bool aggZeroReady;
};

static __aicore__ inline void stream_aiv_init_ub(StreamAivCtx& ctx) {
    ctx.ubSrcAll = ls82_core::ls82_ubp<int32_t>(0);
    ctx.ubDstAll = ls82_core::ls82_ubp<int32_t>(2048);
    ctx.uBe = ls82_core::ls82_ubp<float>(4096);
    ctx.uBn = ls82_core::ls82_ubp<float>(4160);
    ctx.ubPeaR[0] = ls82_core::ls82_ubp<float>(12416);
    ctx.ubPeaR[1] = ls82_core::ls82_ubp<float>(14464);
    ctx.ubPeaR[2] = ls82_core::ls82_ubp<float>(16512);
    ctx.ubSrcR[0] = ls82_core::ls82_ubp<float>(18560);
    ctx.ubSrcR[1] = ls82_core::ls82_ubp<float>(20608);
    ctx.ubSrcR[2] = ls82_core::ls82_ubp<float>(22656);
    ctx.ubDstR[0] = ls82_core::ls82_ubp<float>(24704);
    ctx.ubDstR[1] = ls82_core::ls82_ubp<float>(26752);
    ctx.ubDstR[2] = ls82_core::ls82_ubp<float>(28800);
}

static __aicore__ inline void stream_aiv_init_ranges(StreamAivCtx& ctx, int32_t aicNum) {
    set_mask_norm();
    const int32_t vWid = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t aivNum = aicNum * 2;
    const int32_t aicId = vWid >> 1;
    ctx.vSub = vWid & 1;
    ctx.nLo = stream_aiv_div64(ctx.vNodes * vWid, static_cast<int64_t>(aivNum));
    ctx.nHi = stream_aiv_div64(ctx.vNodes * (vWid + 1), static_cast<int64_t>(aivNum));
    const int64_t eBegAic = stream_aiv_div64(ctx.vEdges * aicId, static_cast<int64_t>(aicNum));
    const int64_t eEndAic = stream_aiv_div64(ctx.vEdges * (aicId + 1), static_cast<int64_t>(aicNum));
    const int64_t eMidAic = eBegAic + ((eEndAic - eBegAic) >> 1);
    ctx.eLo = (ctx.vSub == 0) ? eBegAic : eMidAic;
    ctx.eHi = (ctx.vSub == 0) ? eMidAic : eEndAic;
    ctx.cntE = ctx.eHi - ctx.eLo;
    ctx.preloadEi = (ctx.cntE > 0 && ctx.cntE <= 2048);
    ctx.useByteScale = (ctx.vNodes <= 4194304);
    ctx.psrcB = reinterpret_cast<__gm__ const uint8_t*>(ctx.gmPs);
    ctx.pdstB = reinterpret_cast<__gm__ const uint8_t*>(ctx.gmPd);
    ctx.paggB = reinterpret_cast<__gm__ uint8_t*>(ctx.gmAg);
    ctx.hasBe = false;
    ctx.hasBn = false;
    ctx.aggZeroReady = false;
}

static __aicore__ inline void stream_aiv_setup_zero_and_bias(StreamAivCtx& ctx) {
    __ubuf__ float* ubZero = ls82_core::ls82_ubp<float>(4224);
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(ctx.be), ctx.uBe);
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(ctx.bn), ctx.uBn);
    if (ctx.preloadEi) {
        ls82_core::ls82_gm2ub_lin(ctx.ubSrcAll, ctx.ei + ctx.eLo, static_cast<int32_t>(ctx.cntE));
        ls82_core::ls82_gm2ub_lin(ctx.ubDstAll, ctx.ei + ctx.vEdges + ctx.eLo, static_cast<int32_t>(ctx.cntE));
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID3);
    ls82_core::ls82_zfill(ubZero, 4096);
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
    for (int64_t n0 = ctx.nLo; n0 < ctx.nHi; n0 += 64) {
        const int32_t cnt = static_cast<int32_t>((ctx.nHi - n0 < 64) ? (ctx.nHi - n0) : 64);
        m82_vu::st(1, static_cast<uint16_t>(cnt * 8), 0, 0, 0, ubZero, ctx.gmAg + n0 * 64);
    }
    m82_vu::xs<0x0, PIPE_MTE3>(8);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID3);
    for (int32_t j = 0; j < 64; ++j) {
        if (ctx.uBe[j] != 0.0f) {
            ctx.hasBe = true;
        }
        if (ctx.uBn[j] != 0.0f) {
            ctx.hasBn = true;
        }
    }
    if (ctx.preloadEi && ctx.useByteScale) {
        const uint8_t shRep = static_cast<uint8_t>((static_cast<int32_t>(ctx.cntE) + 63) >> 6);
        m82_vu::vmk(~0ULL, ~0ULL);
        vshl(reinterpret_cast<__ubuf__ uint32_t*>(ctx.ubSrcAll),
             reinterpret_cast<__ubuf__ uint32_t*>(ctx.ubSrcAll), 8u, shRep, 1, 1, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t*>(ctx.ubDstAll),
             reinterpret_cast<__ubuf__ uint32_t*>(ctx.ubDstAll), 8u, shRep, 1, 1, 8, 8);
        m82_vu::bv();
        m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID3);
    }
}

static __aicore__ inline void stream_aiv_edge_vec(const StreamAivCtx& ctx, int32_t slot, int32_t cc) {
    const uint8_t reps = static_cast<uint8_t>(cc);
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::a3b(reps, 1, 1, 1, 8, 8, 8, ctx.ubSrcR[slot], ctx.ubDstR[slot], ctx.ubSrcR[slot]);
    m82_vu::a3b(reps, 1, 1, 1, 8, 8, 8, ctx.ubPeaR[slot], ctx.ubSrcR[slot], ctx.ubPeaR[slot]);
    if (ctx.hasBe) {
        m82_vu::a3b(reps, 1, 1, 1, 8, 8, 0, ctx.ubPeaR[slot], ctx.uBe, ctx.ubPeaR[slot]);
    }
    if (ctx.act == 0) {
        m82_vu::rlb(reps, 1, 1, 8, 8, ctx.ubPeaR[slot], ctx.ubPeaR[slot]);
    } else {
        ls82_core::ls82_vact_f32(ctx.ubPeaR[slot], ls82_core::ls82_ubp<float>(8320),
                                 ls82_core::ls82_ubp<float>(10368), cc * 64, ctx.act, 1024);
    }
}

static __aicore__ inline void stream_aiv_ld_b64(__gm__ const uint8_t* base, uint64_t off, __ubuf__ float* dst) {
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(reinterpret_cast<__gm__ const float*>(base + off)), dst);
}

static __aicore__ inline void stream_aiv_st_b64(__ubuf__ float* src, __gm__ uint8_t* base, uint64_t off) {
    m82_vu::st(1, 8, 0, 0, 0, src, reinterpret_cast<__gm__ float*>(base + off));
}

static __aicore__ inline void stream_aiv_interleave1(
    const StreamAivCtx& ctx, int32_t slot, int32_t pSlot, int32_t idx, uint64_t ps, uint64_t pd, uint64_t ag) {
    stream_aiv_ld_b64(ctx.psrcB, ps, ctx.ubSrcR[pSlot] + idx * 64);
    stream_aiv_ld_b64(ctx.pdstB, pd, ctx.ubDstR[pSlot] + idx * 64);
    stream_aiv_st_b64(ctx.ubPeaR[slot] + idx * 64, ctx.paggB, ag);
}

static __aicore__ inline void stream_aiv_scatter_interleaved(
    const StreamAivCtx& ctx, int32_t slot, int32_t pSlot,
    int32_t lo, int32_t cc, int32_t pLo, int32_t pCnt) {
    const int32_t common = (cc < pCnt) ? cc : pCnt;
    const int32_t qEnd = common & ~3;
    __ubuf__ const int32_t* dCur = ctx.ubDstAll + lo;
    __ubuf__ const int32_t* sPre = ctx.ubSrcAll + pLo;
    __ubuf__ const int32_t* dPre = ctx.ubDstAll + pLo;
    int32_t i = 0;
    for (; i < qEnd; i += 4) {
        const uint64_t ps[4] = {
            static_cast<uint32_t>(sPre[i + 0]), static_cast<uint32_t>(sPre[i + 1]),
            static_cast<uint32_t>(sPre[i + 2]), static_cast<uint32_t>(sPre[i + 3])
        };
        const uint64_t pd[4] = {
            static_cast<uint32_t>(dPre[i + 0]), static_cast<uint32_t>(dPre[i + 1]),
            static_cast<uint32_t>(dPre[i + 2]), static_cast<uint32_t>(dPre[i + 3])
        };
        const uint64_t ag[4] = {
            static_cast<uint32_t>(dCur[i + 0]), static_cast<uint32_t>(dCur[i + 1]),
            static_cast<uint32_t>(dCur[i + 2]), static_cast<uint32_t>(dCur[i + 3])
        };
        stream_aiv_interleave1(ctx, slot, pSlot, i + 0, ps[0], pd[0], ag[0]);
        stream_aiv_interleave1(ctx, slot, pSlot, i + 1, ps[1], pd[1], ag[1]);
        stream_aiv_interleave1(ctx, slot, pSlot, i + 2, ps[2], pd[2], ag[2]);
        stream_aiv_interleave1(ctx, slot, pSlot, i + 3, ps[3], pd[3], ag[3]);
    }
    for (; i < common; ++i) {
        stream_aiv_interleave1(ctx, slot, pSlot, i, static_cast<uint32_t>(sPre[i]),
                               static_cast<uint32_t>(dPre[i]), static_cast<uint32_t>(dCur[i]));
    }
    for (int32_t k = common; k < cc; ++k) {
        stream_aiv_st_b64(ctx.ubPeaR[slot] + k * 64, ctx.paggB, static_cast<uint32_t>(dCur[k]));
    }
    AscendC::SetAtomicNone();
    for (int32_t k = common; k < pCnt; ++k) {
        stream_aiv_ld_b64(ctx.psrcB, static_cast<uint32_t>(sPre[k]), ctx.ubSrcR[pSlot] + k * 64);
        stream_aiv_ld_b64(ctx.pdstB, static_cast<uint32_t>(dPre[k]), ctx.ubDstR[pSlot] + k * 64);
    }
}

static __aicore__ inline void stream_aiv_scatter_plain(
    const StreamAivCtx& ctx, int32_t slot, int32_t pSlot,
    int32_t lo, int32_t cc, int32_t pLo, int32_t pCnt, bool hasPref) {
    if (ctx.useByteScale) {
        __ubuf__ const int32_t* dCur = ctx.ubDstAll + lo;
        for (int32_t i = 0; i < cc; ++i) {
            stream_aiv_st_b64(ctx.ubPeaR[slot] + i * 64, ctx.paggB, static_cast<uint32_t>(dCur[i]));
        }
    } else {
        for (int32_t i = 0; i < cc; ++i) {
            m82_vu::st(1, 8, 0, 0, 0, ctx.ubPeaR[slot] + i * 64,
                       ctx.gmAg + static_cast<int64_t>(ctx.ubDstAll[lo + i]) * 64);
        }
    }
    if (hasPref) {
        for (int32_t k = 0; k < pCnt; ++k) {
            m82_vu::ld(1, 8, 0, 0, 0, ctx.gmPs + static_cast<int64_t>(ctx.ubSrcAll[pLo + k]) * 64,
                       ctx.ubSrcR[pSlot] + k * 64);
            m82_vu::ld(1, 8, 0, 0, 0, ctx.gmPd + static_cast<int64_t>(ctx.ubDstAll[pLo + k]) * 64,
                       ctx.ubDstR[pSlot] + k * 64);
        }
    }
}

static __aicore__ inline void stream_aiv_preload_chunk(
    StreamAivCtx& ctx, int32_t ch, int32_t nCh, int32_t bCnt, int32_t slot, int32_t& wDone) {
    const event_t ringEv[3] = { EVENT_ID0, EVENT_ID1, EVENT_ID2 };
    const int32_t lo = ch << 5;
    const int32_t cc = (bCnt - lo < 32) ? (bCnt - lo) : 32;
    const event_t evC = ringEv[slot];
    m82_vu::wf<PIPE_MTE2, PIPE_V>(evC);
    stream_aiv_edge_vec(ctx, slot, cc);
    if (!ctx.aggZeroReady) {
        m82_vu::xw(8);
        ctx.aggZeroReady = true;
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(evC);
    const bool hasPref = (ch + 2 < nCh);
    const int32_t pSlot = (slot == 0) ? 2 : (slot - 1);
    const int32_t pLo = (ch + 2) << 5;
    const int32_t pCnt = hasPref ? ((bCnt - pLo < 32) ? (bCnt - pLo) : 32) : 0;
    m82_vu::st(1, static_cast<uint16_t>(cc * 8), 0, 0, 0, ctx.ubPeaR[slot], ctx.eo + (ctx.eLo + lo) * 64);
    if (hasPref) {
        const int32_t needW = (pLo < 128) ? 0 : ((pLo < 640) ? 1 : 2);
        while (wDone <= needW) {
            m82_vu::xw(4 + wDone);
            wDone++;
        }
        m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(ringEv[pSlot]);
        m82_vu::ld(1, static_cast<uint16_t>(pCnt * 8), 0, 0, 0, ctx.gPea + (ctx.eLo + pLo) * 64, ctx.ubPeaR[pSlot]);
    }
    AscendC::SetAtomicAdd<float>();
    if (hasPref && ctx.useByteScale) {
        stream_aiv_scatter_interleaved(ctx, slot, pSlot, lo, cc, pLo, pCnt);
    } else {
        stream_aiv_scatter_plain(ctx, slot, pSlot, lo, cc, pLo, pCnt, hasPref);
    }
    AscendC::SetAtomicNone();
    m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(evC);
    if (hasPref) {
        m82_vu::sf<PIPE_MTE2, PIPE_V>(ringEv[pSlot]);
    }
}

static __aicore__ inline void stream_aiv_edges_preload(StreamAivCtx& ctx) {
    const event_t ringEv[3] = { EVENT_ID0, EVENT_ID1, EVENT_ID2 };
    const int32_t bCnt = static_cast<int32_t>(ctx.cntE);
    const int32_t nCh = (bCnt + 31) >> 5;
    m82_vu::xw(4);
    int32_t wDone = 1;
    m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID1);
    m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID2);
    const int32_t nPrime = (nCh > 1) ? 2 : 1;
    for (int32_t pr = 0; pr < nPrime; ++pr) {
        const int32_t lo = pr << 5;
        const int32_t cc = (bCnt - lo < 32) ? (bCnt - lo) : 32;
        m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(ringEv[pr]);
        ls82_w64::ls82_d64_ftch32(ctx.eLo + lo, cc, ctx.ubSrcAll + lo, ctx.ubDstAll + lo, ctx.useByteScale,
                                  ctx.ubPeaR[pr], ctx.ubSrcR[pr], ctx.ubDstR[pr],
                                  ctx.gPea, ctx.psrcB, ctx.pdstB, ctx.gmPs, ctx.gmPd);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(ringEv[pr]);
    }
    int32_t slot = 0;
    for (int32_t ch = 0; ch < nCh; ++ch) {
        stream_aiv_preload_chunk(ctx, ch, nCh, bCnt, slot, wDone);
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID1);
    m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID2);
    while (wDone < 3) {
        m82_vu::xw(4 + wDone);
        wDone++;
    }
}

static __aicore__ inline void stream_aiv_edges_stream_blk(StreamAivCtx& ctx, int64_t blk, int32_t bCnt) {
    ls82_core::ls82_gm2ub_lin(ctx.ubSrcAll, ctx.ei + blk, bCnt);
    ls82_core::ls82_gm2ub_lin(ctx.ubDstAll, ctx.ei + ctx.vEdges + blk, bCnt);
    m82_vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID3);
    for (int32_t lo = 0; lo < bCnt; lo += 32) {
        const int32_t cc = (bCnt - lo < 32) ? (bCnt - lo) : 32;
        ls82_w64::ls82_d64_ftch32(blk + lo, cc, ctx.ubSrcAll + lo, ctx.ubDstAll + lo, false,
                                  ctx.ubPeaR[0], ctx.ubSrcR[0], ctx.ubDstR[0],
                                  ctx.gPea, ctx.psrcB, ctx.pdstB, ctx.gmPs, ctx.gmPd);
        m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        stream_aiv_edge_vec(ctx, 0, cc);
        if (!ctx.aggZeroReady) {
            m82_vu::xw(8);
            ctx.aggZeroReady = true;
        }
        m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        m82_vu::st(1, static_cast<uint16_t>(cc * 8), 0, 0, 0, ctx.ubPeaR[0], ctx.eo + (blk + lo) * 64);
        AscendC::SetAtomicAdd<float>();
        for (int32_t i = 0; i < cc; ++i) {
            m82_vu::st(1, 8, 0, 0, 0, ctx.ubPeaR[0] + i * 64,
                       ctx.gmAg + static_cast<int64_t>(ctx.ubDstAll[lo + i]) * 64);
        }
        AscendC::SetAtomicNone();
        m82_vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    }
}

static __aicore__ inline void stream_aiv_edges_stream(StreamAivCtx& ctx) {
    const int64_t wCuts[4] = {
        0, (ctx.cntE < 128) ? ctx.cntE : 128, (ctx.cntE < 640) ? ctx.cntE : 640, ctx.cntE
    };
    for (int32_t w = 0; w < 3; ++w) {
        m82_vu::xw(4 + w);
        const int64_t w0 = ctx.eLo + wCuts[w];
        const int64_t w1 = ctx.eLo + wCuts[w + 1];
        for (int64_t blk = w0; blk < w1; blk += 2048) {
            const int64_t bEnd = (w1 - blk < 2048) ? w1 : (blk + 2048);
            stream_aiv_edges_stream_blk(ctx, blk, static_cast<int32_t>(bEnd - blk));
        }
    }
}

static __aicore__ inline void stream_aiv_load_node_tile(
    const StreamAivCtx& ctx, int64_t n0, int32_t cnt, int32_t slot, bool fuseStage2) {
    const uint16_t blks = static_cast<uint16_t>(cnt * 8);
    m82_vu::ld(1, blks, 0, 0, 0, (fuseStage2 ? ctx.no : ctx.gInc) + n0 * 64, ctx.ubPeaR[slot]);
    if (!fuseStage2) {
        m82_vu::ld(1, blks, 0, 0, 0, ctx.gmPag + n0 * 64, ctx.ubSrcR[slot]);
    }
    if (ctx.vRes) {
        m82_vu::ld(1, blks, 0, 0, 0, const_cast<__gm__ float*>(ctx.node + n0 * 64), ctx.ubDstR[slot]);
    }
}

static __aicore__ inline void stream_aiv_node_tile(
    const StreamAivCtx& ctx, int32_t nt, int32_t nNTiles, bool fuseStage2) {
    const event_t nEv[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t cur = nt & 1;
    const int32_t nxt = cur ^ 1;
    const int64_t n0 = ctx.nLo + (static_cast<int64_t>(nt) << 5);
    const int32_t cnt = static_cast<int32_t>((ctx.nHi - n0 < 32) ? (ctx.nHi - n0) : 32);
    const uint8_t reps = static_cast<uint8_t>(cnt);
    if (nt + 1 < nNTiles) {
        if (nt >= 1) {
            m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(nEv[nxt]);
        }
        const int64_t nn0 = ctx.nLo + (static_cast<int64_t>(nt + 1) << 5);
        const int32_t ncnt = static_cast<int32_t>((ctx.nHi - nn0 < 32) ? (ctx.nHi - nn0) : 32);
        stream_aiv_load_node_tile(ctx, nn0, ncnt, nxt, fuseStage2);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(nEv[nxt]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(nEv[cur]);
    m82_vu::vmk(~0ULL, ~0ULL);
    if (!fuseStage2) {
        m82_vu::a3b(reps, 1, 1, 1, 8, 8, 8, ctx.ubPeaR[cur], ctx.ubSrcR[cur], ctx.ubPeaR[cur]);
    }
    if (ctx.hasBn) {
        m82_vu::a3b(reps, 1, 1, 1, 8, 8, 0, ctx.ubPeaR[cur], ctx.uBn, ctx.ubPeaR[cur]);
    }
    if (ctx.act == 0) {
        m82_vu::rlb(reps, 1, 1, 8, 8, ctx.ubPeaR[cur], ctx.ubPeaR[cur]);
    } else {
        ls82_core::ls82_vact_f32(ctx.ubPeaR[cur], ls82_core::ls82_ubp<float>(8320),
                                 ls82_core::ls82_ubp<float>(10368), cnt * 64, ctx.act, 1024);
    }
    if (ctx.vRes) {
        m82_vu::a3b(reps, 1, 1, 1, 8, 8, 8, ctx.ubPeaR[cur], ctx.ubDstR[cur], ctx.ubPeaR[cur]);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(nEv[cur]);
    m82_vu::st(1, static_cast<uint16_t>(cnt * 8), 0, 0, 0, ctx.ubPeaR[cur], ctx.no + n0 * 64);
    if (nt + 2 < nNTiles) {
        m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(nEv[cur]);
    }
}

static __aicore__ inline void stream_aiv_nodes(const StreamAivCtx& ctx) {
    if (!ctx.aggZeroReady) {
        m82_vu::xw(8);
    }
    m82_vu::xs<0x0, PIPE_MTE3>(7);
    m82_vu::xw(7);
    m82_vu::xs<0x2, PIPE_MTE3>(2);
    m82_vu::xw(3);
    if (ctx.vSub == 1) {
        m82_vu::xw(6);
    }
    const bool fuseStage2 = (ctx.vEdges > 8192);
    const int32_t nNTiles = static_cast<int32_t>(((ctx.nHi - ctx.nLo) + 31) >> 5);
    if (nNTiles > 0) {
        const int32_t c0 = static_cast<int32_t>((ctx.nHi - ctx.nLo < 32) ? (ctx.nHi - ctx.nLo) : 32);
        stream_aiv_load_node_tile(ctx, ctx.nLo, c0, 0, fuseStage2);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    }
    for (int32_t nt = 0; nt < nNTiles; ++nt) {
        stream_aiv_node_tile(ctx, nt, nNTiles, fuseStage2);
    }
    if (ctx.vSub == 0) {
        m82_vu::xw(6);
    }
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void stream_aiv_run(
    __gm__ const float* node, __gm__ const int32_t* ei,
    __gm__ const float* be, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo, __gm__ float* gmAg, __gm__ float* gmPag,
    __gm__ float* gmPs, __gm__ float* gmPd, __gm__ float* gPea, __gm__ float* gInc,
    int32_t aicNum, int64_t vNodes, int64_t vEdges, int32_t act, int32_t vRes) {
    StreamAivCtx ctx{
        node, ei, be, bn, no, eo, gmAg, gmPag, gmPs, gmPd, gPea, gInc, vNodes, vEdges, act, vRes
    };
    stream_aiv_init_ub(ctx);
    stream_aiv_init_ranges(ctx, aicNum);
    stream_aiv_setup_zero_and_bias(ctx);
    if (ctx.preloadEi) {
        stream_aiv_edges_preload(ctx);
    } else {
        stream_aiv_edges_stream(ctx);
    }
    stream_aiv_nodes(ctx);
}

#endif

}  // namespace mesh_mp_d64_stream_detail

#endif  // MESH_MP_D64_STREAM_AIV_H

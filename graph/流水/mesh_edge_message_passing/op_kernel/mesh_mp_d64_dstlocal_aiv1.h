/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MESH_MP_D64_DSTLOCAL_AIV1_H
#define MESH_MP_D64_DSTLOCAL_AIV1_H

#include "mesh_mp_d64_fused.h"

namespace mesh_mp_d64_dstlocal_detail {

#ifdef __DAV_C220_VEC__

static __aicore__ inline int64_t dstlocal_aiv_div64(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    return num / den;
}

struct DstLocalAivCtx {
    __gm__ const float* node;
    __gm__ const int32_t* ei;
    __gm__ const float* ea;
    __gm__ const float* we;
    __gm__ const float* be;
    __gm__ const float* wn;
    __gm__ const float* bn;
    __gm__ float* no;
    __gm__ float* eo;
    __gm__ int32_t* gLoc;
    __gm__ float* gEoEx;
    __gm__ float* gAnz;
    __gm__ float* gmAg;
    __gm__ float* gmPag;
    __gm__ float* gmPs;
    __gm__ float* gmPd;
    __gm__ float* gPself;
    __gm__ float* gPea;
    int64_t vNodes;
    int64_t vEdges;
    int32_t act;
    int32_t vRes;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* ubNodeMy;
    __ubuf__ float* uAg;
    __ubuf__ float* ubNoMy;
    __ubuf__ float* ubPself;
    __ubuf__ float* uWn;
    __ubuf__ int32_t* ubMyEid;
    __ubuf__ int32_t* ubMySrc;
    __ubuf__ int32_t* ubMyLd;
    __ubuf__ float* ubOneHot;
    __ubuf__ uint32_t* ubRowOff16;
    int64_t nLo;
    int64_t nHi;
    int32_t aicId;
    int32_t vSub;
    int32_t cntN;
    int32_t iNBeg;
    int32_t cntE;
    int32_t myTrigCnt;
    bool hasBe;
    bool hasBn;
    bool needRepair;
    bool useStackIdx;
    int32_t sMyEid[256];
    int32_t sMySrc[256];
    int32_t sMyLd[256];
    int32_t myTrigLd[32];
    int32_t trigSlot[32];
    uint64_t myTrigMasks[32];
};

static __aicore__ inline void dstlocal_aiv_act(
    __ubuf__ float* buf, __ubuf__ float* scA, __ubuf__ float* scB, int32_t rows, int32_t act) {
    if (act == 0) {
        m82_vu::rlb(static_cast<uint8_t>(rows), 1, 1, 8, 8, buf, buf);
    } else {
        ls82_core::ls82_vact_f32(buf, scA, scB, rows * 64, act, 1024);
    }
}

static __aicore__ inline void dstlocal_aiv_init_ctx(DstLocalAivCtx& ctx, int32_t aicNum) {
    set_mask_norm();
    const int32_t vWid = static_cast<int32_t>(AscendC::GetBlockIdx());
    ctx.aicId = vWid >> 1;
    ctx.vSub = vWid & 1;
    const int64_t den = static_cast<int64_t>(aicNum);
    const int64_t nBegAic = dstlocal_aiv_div64(ctx.vNodes * ctx.aicId, den);
    const int64_t nEndAic = dstlocal_aiv_div64(ctx.vNodes * (ctx.aicId + 1), den);
    const int64_t nMidAic = nBegAic + ((nEndAic - nBegAic) >> 1);
    ctx.nLo = (ctx.vSub == 0) ? nBegAic : nMidAic;
    ctx.nHi = (ctx.vSub == 0) ? nMidAic : nEndAic;
    ctx.cntN = static_cast<int32_t>(ctx.nHi - ctx.nLo);
    ctx.iNBeg = static_cast<int32_t>(ctx.nLo);
    ctx.uBe = ls82_core::ls82_ubp<float>(0);
    ctx.uBn = ls82_core::ls82_ubp<float>(64);
    ctx.ubNodeMy = ls82_core::ls82_ubp<float>(256);
    ctx.uAg = ls82_core::ls82_ubp<float>(2304);
    ctx.ubNoMy = ls82_core::ls82_ubp<float>(4352);
    ctx.ubPself = ls82_core::ls82_ubp<float>(6400);
    ctx.uWn = ls82_core::ls82_ubp<float>(8448);
    ctx.ubMyEid = ls82_core::ls82_ubp<int32_t>(16640);
    ctx.ubMySrc = ls82_core::ls82_ubp<int32_t>(18688);
    ctx.ubMyLd = ls82_core::ls82_ubp<int32_t>(20736);
    ctx.ubOneHot = ls82_core::ls82_ubp<float>(22784);
    ctx.ubRowOff16 = ls82_core::ls82_ubp<uint32_t>(23296);
}

static __aicore__ inline void dstlocal_aiv_preload_and_zero(const DstLocalAivCtx& ctx) {
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(ctx.be), ctx.uBe);
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(ctx.bn), ctx.uBn);
    ls82_core::ls82_gm2ub_lin(ls82_core::ls82_ubp<int32_t>(32128), ctx.ei, static_cast<int32_t>(ctx.vEdges));
    ls82_core::ls82_gm2ub_lin(ls82_core::ls82_ubp<int32_t>(34176), ctx.ei + ctx.vEdges,
                              static_cast<int32_t>(ctx.vEdges));
    if (ctx.cntN > 0) {
        m82_vu::ld(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0,
                   const_cast<__gm__ float*>(ctx.node + ctx.nLo * 64), ctx.ubNodeMy);
    }
    m82_vu::ld(1, 1024, 0, 0, 0, const_cast<__gm__ float*>(ctx.wn), ctx.uWn);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    ls82_core::ls82_zfill(ctx.ubOneHot, 512);
    if (ctx.cntN > 0) {
        ls82_core::ls82_zfill(ctx.uAg, ctx.cntN * 64);
        if (ctx.cntN <= 16) {
            ls82_core::ls82_zfill(ctx.uAg + 1024, ctx.cntN * 64);
        }
    }
    m82_vu::bv();
}

static __aicore__ inline void dstlocal_aiv_wn_max_and_cmp(const DstLocalAivCtx& ctx) {
    __ubuf__ float* ubAbsBn = ls82_core::ls82_ubp<float>(128);
    __ubuf__ float* ubColMax = ls82_core::ls82_ubp<float>(192);
    __ubuf__ float* ubWtmp = ls82_core::ls82_ubp<float>(23936);
    __ubuf__ int32_t* ubDst = ls82_core::ls82_ubp<int32_t>(34176);
    __ubuf__ float* ubDstF = ls82_core::ls82_ubp<float>(36224);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    const uint8_t eRep = static_cast<uint8_t>((ctx.vEdges + 63) >> 6);
    m82_vu::vmk(~0ULL, ~0ULL);
    vconv_s322f32(ubDstF, ubDst, eRep, 1, 1, 8, 8);
    m82_vu::ab(1, 1, 1, 8, 8, ctx.uBn, ubAbsBn);
    m82_vu::abb(128, 1, 1, 8, 8, ctx.uWn, ubWtmp);
    for (int32_t step = 64; step >= 2; step >>= 1) {
        m82_vu::mx(static_cast<uint8_t>(step), 1, 1, 1, 8, 8, 8, ubWtmp, ubWtmp + step * 64, ubWtmp);
        m82_vu::bv();
    }
    m82_vu::mx(1, 1, 1, 1, 8, 8, 8, ubWtmp, ubWtmp + 64, ubColMax);
    m82_vu::bv();
    ls82_core::ls82_lmask(32);
    m82_vu::mx(1, 1, 1, 1, 8, 8, 8, ubColMax, ubColMax + 32, ubWtmp);
    m82_vu::bv();
    ls82_core::ls82_lmask(16);
    m82_vu::mx(1, 1, 1, 1, 8, 8, 8, ubWtmp, ubWtmp + 16, ubWtmp);
    m82_vu::bv();
    ls82_core::ls82_lmask(8);
    m82_vu::mx(1, 1, 1, 1, 8, 8, 8, ubWtmp, ubWtmp + 8, ubWtmp);
    m82_vu::bv();
    m82_vu::vmk(~0ULL, ~0ULL);
    vcmpvs_ge(reinterpret_cast<__ubuf__ uint8_t*>(ls82_core::ls82_ubp<float>(38272)),
              ubDstF, static_cast<float>(ctx.nLo), eRep, 1, 1, 8, 8);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(ls82_core::ls82_ubp<float>(38400)),
              ubDstF, static_cast<float>(ctx.nHi), eRep, 1, 1, 8, 8);
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
}

static __aicore__ inline void dstlocal_aiv_scan_word(DstLocalAivCtx& ctx, int32_t w, int32_t iE) {
    __ubuf__ uint64_t* ubMGe = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(38272));
    __ubuf__ uint64_t* ubMLt = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(38400));
    __ubuf__ int32_t* ubSrc = ls82_core::ls82_ubp<int32_t>(32128);
    __ubuf__ int32_t* ubDst = ls82_core::ls82_ubp<int32_t>(34176);
    uint64_t m = ubMGe[w] & ubMLt[w];
    while (m != 0ULL) {
        const int32_t e = (w << 6) + ls82_core::ls82_tz64(m);
        m &= (m - 1ULL);
        if (e < iE) {
            const int32_t sc = ubSrc[e];
            const int32_t ld = ubDst[e] - ctx.iNBeg;
            if (ctx.cntE < 256) {
                ctx.sMyEid[ctx.cntE] = e;
                ctx.sMySrc[ctx.cntE] = sc;
                ctx.sMyLd[ctx.cntE] = ld;
            } else {
                ctx.ubMyEid[ctx.cntE] = e;
                ctx.ubMySrc[ctx.cntE] = sc;
                ctx.ubMyLd[ctx.cntE] = ld;
            }
            ctx.cntE++;
        }
    }
}

static __aicore__ inline void dstlocal_aiv_filter_edges(DstLocalAivCtx& ctx) {
    __ubuf__ float* ubWtmp = ls82_core::ls82_ubp<float>(23936);
    for (int32_t j = 0; j < 64; ++j) {
        if (ctx.uBe[j] != 0.0f) {
            ctx.hasBe = true;
        }
        if (ctx.uBn[j] != 0.0f) {
            ctx.hasBn = true;
        }
    }
    float wnMx = 0.0f;
    for (int32_t j = 0; j < 8; ++j) {
        if (ubWtmp[j] > wnMx) {
            wnMx = ubWtmp[j];
        }
    }
    ctx.needRepair = (wnMx > ls82_core::kLs82FixThresh);
    const int32_t eWords = static_cast<int32_t>((ctx.vEdges + 63) >> 6);
    const int32_t iE = static_cast<int32_t>(ctx.vEdges);
    for (int32_t w = 0; w < eWords; ++w) {
        dstlocal_aiv_scan_word(ctx, w, iE);
    }
    ctx.useStackIdx = (ctx.vNodes <= 256 && ctx.cntN <= 16 && ctx.cntE <= 256);
    if (!ctx.useStackIdx) {
        const int32_t cpLim = (ctx.cntE < 256) ? ctx.cntE : 256;
        for (int32_t i = 0; i < cpLim; ++i) {
            ctx.ubMyEid[i] = ctx.sMyEid[i];
            ctx.ubMySrc[i] = ctx.sMySrc[i];
            ctx.ubMyLd[i] = ctx.sMyLd[i];
        }
    }
}

static __aicore__ inline void dstlocal_aiv_check_we_repair(DstLocalAivCtx& ctx) {
    __ubuf__ float* ubWtmp = ls82_core::ls82_ubp<float>(23936);
    if (!ctx.needRepair) {
        m82_vu::ld(1, 1024, 0, 0, 0, const_cast<__gm__ float*>(ctx.we), ubWtmp);
        m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID1);
        if (ls82_core::ls82_maxabs(ubWtmp, ubWtmp, 128 * 64) > ls82_core::kLs82FixThresh) {
            ctx.needRepair = true;
        }
    }
    if (!ctx.needRepair) {
        m82_vu::ld(1, 512, 0, 0, 0, const_cast<__gm__ float*>(ctx.we + 128 * 64), ubWtmp);
        m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID1);
        if (ls82_core::ls82_maxabs(ubWtmp, ubWtmp, 64 * 64) > ls82_core::kLs82FixThresh) {
            ctx.needRepair = true;
        }
    }
    m82_vu::xw(1);
}

static __aicore__ inline void dstlocal_aiv_stack_load_pea(
    const int32_t* sMyEid, __gm__ const uint8_t* peaB, __ubuf__ float* dst, int32_t base, int32_t c) {
    for (int32_t i = 0; i < c; ++i) {
        const uint64_t off = static_cast<uint64_t>(sMyEid[base + i]) << 8;
        m82_vu::ld(1, 8, 0, 0, 0,
                   const_cast<__gm__ float*>(reinterpret_cast<__gm__ const float*>(peaB + off)), dst + i * 64);
    }
}

static __aicore__ inline void dstlocal_aiv_stack_accum(
    const int32_t* sMyLd, __ubuf__ float* uAg, __ubuf__ float* ubPeaCur, int32_t b0, int32_t c) {
    uint32_t seen0 = 0U;
    uint32_t seen1 = 0U;
    __ubuf__ float* ubAgg1 = uAg + 1024;
    for (int32_t i = 0; i < c; ++i) {
        const int32_t ld = sMyLd[b0 + i];
        const uint32_t bit = 1U << ld;
        if (!(seen0 & bit)) {
            seen0 |= bit;
            m82_vu::a3(1, 1, 1, 1, 8, 8, 8, uAg + ld * 64, ubPeaCur + i * 64, uAg + ld * 64);
        } else if (!(seen1 & bit)) {
            seen1 |= bit;
            m82_vu::a3(1, 1, 1, 1, 8, 8, 8, ubAgg1 + ld * 64, ubPeaCur + i * 64, ubAgg1 + ld * 64);
        } else {
            m82_vu::bv();
            seen0 = bit;
            seen1 = 0U;
            m82_vu::a3(1, 1, 1, 1, 8, 8, 8, uAg + ld * 64, ubPeaCur + i * 64, uAg + ld * 64);
        }
    }
    m82_vu::bv();
}

static __aicore__ inline void dstlocal_aiv_stack_tile(
    const DstLocalAivCtx& ctx, __ubuf__ float* ubPsrcAll, __ubuf__ float* uPd,
    __ubuf__ float* ubPea[2], int32_t t, int32_t nTiles) {
    const event_t tEv[2] = { EVENT_ID0, EVENT_ID1 };
    __ubuf__ float* ubActA = ls82_core::ls82_ubp<float>(45440);
    __ubuf__ float* ubActB = ls82_core::ls82_ubp<float>(46464);
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    const int32_t b0 = t << 5;
    const int32_t c = (ctx.cntE - b0 < 32) ? (ctx.cntE - b0) : 32;
    if (t + 1 < nTiles) {
        if (t >= 1) {
            m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(tEv[ns]);
            m82_vu::wf<PIPE_V, PIPE_MTE2>(tEv[ns]);
        }
        const int32_t nb0 = (t + 1) << 5;
        const int32_t nc = (ctx.cntE - nb0 < 32) ? (ctx.cntE - nb0) : 32;
        dstlocal_aiv_stack_load_pea(ctx.sMyEid, reinterpret_cast<__gm__ const uint8_t*>(ctx.gPea), ubPea[ns], nb0, nc);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(tEv[ns]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(tEv[cs]);
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t j = 0; j < c; ++j) {
        m82_vu::a3(1, 1, 1, 1, 8, 8, 8, ubPsrcAll + ctx.sMySrc[b0 + j] * 64,
                   uPd + ctx.sMyLd[b0 + j] * 64, ubActA + j * 64);
    }
    m82_vu::bv();
    m82_vu::a3b(static_cast<uint8_t>(c), 1, 1, 1, 8, 8, 8, ubPea[cs], ubActA, ubPea[cs]);
    dstlocal_aiv_act(ubPea[cs], ubActA, ubActB, c, ctx.act);
    m82_vu::sy<PIPE_V, PIPE_MTE3>(tEv[cs]);
    __gm__ uint8_t* eoB = reinterpret_cast<__gm__ uint8_t*>(ctx.eo);
    for (int32_t j = 0; j < c; ++j) {
        const uint64_t off = static_cast<uint64_t>(ctx.sMyEid[b0 + j]) << 8;
        m82_vu::st(1, 8, 0, 0, 0, ubPea[cs] + j * 64, reinterpret_cast<__gm__ float*>(eoB + off));
    }
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(tEv[cs]);
    }
    dstlocal_aiv_stack_accum(ctx.sMyLd, ctx.uAg, ubPea[cs], b0, c);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_V, PIPE_MTE2>(tEv[cs]);
    }
}

static __aicore__ inline void dstlocal_aiv_edges_stack(const DstLocalAivCtx& ctx) {
    __ubuf__ float* ubPsrcAll = ls82_core::ls82_ubp<float>(23936);
    __ubuf__ float* uPd = ls82_core::ls82_ubp<float>(40320);
    __ubuf__ float* ubPea[2] = { ls82_core::ls82_ubp<float>(41344), ls82_core::ls82_ubp<float>(43392) };
    m82_vu::ld(1, static_cast<uint16_t>(ctx.vNodes * 8), 0, 0, 0, ctx.gmPs, ubPsrcAll);
    if (ctx.cntN > 0) {
        m82_vu::ld(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.gmPd + ctx.nLo * 64, uPd);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    const int32_t nTiles = (ctx.cntE + 31) >> 5;
    if (nTiles > 0) {
        const int32_t c0 = (ctx.cntE < 32) ? ctx.cntE : 32;
        dstlocal_aiv_stack_load_pea(ctx.sMyEid, reinterpret_cast<__gm__ const uint8_t*>(ctx.gPea), ubPea[0], 0, c0);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    if (ctx.hasBe && ctx.cntN > 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::a3b(static_cast<uint8_t>(ctx.cntN), 1, 1, 1, 8, 8, 0, uPd, ctx.uBe, uPd);
    }
    for (int32_t t = 0; t < nTiles; ++t) {
        dstlocal_aiv_stack_tile(ctx, ubPsrcAll, uPd, ubPea, t, nTiles);
    }
    if (ctx.cntN > 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::a3b(static_cast<uint8_t>(ctx.cntN), 1, 1, 1, 8, 8, 8, ctx.uAg, ctx.uAg + 1024, ctx.uAg);
    }
}

static __aicore__ inline void dstlocal_aiv_ub_load_tile(
    const DstLocalAivCtx& ctx, __ubuf__ float* dstPea, __ubuf__ float* dstPs, int32_t base, int32_t c) {
    for (int32_t i = 0; i < c; ++i) {
        m82_vu::ld(1, 8, 0, 0, 0, ctx.gPea + static_cast<int64_t>(ctx.ubMyEid[base + i]) * 64, dstPea + i * 64);
        m82_vu::ld(1, 8, 0, 0, 0, ctx.gmPs + static_cast<int64_t>(ctx.ubMySrc[base + i]) * 64, dstPs + i * 64);
    }
}

static __aicore__ inline void dstlocal_aiv_ub_accum(
    const DstLocalAivCtx& ctx, __ubuf__ float* ubPeaCur, int32_t b0, int32_t c) {
    uint32_t seen = 0U;
    for (int32_t i = 0; i < c; ++i) {
        const int32_t ld = ctx.ubMyLd[b0 + i];
        const uint32_t bit = 1U << ld;
        if (seen & bit) {
            m82_vu::bv();
            seen = 0U;
        }
        seen |= bit;
        m82_vu::a3(1, 1, 1, 1, 8, 8, 8, ctx.uAg + ld * 64, ubPeaCur + i * 64, ctx.uAg + ld * 64);
    }
    m82_vu::bv();
}

static __aicore__ inline void dstlocal_aiv_ub_tile(
    const DstLocalAivCtx& ctx, __ubuf__ float* uPd,
    __ubuf__ float* ubPea[2], __ubuf__ float* uPs[2], int32_t t, int32_t nTiles) {
    const event_t tEv[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t cs = t & 1;
    const int32_t ns = cs ^ 1;
    const int32_t b0 = t << 5;
    const int32_t c = (ctx.cntE - b0 < 32) ? (ctx.cntE - b0) : 32;
    if (t + 1 < nTiles) {
        if (t >= 1) {
            m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(tEv[ns]);
        }
        const int32_t nb0 = (t + 1) << 5;
        const int32_t nc = (ctx.cntE - nb0 < 32) ? (ctx.cntE - nb0) : 32;
        dstlocal_aiv_ub_load_tile(ctx, ubPea[ns], uPs[ns], nb0, nc);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(tEv[ns]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(tEv[cs]);
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t i = 0; i < c; ++i) {
        m82_vu::a3(1, 1, 1, 1, 8, 8, 8, uPs[cs] + i * 64, uPd + ctx.ubMyLd[b0 + i] * 64, uPs[cs] + i * 64);
    }
    m82_vu::bv();
    m82_vu::a3b(static_cast<uint8_t>(c), 1, 1, 1, 8, 8, 8, ubPea[cs], uPs[cs], ubPea[cs]);
    if (ctx.hasBe) {
        m82_vu::a3b(static_cast<uint8_t>(c), 1, 1, 1, 8, 8, 0, ubPea[cs], ctx.uBe, ubPea[cs]);
    }
    dstlocal_aiv_act(ubPea[cs], ls82_core::ls82_ubp<float>(32128), ls82_core::ls82_ubp<float>(34176), c, ctx.act);
    dstlocal_aiv_ub_accum(ctx, ubPea[cs], b0, c);
    m82_vu::sy<PIPE_V, PIPE_MTE3>(tEv[cs]);
    for (int32_t i = 0; i < c; ++i) {
        m82_vu::st(1, 8, 0, 0, 0, ubPea[cs] + i * 64, ctx.eo + static_cast<int64_t>(ctx.ubMyEid[b0 + i]) * 64);
    }
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(tEv[cs]);
    }
}

static __aicore__ inline void dstlocal_aiv_edges_ub(const DstLocalAivCtx& ctx) {
    __ubuf__ float* ubPea[2] = { ls82_core::ls82_ubp<float>(23936), ls82_core::ls82_ubp<float>(25984) };
    __ubuf__ float* uPs[2] = { ls82_core::ls82_ubp<float>(28032), ls82_core::ls82_ubp<float>(30080) };
    __ubuf__ float* uPd = ls82_core::ls82_ubp<float>(36224);
    if (ctx.cntN > 0) {
        m82_vu::ld(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.gmPd + ctx.nLo * 64, uPd);
        m82_vu::ld(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.gPself + ctx.nLo * 64, ctx.ubPself);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    const int32_t nTiles = (ctx.cntE + 31) >> 5;
    if (nTiles > 0) {
        const int32_t c0 = (ctx.cntE < 32) ? ctx.cntE : 32;
        dstlocal_aiv_ub_load_tile(ctx, ubPea[0], uPs[0], 0, c0);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    for (int32_t t = 0; t < nTiles; ++t) {
        dstlocal_aiv_ub_tile(ctx, uPd, ubPea, uPs, t, nTiles);
    }
}

static __aicore__ inline void dstlocal_aiv_stage1(DstLocalAivCtx& ctx) {
    dstlocal_aiv_preload_and_zero(ctx);
    dstlocal_aiv_wn_max_and_cmp(ctx);
    dstlocal_aiv_filter_edges(ctx);
    dstlocal_aiv_check_we_repair(ctx);
    if (ctx.useStackIdx) {
        dstlocal_aiv_edges_stack(ctx);
    } else {
        dstlocal_aiv_edges_ub(ctx);
    }
    if (ctx.cntN > 0) {
        m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
        m82_vu::st(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.uAg, ctx.gmAg + ctx.nLo * 64);
    }
}

#endif

}  // namespace mesh_mp_d64_dstlocal_detail

#endif  // MESH_MP_D64_DSTLOCAL_AIV1_H

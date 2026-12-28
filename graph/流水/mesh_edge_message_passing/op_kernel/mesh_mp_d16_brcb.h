/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D16_BRCB_H
#define MESH_MP_D16_BRCB_H

#include "mesh_mp_ls82_common.h"

namespace ls82_d16_brcb_detail {

#ifdef __DAV_C220_VEC__
struct D16BrcbCtx {
    ls82_common::GmArgs gm;
    ls82_common::NodeRangeCfg cfg;
    int32_t nWords;
    int32_t mCnt;
    int32_t* inEid;
    int32_t* inSrc;
    int32_t* inLoc;
    __ubuf__ float* uWe;
    __ubuf__ float* uWn;
    __ubuf__ float* uNd;
    __ubuf__ float* uEa;
    __ubuf__ int32_t* uIdx;
    __ubuf__ float* ubDstF;
    __ubuf__ uint64_t* ubM0;
    __ubuf__ uint64_t* ubM1;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* uTa;
    __ubuf__ float* uTb;
    __ubuf__ float* ubBx0;
    __ubuf__ float* ubBx1;
    __ubuf__ float* uAc;
    __ubuf__ float* uPd;
    __ubuf__ float* uPn;
    __ubuf__ float* ubAgg0;
    __ubuf__ float* ubAgg1;
    __ubuf__ float* ubNo;
    __ubuf__ float* uEo;
};

static __aicore__ inline void InitUb(D16BrcbCtx& v)
{
    v.uIdx = ls82_core::ls82_ubp<int32_t>(0);
    v.ubDstF = ls82_core::ls82_ubp<float>(512);
    v.ubM0 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(768));
    v.ubM1 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(784));
    v.uBe = ls82_core::ls82_ubp<float>(800);
    v.uBn = ls82_core::ls82_ubp<float>(816);
    v.uWe = ls82_core::ls82_ubp<float>(832);
    v.uWn = ls82_core::ls82_ubp<float>(1600);
    v.uNd = ls82_core::ls82_ubp<float>(2112);
    v.uEa = ls82_core::ls82_ubp<float>(3136);
    v.uPd = ls82_core::ls82_ubp<float>(7232);
    v.uPn = ls82_core::ls82_ubp<float>(8256);
    v.ubAgg0 = ls82_core::ls82_ubp<float>(9280);
    v.ubAgg1 = ls82_core::ls82_ubp<float>(10304);
    v.ubNo = ls82_core::ls82_ubp<float>(11328);
    v.uEo = ls82_core::ls82_ubp<float>(12352);
    v.uTa = ls82_core::ls82_ubp<float>(16448);
    v.uTb = ls82_core::ls82_ubp<float>(16960);
    v.ubBx0 = ls82_core::ls82_ubp<float>(17536);
    v.ubBx1 = ls82_core::ls82_ubp<float>(25728);
    v.uAc = ls82_core::ls82_ubp<float>(33920);
}

static __aicore__ inline void PreloadAndCmp(D16BrcbCtx& v)
{
    ls82_core::ls82_gm2ub_lin(v.uIdx, v.gm.ei, 2 * v.cfg.vEdges);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID2);

    m82_vu::ld(1, static_cast<uint16_t>(v.cfg.vNodes * 2), 0, 0, 0, const_cast<__gm__ float*>(v.gm.node), v.uNd);
    m82_vu::ld(1, 96, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we), v.uWe);
    m82_vu::ld(1, 64, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn), v.uWn);
    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
    m82_vu::ld(1, static_cast<uint16_t>(v.cfg.vEdges * 2), 0, 0, 0, const_cast<__gm__ float*>(v.gm.ea), v.uEa);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);

    ls82_core::ls82_zfill(v.ubAgg0, v.cfg.cntN * 16);
    ls82_core::ls82_zfill(v.ubAgg1, v.cfg.cntN * 16);

    __ubuf__ const int32_t* eiDst = v.uIdx + v.cfg.vEdges;
    v.nWords = (v.cfg.vEdges + 63) >> 6;
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    ls82_common::CmpDstRange(v.ubDstF, eiDst, v.ubM0, v.ubM1, v.cfg.nLo, v.cfg.nHi, static_cast<uint8_t>(v.nWords));
    m82_vu::sf<PIPE_V, PIPE_S>(EVENT_ID2);
}

static __aicore__ inline void ProjNodeTile(const D16BrcbCtx& v, int32_t r0, int32_t rm)
{
    const uint8_t mRep = static_cast<uint8_t>(rm);
    const int32_t m64 = rm << 6;
    __ubuf__ float* a0 = v.uAc;
    __ubuf__ float* a1 = v.uAc + m64;
    __ubuf__ float* a2 = v.uAc + 2 * m64;
    __ubuf__ float* a3 = v.uAc + 3 * m64;
    __ubuf__ float* b0 = v.ubBx1;
    __ubuf__ float* b1 = v.ubBx1 + m64;
    __ubuf__ float* b2 = v.ubBx1 + 2 * m64;
    __ubuf__ float* b3 = v.ubBx1 + 3 * m64;
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_bdup16(v.ubBx0, v.uNd + (v.cfg.nLo + r0) * 16, static_cast<uint8_t>(rm * 2));
    m82_vu::bv();
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0, v.uWe + 256, a0);
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0 + 64, v.uWe + 256 + 64, a1);
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0 + 128, v.uWe + 256 + 128, a2);
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0 + 192, v.uWe + 256 + 192, a3);
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0, v.uWn, b0);
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0 + 64, v.uWn + 64, b1);
    m82_vu::m3(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0 + 128, v.uWn + 128, b2);
    m82_vu::m3b(mRep, 1, 1, 1, 8, 32, 0, v.ubBx0 + 192, v.uWn + 192, b3);
    m82_vu::a3(mRep, 1, 1, 1, 8, 8, 8, a0, a1, a0);
    m82_vu::a3(mRep, 1, 1, 1, 8, 8, 8, a2, a3, a2);
    m82_vu::a3(mRep, 1, 1, 1, 8, 8, 8, b0, b1, b0);
    m82_vu::a3b(mRep, 1, 1, 1, 8, 8, 8, b2, b3, b2);
    m82_vu::a3(mRep, 1, 1, 1, 8, 8, 8, a0, a2, a0);
    m82_vu::a3b(mRep, 1, 1, 1, 8, 8, 8, b0, b2, b0);
    ls82_core::ls82_lmask(32);
    m82_vu::a3(mRep, 1, 1, 1, 8, 8, 8, a0, a0 + 32, a0);
    m82_vu::a3b(mRep, 1, 1, 1, 8, 8, 8, b0, b0 + 32, b0);
    ls82_core::ls82_lmask(16);
    m82_vu::a3(mRep, 1, 1, 1, 2, 8, 8, a0, a0 + 16, v.uPd + r0 * 16);
    m82_vu::a3b(mRep, 1, 1, 1, 2, 8, 8, b0, b0 + 16, v.uPn + r0 * 16);
    m82_vu::a3(mRep, 1, 1, 1, 2, 2, 0, v.uPd + r0 * 16, v.uBe, v.uPd + r0 * 16);
    m82_vu::a3b(mRep, 1, 1, 1, 2, 2, 0, v.uPn + r0 * 16, v.uBn, v.uPn + r0 * 16);
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void CollectInEdges(D16BrcbCtx& v)
{
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID2);
    m82_vu::wf<PIPE_V, PIPE_S>(EVENT_ID2);
    __ubuf__ const int32_t* eiSrc = v.uIdx;
    __ubuf__ const int32_t* eiDst = v.uIdx + v.cfg.vEdges;
    v.mCnt = 0;
    for (int32_t w = 0; w < v.nWords; ++w) {
        uint64_t mask = ls82_common::MaskWord(v.ubM0, v.ubM1, w, v.cfg.vEdges);
        const int32_t base = w << 6;
        while (mask != 0ULL) {
            const int32_t e = base + ls82_core::ls82_tz64(mask);
            mask &= (mask - 1ULL);
            v.inEid[v.mCnt] = e;
            v.inSrc[v.mCnt] = eiSrc[e];
            v.inLoc[v.mCnt] = eiDst[e] - v.cfg.nLo;
            v.mCnt++;
        }
    }
}

static __aicore__ inline void ReduceSingleNode(const D16BrcbCtx& v)
{
    if (v.mCnt == 1) {
        ls82_core::ls82_lmask(16);
        m82_vu::asb(1, 1, 1, 2, 2, 0.0f, v.uEo, v.ubAgg0);
        return;
    }
    const int32_t half = v.mCnt >> 1;
    const int32_t odd = v.mCnt & 1;
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_vadd_lin(v.ubBx0, v.uEo, v.uEo + ((half + odd) << 4), half << 4);
    if (odd != 0) {
        ls82_core::ls82_lmask(16);
        m82_vu::as(1, 1, 1, 2, 2, 0.0f, v.uEo + (half << 4), v.ubBx0 + (half << 4));
        m82_vu::vmk(~0ULL, ~0ULL);
    }
    m82_vu::bv();
    for (int32_t rem = half + odd; rem > 1; ) {
        const int32_t h = rem >> 1;
        ls82_core::ls82_vadd_lin(v.ubBx0, v.ubBx0, v.ubBx0 + ((rem - h) << 4), h << 4);
        m82_vu::bv();
        rem -= h;
    }
    ls82_core::ls82_lmask(16);
    m82_vu::asb(1, 1, 1, 2, 2, 0.0f, v.ubBx0, v.ubAgg0);
}

static __aicore__ inline void UpdateEdges(const D16BrcbCtx& v)
{
    for (int32_t b0 = 0; b0 < v.mCnt; b0 += 32) {
        const int32_t bm = (v.mCnt - b0 < 32) ? (v.mCnt - b0) : 32;
        ls82_core::ls82_proj16_dual(
            v.uEo + b0 * 16, v.uNd, v.inSrc + b0, v.uWe,
            v.uEa, v.inEid + b0, v.uWe + 512,
            (v.cfg.cntN == 1) ? nullptr : v.uPd, v.inLoc + b0,
            v.ubBx0, v.ubBx1, v.uAc, bm);
        if (v.cfg.cntN == 1) {
            ls82_core::ls82_lmask(16);
            m82_vu::a3b(static_cast<uint8_t>(bm), 1, 1, 1, 2, 2, 0,
                        v.uEo + b0 * 16, v.uPd, v.uEo + b0 * 16);
            m82_vu::vmk(~0ULL, ~0ULL);
        }
    }
    if (v.cfg.act == 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::rlb(static_cast<uint8_t>((v.mCnt * 16 + 63) >> 6), 1, 1, 8, 8, v.uEo, v.uEo);
    } else {
        ls82_core::ls82_vact_pad(v.uEo, v.uTa, v.uTb, v.mCnt * 16, v.cfg.act, 512);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID1);
    for (int32_t si = 0; si < v.mCnt; ++si) {
        m82_vu::st(1, 2, 0, 0, 0, v.uEo + si * 16, v.gm.eo + static_cast<int64_t>(v.inEid[si]) * 16);
    }
}

static __aicore__ inline void AggAndProjNodes(const D16BrcbCtx& v)
{
    if (v.cfg.cntN == 1) {
        ReduceSingleNode(v);
    } else {
        ls82_common::DualBankScatter<uint64_t, int32_t, 4, 2>(v.ubAgg0, v.ubAgg1, v.uEo, v.inLoc, v.mCnt);
        m82_vu::vmk(~0ULL, ~0ULL);
        ls82_core::ls82_vadd_lin(v.ubAgg0, v.ubAgg0, v.ubAgg1, v.cfg.cntN * 16);
        m82_vu::bv();
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    if (v.cfg.cntN == 1) {
        ls82_core::ls82_mv16(v.ubNo, v.ubAgg0, v.uWn + 256, v.uPn, v.ubBx0, v.uAc);
    } else {
        for (int32_t r0 = 0; r0 < v.cfg.cntN; r0 += 32) {
            const int32_t rm = (v.cfg.cntN - r0 < 32) ? (v.cfg.cntN - r0) : 32;
            ls82_core::ls82_proj16(v.ubNo + r0 * 16, v.ubAgg0 + r0 * 16, v.uWn + 256, nullptr,
                                   v.ubBx0, v.uAc, rm);
        }
        ls82_core::ls82_vadd_lin(v.ubNo, v.ubNo, v.uPn, v.cfg.cntN * 16);
        m82_vu::bv();
    }
}

static __aicore__ inline void NodeEpilogue(const D16BrcbCtx& v)
{
    if (v.cfg.act == 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::rlb(static_cast<uint8_t>((v.cfg.cntN * 16 + 63) >> 6), 1, 1, 8, 8, v.ubNo, v.ubNo);
    } else {
        ls82_core::ls82_vact_pad(v.ubNo, v.uTa, v.uTb, v.cfg.cntN * 16, v.cfg.act, 512);
    }
    if (v.cfg.vRes != 0) {
        ls82_core::ls82_vadd_lin(v.ubNo, v.ubNo, v.uNd + v.cfg.nLo * 16, v.cfg.cntN * 16);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
    m82_vu::st(1, static_cast<uint16_t>(v.cfg.cntN * 2), 0, 0, 0, v.ubNo,
               v.gm.no + static_cast<int64_t>(v.cfg.nLo) * 16);
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void RunD16Brcb(const ls82_common::GmArgs& gm,
                                         ls82_common::NodeRangeCfg cfg, int32_t activeAiv)
{
    set_mask_norm();
    if (!ls82_common::SplitNodeRange(cfg, activeAiv)) {
        return;
    }
    int32_t inEid[256];
    int32_t inSrc[256];
    int32_t inLoc[256];
    D16BrcbCtx v;
    v.gm = gm;
    v.cfg = cfg;
    v.inEid = inEid;
    v.inSrc = inSrc;
    v.inLoc = inLoc;
    InitUb(v);
    PreloadAndCmp(v);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    for (int32_t r0 = 0; r0 < v.cfg.cntN; r0 += 32) {
        const int32_t rm = (v.cfg.cntN - r0 < 32) ? (v.cfg.cntN - r0) : 32;
        ProjNodeTile(v, r0, rm);
    }
    CollectInEdges(v);
    if (v.mCnt > 0) {
        UpdateEdges(v);
        AggAndProjNodes(v);
    } else {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::asb(static_cast<uint8_t>((v.cfg.cntN * 16 + 63) >> 6), 1, 1, 8, 8, 0.0f, v.uPn, v.ubNo);
    }
    NodeEpilogue(v);
}
#endif

}  // namespace ls82_d16_brcb_detail

#endif  // MESH_MP_D16_BRCB_H

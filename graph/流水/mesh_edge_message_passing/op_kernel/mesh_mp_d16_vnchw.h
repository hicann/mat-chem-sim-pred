/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D16_VNCHW_H
#define MESH_MP_D16_VNCHW_H

#include "mesh_mp_ls82_common.h"

namespace ls82_d16_vnchw_detail {

#ifdef __DAV_C220_VEC__
struct D16VnchwCtx {
    ls82_common::GmArgs gm;
    ls82_common::NodeRangeCfg cfg;
    int32_t eWords;
    int32_t mCnt;
    int16_t* sEid;
    uint8_t* sLoc;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* ubWe0T;
    __ubuf__ float* ubWe1T;
    __ubuf__ float* ubWe2T;
    __ubuf__ float* ubWn0T;
    __ubuf__ float* ubWn1T;
    __ubuf__ float* uNd;
    __ubuf__ float* uEa;
    __ubuf__ int32_t* uIdx;
    __ubuf__ int32_t* eiSrc;
    __ubuf__ int32_t* eiDst;
    __ubuf__ float* ubDstF;
    __ubuf__ uint64_t* ubM0;
    __ubuf__ uint64_t* ubM1;
    __ubuf__ uint32_t* ubSrcOf;
    __ubuf__ uint32_t* ubEaOf;
    __ubuf__ float* uPd;
    __ubuf__ float* ubPnod;
    __ubuf__ float* ubAgg0;
    __ubuf__ float* ubAgg1;
    __ubuf__ float* ubNo;
    __ubuf__ float* ubEo;
    __ubuf__ float* ubActA;
    __ubuf__ float* ubActB;
    __ubuf__ float* ubRed;
    __ubuf__ float* ubDup0;
    __ubuf__ float* ubDup1;
    __ubuf__ float* ubRawWe;
    __ubuf__ float* ubRawWn;
    __ubuf__ float* ubProd;
};

static __aicore__ inline void InitUb(D16VnchwCtx& v)
{
    v.uBe = ls82_core::ls82_ubp<float>(0);
    v.uBn = ls82_core::ls82_ubp<float>(64);
    v.ubWe0T = ls82_core::ls82_ubp<float>(256);
    v.ubWe1T = ls82_core::ls82_ubp<float>(512);
    v.ubWe2T = ls82_core::ls82_ubp<float>(768);
    v.ubWn0T = ls82_core::ls82_ubp<float>(1024);
    v.ubWn1T = ls82_core::ls82_ubp<float>(1280);
    v.uNd = ls82_core::ls82_ubp<float>(1536);
    v.uEa = ls82_core::ls82_ubp<float>(2560);
    v.uIdx = ls82_core::ls82_ubp<int32_t>(6656);
    v.ubDstF = ls82_core::ls82_ubp<float>(7168);
    v.ubM0 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(7424));
    v.ubM1 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(7488));
    v.ubSrcOf = ls82_core::ls82_ubp<uint32_t>(7552);
    v.ubEaOf = ls82_core::ls82_ubp<uint32_t>(7808);
    v.uPd = ls82_core::ls82_ubp<float>(8064);
    v.ubPnod = ls82_core::ls82_ubp<float>(8576);
    v.ubAgg0 = ls82_core::ls82_ubp<float>(9088);
    v.ubAgg1 = ls82_core::ls82_ubp<float>(9600);
    v.ubNo = ls82_core::ls82_ubp<float>(10112);
    v.ubEo = ls82_core::ls82_ubp<float>(10624);
    v.ubActA = ls82_core::ls82_ubp<float>(11136);
    v.ubActB = ls82_core::ls82_ubp<float>(11648);
    v.ubRed = ls82_core::ls82_ubp<float>(12160);
    v.ubDup0 = ls82_core::ls82_ubp<float>(13184);
    v.ubDup1 = ls82_core::ls82_ubp<float>(15232);
    v.ubRawWe = ls82_core::ls82_ubp<float>(20480);
    v.ubRawWn = ls82_core::ls82_ubp<float>(21248);
    v.ubProd = ls82_core::ls82_ubp<float>(20480);
}

static __aicore__ inline void PreloadAndCmp(D16VnchwCtx& v)
{
    const bool eAl8 = ((v.cfg.vEdges & 7) == 0);
    v.eiSrc = v.uIdx;
    v.eiDst = eAl8 ? (v.uIdx + v.cfg.vEdges) : (v.uIdx + 256);
    if (eAl8) {
        ls82_core::ls82_gm2ub_lin(v.uIdx, v.gm.ei, 2 * v.cfg.vEdges);
    } else {
        ls82_core::ls82_gm2ub_lin(v.eiSrc, v.gm.ei, v.cfg.vEdges);
        ls82_core::ls82_gm2ub_lin(v.eiDst, v.gm.ei + v.cfg.vEdges, v.cfg.vEdges);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID1);

    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
    m82_vu::ld(1, 96, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we), v.ubRawWe);
    m82_vu::ld(1, 64, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn), v.ubRawWn);
    m82_vu::ld(1, static_cast<uint16_t>(v.cfg.vNodes * 2), 0, 0, 0, const_cast<__gm__ float*>(v.gm.node), v.uNd);
    m82_vu::ld(1, static_cast<uint16_t>(v.cfg.vEdges * 2), 0, 0, 0, const_cast<__gm__ float*>(v.gm.ea), v.uEa);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);

    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_zfill(v.ubAgg0, v.cfg.cntN << 4);
    ls82_core::ls82_zfill(v.ubAgg1, v.cfg.cntN << 4);
    ls82_core::ls82_zfill(reinterpret_cast<__ubuf__ float*>(v.ubSrcOf), 256);
    ls82_core::ls82_zfill(reinterpret_cast<__ubuf__ float*>(v.ubEaOf), 256);

    v.eWords = (v.cfg.vEdges + 63) >> 6;
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    ls82_common::CmpDstRange(v.ubDstF, v.eiDst, v.ubM0, v.ubM1, v.cfg.nLo, v.cfg.nHi, static_cast<uint8_t>(v.eWords));
    m82_vu::sf<PIPE_V, PIPE_S>(EVENT_ID1);
}

static __aicore__ inline void NodeInitialProj(const D16VnchwCtx& v)
{
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    ls82_core::ls82_tr5x16();
    ls82_core::ls82_t16to64(v.ubDup0, v.uNd + (v.cfg.nLo << 4), v.cfg.cntN);
    m82_vu::vmk(~0ULL, ~0ULL);
#pragma clang loop unroll(disable)
    for (int32_t r = 0; r < v.cfg.cntN; ++r) {
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, v.ubDup0 + (r << 6), v.ubWe1T, v.ubProd + (r << 8));
        m82_vu::m3(4, 1, 1, 1, 8, 0, 8, v.ubDup0 + (r << 6), v.ubWn0T, v.ubProd + ((v.cfg.cntN + r) << 8));
    }
    m82_vu::bv();
    vcgadd(v.ubRed, v.ubProd, static_cast<uint8_t>(v.cfg.cntN << 3), 1, 1, 8);
    m82_vu::bv();
    vcpadd(v.uPd, v.ubRed, static_cast<uint8_t>(v.cfg.cntN), 1, 1, 8);
    m82_vu::bv();
    ls82_core::ls82_lmask(16);
    m82_vu::a3(static_cast<uint8_t>(v.cfg.cntN), 1, 1, 1, 2, 2, 0, v.uPd, v.uBe, v.uPd);
    m82_vu::a3b(static_cast<uint8_t>(v.cfg.cntN), 1, 1, 1, 2, 2, 0, v.uPd + (v.cfg.cntN << 4), v.uBn, v.ubPnod);
}

static __aicore__ inline void CollectInEdges(D16VnchwCtx& v)
{
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID1);
    m82_vu::wf<PIPE_V, PIPE_S>(EVENT_ID1);
    v.mCnt = 0;
    for (int32_t w = 0; w < v.eWords; ++w) {
        uint64_t mask = ls82_common::MaskWord(v.ubM0, v.ubM1, w, v.cfg.vEdges);
        const int32_t base = w << 6;
        while (mask != 0ULL) {
            const int32_t e = base + ls82_core::ls82_tz64(mask);
            mask &= (mask - 1ULL);
            v.sEid[v.mCnt] = static_cast<int16_t>(e);
            v.sLoc[v.mCnt] = static_cast<uint8_t>(v.eiDst[e] - v.cfg.nLo);
            v.ubSrcOf[v.mCnt] = static_cast<uint32_t>(v.eiSrc[e] << 6);
            v.ubEaOf[v.mCnt] = static_cast<uint32_t>(e << 6);
            v.mCnt++;
        }
    }
    m82_vu::sy<PIPE_S, PIPE_V>(EVENT_ID2);
}

static __aicore__ inline void EdgeTileStep(const D16VnchwCtx& v, int32_t off, uint32_t nodeAddr, uint32_t eaAddr)
{
    const int32_t cur = (off + 32 <= v.mCnt) ? 32 : (v.mCnt - off);
    const uint8_t rep8 = static_cast<uint8_t>((cur + 7) >> 3);
    m82_vu::vmk(~0ULL, ~0ULL);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(v.ubDup0), v.ubSrcOf + off, nodeAddr, 64, 8, rep8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(v.ubDup0 + 8), v.ubSrcOf + off, nodeAddr + 32, 64, 8, rep8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(v.ubDup1), v.ubEaOf + off, eaAddr, 64, 8, rep8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(v.ubDup1 + 8), v.ubEaOf + off, eaAddr + 32, 64, 8, rep8);
    m82_vu::bv();
    ls82_core::ls82_lmask(16);
    m82_vu::as(static_cast<uint8_t>(cur), 1, 1, 8, 8, 0.0f, v.ubDup0, v.ubDup0 + 16);
    m82_vu::asb(static_cast<uint8_t>(cur), 1, 1, 8, 8, 0.0f, v.ubDup1, v.ubDup1 + 16);
    ls82_core::ls82_lmask(32);
    m82_vu::as(static_cast<uint8_t>(cur), 1, 1, 8, 8, 0.0f, v.ubDup0, v.ubDup0 + 32);
    m82_vu::asb(static_cast<uint8_t>(cur), 1, 1, 8, 8, 0.0f, v.ubDup1, v.ubDup1 + 32);

    ls82_core::ls82_dot16p(v.ubEo, v.ubDup0, v.ubWe0T, v.ubDup1, v.ubWe2T, v.ubProd, v.ubRed, cur);
    ls82_core::ls82_lmask(16);
#pragma clang loop unroll(disable)
    for (int32_t i = 0; i < cur; ++i) {
        m82_vu::a3(1, 1, 1, 1, 2, 2, 2,
                   v.ubEo + (i << 4), v.uPd + (static_cast<int32_t>(v.sLoc[off + i]) << 4), v.ubEo + (i << 4));
    }
    m82_vu::bv();
    m82_vu::vmk(~0ULL, ~0ULL);
    if (v.cfg.act == 0) {
        m82_vu::rlb(static_cast<uint8_t>((cur * 16 + 63) >> 6), 1, 1, 8, 8, v.ubEo, v.ubEo);
    } else {
        ls82_core::ls82_vact_pad(v.ubEo, v.ubActA, v.ubActB, cur << 4, v.cfg.act, 512);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    for (int32_t i = 0; i < cur; ++i) {
        m82_vu::st(1, 2, 0, 0, 0, v.ubEo + (i << 4),
                   v.gm.eo + (static_cast<int64_t>(v.sEid[off + i]) << 4));
    }
    ls82_common::DualBankScatter<uint32_t, uint8_t, 4, 2>(v.ubAgg0, v.ubAgg1, v.ubEo, v.sLoc + off, cur);
    if (off + 32 < v.mCnt) {
        m82_vu::sy<PIPE_MTE3, PIPE_V>(EVENT_ID3);
    }
}

static __aicore__ inline void NodeEpilogue(const D16VnchwCtx& v)
{
    ls82_core::ls82_t16to64(v.ubDup0, v.ubAgg0, v.cfg.cntN);
    ls82_core::ls82_dot16p(v.ubNo, v.ubDup0, v.ubWn1T, nullptr, nullptr, v.ubProd, v.ubRed, v.cfg.cntN);
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_vadd_lin(v.ubNo, v.ubNo, v.ubPnod, v.cfg.cntN << 4);
    m82_vu::bv();
    if (v.cfg.act == 0) {
        m82_vu::rlb(static_cast<uint8_t>((v.cfg.cntN * 16 + 63) >> 6), 1, 1, 8, 8, v.ubNo, v.ubNo);
    } else {
        ls82_core::ls82_vact_pad(v.ubNo, v.ubActA, v.ubActB, v.cfg.cntN << 4, v.cfg.act, 512);
    }
    if (v.cfg.vRes != 0) {
        ls82_core::ls82_vadd_lin(v.ubNo, v.ubNo, v.uNd + (v.cfg.nLo << 4), v.cfg.cntN << 4);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    m82_vu::st(1, static_cast<uint16_t>(v.cfg.cntN * 2), 0, 0, 0, v.ubNo,
               v.gm.no + (static_cast<int64_t>(v.cfg.nLo) << 4));
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void RunD16Vnchw(const ls82_common::GmArgs& gm,
                                          ls82_common::NodeRangeCfg cfg, int32_t activeAiv)
{
    set_mask_norm();
    if (!ls82_common::SplitNodeRange(cfg, activeAiv)) {
        return;
    }
    int16_t sEid[256];
    uint8_t sLoc[256];
    D16VnchwCtx v;
    v.gm = gm;
    v.cfg = cfg;
    v.sEid = sEid;
    v.sLoc = sLoc;
    InitUb(v);
    PreloadAndCmp(v);
    NodeInitialProj(v);
    CollectInEdges(v);
    if (v.mCnt > 0) {
        const uint32_t nodeAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(v.uNd));
        const uint32_t eaAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(v.uEa));
#pragma clang loop unroll(disable)
        for (int32_t off = 0; off < v.mCnt; off += 32) {
            EdgeTileStep(v, off, nodeAddr, eaAddr);
        }
        m82_vu::vmk(~0ULL, ~0ULL);
        ls82_core::ls82_vadd_lin(v.ubAgg0, v.ubAgg0, v.ubAgg1, v.cfg.cntN << 4);
        m82_vu::bv();
    }
    NodeEpilogue(v);
}
#endif

}  // namespace ls82_d16_vnchw_detail

#endif  // MESH_MP_D16_VNCHW_H

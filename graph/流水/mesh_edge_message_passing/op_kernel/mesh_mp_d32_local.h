/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D32_LOCAL_H
#define MESH_MP_D32_LOCAL_H

#include "mesh_mp_d64_fused.h"
#include "mesh_mp_ls82_common.h"

namespace ls82_d32_local_detail {

constexpr int64_t kSlotF32 = 4096LL;

#ifdef __DAV_C220_CUBE__
struct CubeCtx {
    __gm__ float* myPdst;
    __gm__ float* myPnode;
    __gm__ float* myPsrc;
    int32_t vNodes;
    int32_t aicR0;
    int32_t aicCnt;
    int32_t nTiles;
    int32_t nMrnd;
    __cbuf__ float* sWe0;
    __cbuf__ float* sWe1;
    __cbuf__ float* sWn0;
    __cbuf__ float* l1Sub;
    __cbuf__ float* l1Nd;
    __ca__ float* l0ASub;
    __ca__ float* l0ANd;
    __cb__ float* l0BWe0;
    __cb__ float* l0BWe1;
    __cb__ float* l0BWn0;
    __cc__ float* l0CDst;
    __cc__ float* l0CNod;
    __cc__ float* l0CSrc;
};

static __aicore__ inline void CubeInitBuffers(CubeCtx& c, __gm__ float* ws, int32_t aicId)
{
    __gm__ float* mySlot = ws + static_cast<int64_t>(aicId) * kSlotF32;
    c.myPdst = mySlot;
    c.myPnode = mySlot + (c.aicCnt << 5);
    c.myPsrc = mySlot + ((c.aicCnt * 2) << 5);
    ls82_mm::ls82_c_init();
    c.sWe0 = reinterpret_cast<__cbuf__ float*>(0);
    c.sWe1 = reinterpret_cast<__cbuf__ float*>(4096);
    c.sWn0 = reinterpret_cast<__cbuf__ float*>(8192);
    c.l1Sub = reinterpret_cast<__cbuf__ float*>(12288);
    c.l1Nd = reinterpret_cast<__cbuf__ float*>(16384);
    c.l0ASub = reinterpret_cast<__ca__ float*>(0);
    c.l0ANd = reinterpret_cast<__ca__ float*>(2048);
    c.l0BWe0 = reinterpret_cast<__cb__ float*>(0);
    c.l0BWe1 = reinterpret_cast<__cb__ float*>(4096);
    c.l0BWn0 = reinterpret_cast<__cb__ float*>(8192);
    c.l0CDst = reinterpret_cast<__cc__ float*>(0);
    c.l0CNod = reinterpret_cast<__cc__ float*>(2048);
    c.l0CSrc = reinterpret_cast<__cc__ float*>(4096);
    c.nTiles = (c.vNodes + 15) >> 4;
    c.nMrnd = c.nTiles << 4;
}

static __aicore__ inline void CubeLoadAndMatmul(const CubeCtx& c, __gm__ const float* node,
                                                __gm__ const float* we, __gm__ const float* wn)
{
    ls82_mm::ls82_c_nd2nz(c.sWe0, we, 32, 32);
    ls82_mm::ls82_c_nd2nz(c.l1Nd, node, c.vNodes, 32);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    ls82_mm::ls82_c_nd2nz(c.sWe1, we + 1024, 32, 32);
    ls82_mm::ls82_c_nd2nz(c.sWn0, wn, 32, 32);
    ls82_mm::ls82_c_nd2nz(c.l1Sub, node + (c.aicR0 << 5), c.aicCnt, 32);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);

    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID0);
    ls82_mm::ls82_c_w2l0b(c.l0BWe0, c.sWe0, 32, 32);
    m82_vu::lca<false, inc>(static_cast<uint8_t>(c.nTiles * 4), 1, 0, 0, 0, c.l1Nd, c.l0ANd);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);

    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID1);
    ls82_mm::ls82_c_w2l0b(c.l0BWe1, c.sWe1, 32, 32);
    ls82_mm::ls82_c_w2l0b(c.l0BWn0, c.sWn0, 32, 32);
    m82_vu::lca<false, inc>(4, 1, 0, 0, 0, c.l1Sub, c.l0ASub);
    m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
}

static __aicore__ inline void CubeEmitProj(const CubeCtx& c)
{
    const uint16_t mmSub = static_cast<uint16_t>((c.aicCnt == 1) ? 2 : c.aicCnt);
    const uint16_t mmAll = static_cast<uint16_t>((c.vNodes == 1) ? 2 : c.vNodes);
    m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
    m82_vu::mm<true, false, true>(mmAll, 32, 32, 0, c.l0ANd, c.l0BWe0, c.l0CSrc);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
    m82_vu::mm<true, false, true>(mmSub, 32, 32, 0, c.l0ASub, c.l0BWe1, c.l0CDst);
    m82_vu::mm<true, false, true>(mmSub, 32, 32, 0, c.l0ASub, c.l0BWn0, c.l0CNod);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID1);

    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID0);
    copy_matrix_cc_to_gm(c.myPsrc, c.l0CSrc, 0, 32, static_cast<uint16_t>(c.vNodes),
                         32, static_cast<uint16_t>(c.nMrnd), 0, QuantMode_t::NoQuant, 0, false, true);
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID1);
    copy_matrix_cc_to_gm(c.myPdst, c.l0CDst, 0, 32, static_cast<uint16_t>(c.aicCnt),
                         32, 16, 0, QuantMode_t::NoQuant, 0, false, true);
    copy_matrix_cc_to_gm(c.myPnode, c.l0CNod, 0, 32, static_cast<uint16_t>(c.aicCnt),
                         32, 16, 0, QuantMode_t::NoQuant, 0, false, true);
}

static __aicore__ inline void CubeRun(const ls82_common::GmArgs& gm, __gm__ float* ws, int32_t vNodes)
{
    const int32_t aicId = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t aivNum = static_cast<int32_t>(AscendC::GetBlockNum()) * 2;
    const int32_t b0 = aicId * 2;
    const int32_t aicR0 = (aivNum >= vNodes)
        ? ((b0 < vNodes) ? b0 : vNodes)
        : ls82_common::SafeDiv32(vNodes * b0, aivNum);
    const int32_t aicR1 = (aivNum >= vNodes)
        ? ((b0 + 2 < vNodes) ? (b0 + 2) : vNodes)
        : ls82_common::SafeDiv32(vNodes * (b0 + 2), aivNum);
    const int32_t aicCnt = aicR1 - aicR0;
    if (aicCnt > 0) {
        CubeCtx c;
        c.vNodes = vNodes;
        c.aicR0 = aicR0;
        c.aicCnt = aicCnt;
        CubeInitBuffers(c, ws, aicId);
        CubeLoadAndMatmul(c, gm.node, gm.we, gm.wn);
        CubeEmitProj(c);
    }
    m82_vu::xs<0x2, PIPE_FIX>(1);
    m82_vu::apb<PIPE_ALL>();
}
#endif

#ifdef __DAV_C220_VEC__
struct VecCtx {
    ls82_common::GmArgs gm;
    __gm__ float* mySlot;
    int32_t vNodes;
    int32_t vEdges;
    int32_t act;
    int32_t vRes;
    int32_t nLo;
    int32_t nHi;
    int32_t cntN;
    int32_t aicR0;
    int32_t aicCnt;
    int32_t mCnt;
    int32_t* sEid;
    int32_t* sSrc;
    int32_t* sLoc;
    __ubuf__ int32_t* uIdx;
    __ubuf__ uint64_t* ubM0;
    __ubuf__ uint64_t* ubM1;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* ubRnode;
    __ubuf__ float* ubAgg0;
    __ubuf__ float* ubAgg1;
    __ubuf__ float* ubEo;
    __ubuf__ float* uTa;
    __ubuf__ float* uTb;
    __ubuf__ float* ubWe2;
    __ubuf__ float* ubWn1;
    __ubuf__ float* ubSlot;
    __ubuf__ float* ubEaMy;
    __ubuf__ float* uBr;
    __ubuf__ float* uAc;
};

static __aicore__ inline bool VecInitRange(VecCtx& v, __gm__ float* ws)
{
    const int32_t vWid = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t aivNum = static_cast<int32_t>(AscendC::GetBlockNum()) * 2;
    const int32_t aicId = vWid >> 1;
    int32_t aicR1 = 0;
    if (aivNum >= v.vNodes) {
        if (vWid >= v.vNodes) {
            return false;
        }
        v.nLo = vWid;
        v.nHi = vWid + 1;
        v.aicR0 = aicId * 2;
        aicR1 = (v.aicR0 + 2 < v.vNodes) ? (v.aicR0 + 2) : v.vNodes;
    } else {
        v.nLo = ls82_common::SafeDiv32(v.vNodes * vWid, aivNum);
        v.nHi = ls82_common::SafeDiv32(v.vNodes * (vWid + 1), aivNum);
        v.aicR0 = ls82_common::SafeDiv32(v.vNodes * (aicId * 2), aivNum);
        aicR1 = ls82_common::SafeDiv32(v.vNodes * (aicId * 2 + 2), aivNum);
    }
    v.cntN = v.nHi - v.nLo;
    v.aicCnt = aicR1 - v.aicR0;
    if (v.cntN <= 0) {
        return false;
    }
    v.mySlot = ws + static_cast<int64_t>(aicId) * kSlotF32;
    return true;
}

static __aicore__ inline void VecInitUb(VecCtx& v)
{
    v.uIdx = ls82_core::ls82_ubp<int32_t>(0);
    v.ubM0 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(640));
    v.ubM1 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(672));
    v.uBe = ls82_core::ls82_ubp<float>(704);
    v.uBn = ls82_core::ls82_ubp<float>(736);
    v.ubRnode = ls82_core::ls82_ubp<float>(768);
    v.ubAgg0 = ls82_core::ls82_ubp<float>(1024);
    v.ubAgg1 = ls82_core::ls82_ubp<float>(1280);
    v.ubEo = ls82_core::ls82_ubp<float>(1536);
    v.uTa = ls82_core::ls82_ubp<float>(2560);
    v.uTb = ls82_core::ls82_ubp<float>(3584);
    v.ubWe2 = ls82_core::ls82_ubp<float>(4608);
    v.ubWn1 = ls82_core::ls82_ubp<float>(5632);
    v.ubSlot = ls82_core::ls82_ubp<float>(6656);
    v.ubEaMy = ls82_core::ls82_ubp<float>(9856);
    v.uBr = ls82_core::ls82_ubp<float>(18048);
    v.uAc = ls82_core::ls82_ubp<float>(26240);
}

static __aicore__ inline void VecDecodeMaskWord(VecCtx& v, int32_t w,
                                                __ubuf__ const int32_t* eiSrc, __ubuf__ const int32_t* eiDst)
{
    uint64_t m = ls82_common::MaskWord(v.ubM0, v.ubM1, w, v.vEdges);
    const int32_t base = w << 6;
    while (m != 0ULL) {
        const int32_t e = base + ls82_core::ls82_tz64(m);
        m &= (m - 1ULL);
        v.sEid[v.mCnt] = e;
        v.sSrc[v.mCnt] = eiSrc[e];
        v.sLoc[v.mCnt] = eiDst[e] - v.nLo;
        m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.ea + (static_cast<int64_t>(e) << 5)),
                   v.ubEaMy + (v.mCnt << 5));
        v.mCnt++;
    }
}

static __aicore__ inline void VecPreloadAndFilter(VecCtx& v)
{
    ls82_core::ls82_gm2ub_lin(v.uIdx, v.gm.ei, 2 * v.vEdges);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID2);
    m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we + 2048), v.ubWe2);
    m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn + 1024), v.ubWn1);
    if (v.vRes != 0) {
        m82_vu::ld(1, static_cast<uint16_t>(v.cntN << 2), 0, 0, 0,
                   const_cast<__gm__ float*>(v.gm.node + (v.nLo << 5)), v.ubRnode);
    }
    m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    ls82_core::ls82_zfill(v.ubAgg0, v.cntN << 5);
    ls82_core::ls82_zfill(v.ubAgg1, v.cntN << 5);

    __ubuf__ const int32_t* eiSrc = v.uIdx;
    __ubuf__ const int32_t* eiDst = v.uIdx + v.vEdges;
    const int32_t eWords = (v.vEdges + 63) >> 6;
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    ls82_common::CmpDstRange(v.uTa, eiDst, v.ubM0, v.ubM1, v.nLo, v.nHi, static_cast<uint8_t>(eWords));
    m82_vu::sf<PIPE_V, PIPE_S>(EVENT_ID2);
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID2);
    m82_vu::wf<PIPE_V, PIPE_S>(EVENT_ID2);

    v.mCnt = 0;
    for (int32_t w = 0; w < eWords; ++w) {
        VecDecodeMaskWord(v, w, eiSrc, eiDst);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
}

static __aicore__ inline void VecProcessEdgeTile(const VecCtx& v, __ubuf__ float* uPd,
                                                 __ubuf__ float* uPs, int32_t t, int32_t m)
{
    if (t > 0) {
        m82_vu::wf<PIPE_MTE3, PIPE_V>(EVENT_ID2);
        ls82_core::ls82_bpack(v.uBr, v.ubEaMy + (t << 5), m, 32);
        ls82_core::ls82_mm32_oct(v.ubEo, v.uBr, v.ubWe2, v.uAc, m, false);
    }
    ls82_core::ls82_lmask(32);
    for (int32_t vi = 0; vi < m; ++vi) {
        m82_vu::a3(1, 1, 1, 1, 4, 4, 4,
                   uPs + (v.sSrc[t + vi] << 5), uPd + (v.sLoc[t + vi] << 5), v.uTa + (vi << 5));
    }
    m82_vu::bv();
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_vadd_lin(v.ubEo, v.ubEo, v.uTa, m << 5);
    m82_vu::bv();
    if (v.act == 0) {
        m82_vu::rlb(static_cast<uint8_t>(((m << 5) + 63) >> 6), 1, 1, 8, 8, v.ubEo, v.ubEo);
    } else {
        ls82_core::ls82_vact_pad(v.ubEo, v.uTa, v.uTb, m << 5, v.act, 1024);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
    for (int32_t i = 0; i < m; ++i) {
        m82_vu::st(1, 4, 0, 0, 0, v.ubEo + (i << 5),
                   v.gm.eo + (static_cast<int64_t>(v.sEid[t + i]) << 5));
    }
    if (t + 32 < v.mCnt) {
        m82_vu::sf<PIPE_MTE3, PIPE_V>(EVENT_ID2);
    }
    ls82_common::DualBankScatter<uint32_t, int32_t, 5, 4>(v.ubAgg0, v.ubAgg1, v.ubEo, v.sLoc + t, m);
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void VecNodeEpilogue(const VecCtx& v, __ubuf__ float* uPn)
{
    if (v.mCnt > 0) {
        ls82_core::ls82_vadd_lin(v.ubAgg0, v.ubAgg0, v.ubAgg1, v.cntN << 5);
        m82_vu::bv();
        ls82_core::ls82_bpack(v.uBr, v.ubAgg0, v.cntN, 32);
        ls82_core::ls82_mm32_oct(uPn, v.uBr, v.ubWn1, v.uAc, v.cntN, true);
    }
    if (v.act == 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::rlb(static_cast<uint8_t>(((v.cntN << 5) + 63) >> 6), 1, 1, 8, 8, uPn, uPn);
    } else {
        ls82_core::ls82_vact_pad(uPn, v.uTa, v.uTb, v.cntN << 5, v.act, 1024);
    }
    if (v.vRes != 0) {
        ls82_core::ls82_vadd_lin(uPn, uPn, v.ubRnode, v.cntN << 5);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    m82_vu::st(1, static_cast<uint16_t>(v.cntN << 2), 0, 0, 0, uPn, v.gm.no + (v.nLo << 5));
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void VecRun(const ls82_common::GmArgs& gm, __gm__ float* ws,
                                     int32_t vNodes, int32_t vEdges, int32_t act, int32_t vRes)
{
    set_mask_norm();
    int32_t sEid[256];
    int32_t sSrc[256];
    int32_t sLoc[256];
    VecCtx v;
    v.gm = gm;
    v.vNodes = vNodes;
    v.vEdges = vEdges;
    v.act = act;
    v.vRes = vRes;
    v.sEid = sEid;
    v.sSrc = sSrc;
    v.sLoc = sLoc;
    if (!VecInitRange(v, ws)) {
        m82_vu::xw(1);
        m82_vu::apb<PIPE_ALL>();
        return;
    }
    VecInitUb(v);
    VecPreloadAndFilter(v);
    if (v.mCnt > 0) {
        const int32_t m0 = (v.mCnt < 32) ? v.mCnt : 32;
        ls82_core::ls82_bpack(v.uBr, v.ubEaMy, m0, 32);
        ls82_core::ls82_mm32_oct(v.ubEo, v.uBr, v.ubWe2, v.uAc, m0, false);
    }
    m82_vu::xw(1);
    m82_vu::ld(1, static_cast<uint16_t>((v.vNodes + 2 * v.aicCnt) << 2), 0, 0, 0, v.mySlot, v.ubSlot);
    m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID1);

    __ubuf__ float* uPd = v.ubSlot + ((v.nLo - v.aicR0) << 5);
    __ubuf__ float* uPn = v.ubSlot + ((v.aicCnt + (v.nLo - v.aicR0)) << 5);
    __ubuf__ float* uPs = v.ubSlot + ((v.aicCnt * 2) << 5);
    ls82_core::ls82_lmask(32);
    m82_vu::a3(static_cast<uint8_t>(v.cntN), 1, 1, 1, 4, 4, 0, uPd, v.uBe, uPd);
    m82_vu::a3b(static_cast<uint8_t>(v.cntN), 1, 1, 1, 4, 4, 0, uPn, v.uBn, uPn);
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t t = 0; t < v.mCnt; t += 32) {
        const int32_t m = (v.mCnt - t < 32) ? (v.mCnt - t) : 32;
        VecProcessEdgeTile(v, uPd, uPs, t, m);
    }
    VecNodeEpilogue(v, uPn);
}
#endif

}  // namespace ls82_d32_local_detail

__aicore__ inline void ls82_d32_local(
    __gm__ const float* node, __gm__ const int32_t* ei, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* be, __gm__ const float* wn, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo, __gm__ float* ws,
    int32_t vNodes, int32_t vEdges, int32_t act, int32_t vRes)
{
    const ls82_common::GmArgs gm{node, ei, ea, we, be, wn, bn, no, eo};
#ifdef __DAV_C220_CUBE__
    ls82_d32_local_detail::CubeRun(gm, ws, vNodes);
#endif
#ifdef __DAV_C220_VEC__
    ls82_d32_local_detail::VecRun(gm, ws, vNodes, vEdges, act, vRes);
#endif
}

#endif  // MESH_MP_D32_LOCAL_H

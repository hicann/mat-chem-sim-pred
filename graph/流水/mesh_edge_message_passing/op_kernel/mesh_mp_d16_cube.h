/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D16_CUBE_H
#define MESH_MP_D16_CUBE_H

#include "mesh_mp_d16_cube_helpers.h"

namespace ls82_d16_cube_detail {

#ifdef __DAV_C220_VEC__
static __aicore__ inline void VecInitRanges(VecCtx& v, int32_t aicNum, int64_t vNodes, int64_t vEdges,
                                            __gm__ float* gProjBase)
{
    v.vWid = static_cast<int32_t>(AscendC::GetBlockIdx());
    v.aivNum = aicNum * 2;
    const int32_t aicId = v.vWid >> 1;
    const int32_t vSub = v.vWid & 1;
    v.nRows = static_cast<int32_t>(vNodes);
    v.eRows = static_cast<int32_t>(vEdges);
    v.n16 = v.nRows * 16;
    v.mySlot = gProjBase + static_cast<int64_t>(aicId) * 2048LL;

    const bool useTrans1 = (v.nRows <= v.aivNum && v.nRows >= 1);
    const bool useTrans2 = (((v.nRows & 1) == 0) && v.nRows >= 2 && v.aivNum >= (v.nRows >> 1));
    v.useTransPagg = useTrans1 || useTrans2;
    v.perOwn = useTrans1 ? 1 : 2;
    v.owners = useTrans1 ? v.nRows : (v.nRows >> 1);
    int32_t nHi = 0;
    if (v.useTransPagg) {
        if (v.vWid < v.owners) {
            v.nLo = v.vWid * v.perOwn;
            nHi = v.nLo + v.perOwn;
        } else {
            v.nLo = v.nRows;
            nHi = v.nRows;
        }
    } else {
        v.nLo = ls82_common::SafeDiv32(v.nRows * v.vWid, v.aivNum);
        nHi = ls82_common::SafeDiv32(v.nRows * (v.vWid + 1), v.aivNum);
    }
    v.cntN = nHi - v.nLo;

    const int32_t eaBeg = static_cast<int32_t>(CalcEaBound(vEdges, aicId, aicNum, vEdges >= 64 && aicId > 0));
    const int32_t eaEnd = static_cast<int32_t>(
        CalcEaBound(vEdges, aicId + 1, aicNum, vEdges >= 64 && aicId + 1 < aicNum));
    const int32_t eHalf = (eaEnd - eaBeg) >> 1;
    const int32_t eMid = eaBeg + ((vEdges >= 64) ? (eHalf & ~7) : eHalf);
    v.eLo = (vSub == 0) ? eaBeg : eMid;
    const int32_t eHi = (vSub == 0) ? eMid : eaEnd;
    v.cntE = eHi - v.eLo;
    v.kBankStr = (v.nRows <= 16) ? 256 : 512;
}

static __aicore__ inline void VecPreloadStage(const VecCtx& v)
{
    m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    if (v.cntN > 0) {
        m82_vu::ld(1, 32, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn + 256), v.ubWn1);
        m82_vu::ld(1, 2, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
        if (v.vRes != 0) {
            m82_vu::ld(1, static_cast<uint16_t>(v.cntN * 2), 0, 0, 0,
                       const_cast<__gm__ float*>(v.gm.node + v.nLo * 16), v.ubRnode);
        }
    }
    const int32_t b0Cnt = (v.cntE < 512) ? v.cntE : 512;
    if (b0Cnt > 0) {
        ls82_core::ls82_gm2ub_lin(v.ubSrc, v.gm.ei + v.eLo, b0Cnt);
        ls82_core::ls82_gm2ub_lin(v.ubDst, v.gm.ei + v.eRows + v.eLo, b0Cnt);
    }
    ls82_core::ls82_zfill(v.ubAgg8, 8 * v.kBankStr);
    m82_vu::bv();
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    if (b0Cnt > 0) {
        VecShiftAndPadIdx(v, b0Cnt, EVENT_ID0);
    }

    m82_vu::xw(1);
    const uint16_t pBlks = static_cast<uint16_t>((v.cntN > 0) ? (v.nRows * 6) : (v.nRows * 4));
    m82_vu::ld(1, pBlks, 0, 0, 0, v.mySlot, v.ubPAll);
    m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    ls82_core::ls82_lmask(16);
    m82_vu::a3(static_cast<uint8_t>(v.nRows), 1, 1, 1, 2, 2, 0, v.uPd, v.uBe, v.uPd);
    if (v.cntN > 0) {
        m82_vu::a3b(static_cast<uint8_t>(v.cntN), 1, 1, 1, 2, 2, 0, v.ubMyPnod, v.uBn, v.ubMyPnod);
    }
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void VecReloadIdxBlock(const VecCtx& v, int32_t blk0, int32_t bcnt)
{
    m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID2);
    m82_vu::sy<PIPE_S, PIPE_MTE2>(EVENT_ID2);
    ls82_core::ls82_gm2ub_lin(v.ubSrc, v.gm.ei + v.eLo + blk0, bcnt);
    ls82_core::ls82_gm2ub_lin(v.ubDst, v.gm.ei + v.eRows + v.eLo + blk0, bcnt);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID2);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID2);
    m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID2);
    VecShiftAndPadIdx(v, bcnt, EVENT_ID3);
}

static __aicore__ inline void VecPrefetchPea(const VecCtx& v, int32_t blk0, int32_t bcnt, int32_t lo,
                                             int32_t m, int32_t slot, bool& peaReady, bool* mte3Pend)
{
    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
    const int32_t nxt = slot ^ 1;
    const int32_t loN = lo + 128;
    if (!peaReady) {
        m82_vu::xw(4);
        peaReady = true;
        m82_vu::ld(1, static_cast<uint16_t>(m * 2), 0, 0, 0,
                   v.gPea + static_cast<int64_t>(v.eLo + blk0 + lo) * 16, v.ubEo[slot]);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(ev[slot]);
    }
    if (loN < bcnt) {
        const int32_t mn = (bcnt - loN < 128) ? (bcnt - loN) : 128;
        if (mte3Pend[nxt]) {
            m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(ev[nxt]);
            mte3Pend[nxt] = false;
        }
        m82_vu::ld(1, static_cast<uint16_t>(mn * 2), 0, 0, 0,
                   v.gPea + static_cast<int64_t>(v.eLo + blk0 + loN) * 16, v.ubEo[nxt]);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(ev[nxt]);
    }
}

static __aicore__ inline void VecProcessEdgeChunk(const VecCtx& v, int32_t blk0, int32_t bcnt, int32_t lo,
                                                  int32_t slot, bool& peaReady, bool* mte3Pend)
{
    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
    const int32_t m = (bcnt - lo < 128) ? (bcnt - lo) : 128;
    ls82_core::ls82_gath16(v.uTa, v.ubSrcB + lo, v.uPs, m);
    ls82_core::ls82_gath16(v.uTb, v.ubDstB + lo, v.uPd, m);
    m82_vu::bv();
    ls82_core::ls82_vadd_lin(v.uTa, v.uTa, v.uTb, m * 16);
    m82_vu::bv();

    VecPrefetchPea(v, blk0, bcnt, lo, m, slot, peaReady, mte3Pend);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(ev[slot]);
    __ubuf__ float* curEo = v.ubEo[slot];
    ls82_core::ls82_vadd_lin(curEo, curEo, v.uTa, m * 16);
    m82_vu::bv();
    if (v.act == 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::rlb(static_cast<uint8_t>((m * 16 + 63) >> 6), 1, 1, 8, 8, curEo, curEo);
    } else {
        ls82_core::ls82_vact_pad(curEo, v.uTa, v.uTb, m * 16, v.act, 2048);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(ev[slot]);
    m82_vu::st(1, static_cast<uint16_t>(m * 2), 0, 0, 0, curEo,
               v.gm.eo + static_cast<int64_t>(v.eLo + blk0 + lo) * 16);
    m82_vu::sf<PIPE_MTE3, PIPE_MTE2>(ev[slot]);
    mte3Pend[slot] = true;
    VecScatter8Bank(v, curEo, lo, m);
}

static __aicore__ inline void VecEdgeLoopStage(const VecCtx& v)
{
    bool peaReady = false;
    for (int32_t blk0 = 0; blk0 < v.cntE; blk0 += 512) {
        const int32_t bcnt = (v.cntE - blk0 < 512) ? (v.cntE - blk0) : 512;
        if (blk0 > 0) {
            VecReloadIdxBlock(v, blk0, bcnt);
        }
        bool mte3Pend[2] = {false, false};
        int32_t slot = 0;
        if (peaReady) {
            const int32_t m0 = (bcnt < 128) ? bcnt : 128;
            m82_vu::ld(1, static_cast<uint16_t>(m0 * 2), 0, 0, 0,
                       v.gPea + static_cast<int64_t>(v.eLo + blk0) * 16, v.ubEo[0]);
            m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        }
        for (int32_t lo = 0; lo < bcnt; lo += 128) {
            VecProcessEdgeChunk(v, blk0, bcnt, lo, slot, peaReady, mte3Pend);
            slot ^= 1;
        }
        if (mte3Pend[0]) {
            m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
        }
        if (mte3Pend[1]) {
            m82_vu::wf<PIPE_MTE3, PIPE_MTE2>(EVENT_ID1);
        }
    }
    if (!peaReady) {
        m82_vu::xw(4);
    }
}

static __aicore__ inline void VecFinalizeNodes(const VecCtx& v)
{
    const int32_t mySz = v.cntN * 16;
    m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID3);
    if (v.useTransPagg) {
        m82_vu::ld(1, static_cast<uint16_t>(v.aivNum * v.perOwn * 2), 0, 0, 0,
                   v.gPartBase + static_cast<int64_t>(v.vWid) * v.aivNum * (v.perOwn * 16LL), v.ubAllP);
    } else {
        m82_vu::ld(static_cast<uint16_t>(v.aivNum), static_cast<uint16_t>(mySz >> 3),
                   static_cast<uint16_t>((v.n16 - mySz) >> 3), 0, 0,
                   v.gPartBase + static_cast<int64_t>(v.nLo) * 16, v.ubAllP);
    }
    m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    for (int32_t remW = v.aivNum; remW > 1; ) {
        const int32_t h = remW >> 1;
        ls82_core::ls82_vadd_lin(v.ubAllP, v.ubAllP, v.ubAllP + (remW - h) * mySz, h * mySz);
        m82_vu::bv();
        remW -= h;
    }
    if (v.cntN == 1) {
        ls82_core::ls82_mv16(v.uTa, v.ubAllP, v.ubWn1, v.ubMyPnod, v.ubBx0, v.uAc);
        ls82_core::ls82_lmask(16);
        m82_vu::asb(1, 1, 1, 2, 2, 0.0f, v.uTa, v.ubMyPnod);
        m82_vu::vmk(~0ULL, ~0ULL);
    } else {
        ls82_core::ls82_proj16(v.uTa, v.ubAllP, v.ubWn1, nullptr, v.ubBx0, v.uAc, v.cntN);
        ls82_core::ls82_vadd_lin(v.ubMyPnod, v.ubMyPnod, v.uTa, mySz);
        m82_vu::bv();
    }
    if (v.act == 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::rlb(static_cast<uint8_t>((mySz + 63) >> 6), 1, 1, 8, 8, v.ubMyPnod, v.ubMyPnod);
    } else {
        ls82_core::ls82_vact_pad(v.ubMyPnod, v.uTa, v.uTb, mySz, v.act, 2048);
    }
    if (v.vRes != 0) {
        ls82_core::ls82_vadd_lin(v.ubMyPnod, v.ubMyPnod, v.ubRnode, mySz);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    m82_vu::st(1, static_cast<uint16_t>(v.cntN * 2), 0, 0, 0, v.ubMyPnod,
               v.gm.no + static_cast<int64_t>(v.nLo) * 16);
}

static __aicore__ inline void VecReduceAndNodeStage(const VecCtx& v)
{
    ls82_core::ls82_vadd_lin(v.ubAgg8, v.ubAgg8, v.ubAgg8 + 4 * v.kBankStr, 4 * v.kBankStr);
    m82_vu::bv();
    ls82_core::ls82_vadd_lin(v.ubAgg8, v.ubAgg8, v.ubAgg8 + 2 * v.kBankStr, 2 * v.kBankStr);
    m82_vu::bv();
    ls82_core::ls82_vadd_lin(v.ubAgg8, v.ubAgg8, v.ubAgg8 + 1 * v.kBankStr, v.n16);
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
    if (v.useTransPagg) {
        const uint16_t blks = static_cast<uint16_t>(v.perOwn * 2);
        m82_vu::st(static_cast<uint16_t>(v.owners), blks, 0, static_cast<uint16_t>((v.aivNum - 1) * blks), 0,
                   v.ubAgg8, v.gPartBase + static_cast<int64_t>(v.vWid) * (v.perOwn * 16LL));
    } else {
        m82_vu::st(1, static_cast<uint16_t>(v.nRows * 2), 0, 0, 0, v.ubAgg8,
                   v.gPartBase + static_cast<int64_t>(v.vWid) * v.n16);
    }
    m82_vu::xs<0x0, PIPE_MTE3>(8);
    m82_vu::xw(8);
    if (v.cntN > 0) {
        VecFinalizeNodes(v);
    }
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void VecRun(const ls82_common::GmArgs& gm, int32_t aicNum,
                                     int64_t vNodes, int64_t vEdges, int32_t act, int32_t vRes,
                                     __gm__ float* gProjBase, __gm__ float* gPartBase, __gm__ float* gPea)
{
    set_mask_norm();
    VecCtx v;
    v.gm = gm;
    v.gPea = gPea;
    v.gPartBase = gPartBase;
    v.act = act;
    v.vRes = vRes;
    VecInitRanges(v, aicNum, vNodes, vEdges, gProjBase);
    VecInitUb(v);
    VecPreloadStage(v);
    VecEdgeLoopStage(v);
    VecReduceAndNodeStage(v);
}
#endif

}  // namespace ls82_d16_cube_detail

__aicore__ inline void ls82_d16_cube(
    __gm__ const float* node, __gm__ const int32_t* ei, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* be, __gm__ const float* wn, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo, __gm__ float* ws,
    int64_t vNodes, int64_t vEdges, int32_t act, int32_t vRes)
{
    const int32_t aicNum = static_cast<int32_t>(AscendC::GetBlockNum());
    __gm__ float* gProjBase = ws;
    __gm__ float* gPartBase = ws + static_cast<int64_t>(aicNum) * 2048LL;
    __gm__ float* gPea = eo;
    const ls82_common::GmArgs gm{node, ei, ea, we, be, wn, bn, no, eo};
#ifdef __DAV_C220_CUBE__
    ls82_d16_cube_detail::CubeRun(gm, aicNum, vNodes, vEdges, gProjBase, gPea);
#endif
#ifdef __DAV_C220_VEC__
    ls82_d16_cube_detail::VecRun(gm, aicNum, vNodes, vEdges, act, vRes, gProjBase, gPartBase, gPea);
#endif
}

#endif  // MESH_MP_D16_CUBE_H

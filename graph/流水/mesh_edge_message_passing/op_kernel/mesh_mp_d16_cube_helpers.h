/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D16_CUBE_HELPERS_H
#define MESH_MP_D16_CUBE_HELPERS_H

#include "mesh_mp_d64_fused.h"
#include "mesh_mp_ls82_common.h"

namespace ls82_d16_cube_detail {

static __aicore__ inline int64_t CalcEaBound(int64_t vEdges, int32_t idx, int32_t aicNum, bool alignBound)
{
    const int64_t q = ls82_common::SafeDiv64(vEdges * static_cast<int64_t>(idx), static_cast<int64_t>(aicNum));
    return alignBound ? (q & ~7LL) : q;
}

#ifdef __DAV_C220_CUBE__
struct CubeCtx {
    ls82_common::GmArgs gm;
    __gm__ float* gPea;
    __gm__ float* mySlot;
    int64_t eaBeg;
    int64_t myEa;
    int32_t nRows;
    int32_t n16;
    uint16_t mmN;
    __cbuf__ float* sWe0;
    __cbuf__ float* sWe1;
    __cbuf__ float* sWe2;
    __cbuf__ float* sWn0;
    __cbuf__ float* l1Node;
    __cbuf__ float* l1Ea[2];
    __ca__ float* l0ANode;
    __ca__ float* l0AEa[2];
    __cb__ float* l0BWe0;
    __cb__ float* l0BWe1;
    __cb__ float* l0BWe2;
    __cb__ float* l0BWn0;
    __cc__ float* l0CPsrc;
    __cc__ float* l0CPdst;
    __cc__ float* l0CPnod;
    __cc__ float* l0CPea[2];
};

static __aicore__ inline void CubeInitBuffers(CubeCtx& c)
{
    ls82_mm::ls82_c_init();
    c.sWe0 = reinterpret_cast<__cbuf__ float*>(0);
    c.sWe1 = reinterpret_cast<__cbuf__ float*>(1024);
    c.sWe2 = reinterpret_cast<__cbuf__ float*>(2048);
    c.sWn0 = reinterpret_cast<__cbuf__ float*>(3072);
    c.l1Node = reinterpret_cast<__cbuf__ float*>(4096);
    c.l1Ea[0] = reinterpret_cast<__cbuf__ float*>(8192);
    c.l1Ea[1] = reinterpret_cast<__cbuf__ float*>(24576);
    c.l0ANode = reinterpret_cast<__ca__ float*>(0);
    c.l0AEa[0] = reinterpret_cast<__ca__ float*>(4096);
    c.l0AEa[1] = reinterpret_cast<__ca__ float*>(20480);
    c.l0BWe0 = reinterpret_cast<__cb__ float*>(0);
    c.l0BWe1 = reinterpret_cast<__cb__ float*>(1024);
    c.l0BWe2 = reinterpret_cast<__cb__ float*>(2048);
    c.l0BWn0 = reinterpret_cast<__cb__ float*>(3072);
    c.l0CPsrc = reinterpret_cast<__cc__ float*>(0);
    c.l0CPdst = reinterpret_cast<__cc__ float*>(4096);
    c.l0CPnod = reinterpret_cast<__cc__ float*>(8192);
    c.l0CPea[0] = reinterpret_cast<__cc__ float*>(16384);
    c.l0CPea[1] = reinterpret_cast<__cc__ float*>(32768);
}

static __aicore__ inline void CubeNodeProjStage(const CubeCtx& c, int32_t m0)
{
    ls82_mm::ls82_c_nd2nz(c.sWe0, c.gm.we, 16, 16);
    ls82_mm::ls82_c_nd2nz(c.sWe1, c.gm.we + 256, 16, 16);
    ls82_mm::ls82_c_nd2nz(c.sWe2, c.gm.we + 512, 16, 16);
    ls82_mm::ls82_c_nd2nz(c.sWn0, c.gm.wn, 16, 16);
    ls82_mm::ls82_c_nd2nz(c.l1Node, c.gm.node, c.nRows, 16);
    m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    if (m0 > 0) {
        ls82_mm::ls82_c_nd2nz(c.l1Ea[0], c.gm.ea + c.eaBeg * 16, m0, 16);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    }

    m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
    ls82_mm::ls82_c_w2l0b(c.l0BWe0, c.sWe0, 16, 16);
    ls82_mm::ls82_c_w2l0b(c.l0BWe1, c.sWe1, 16, 16);
    ls82_mm::ls82_c_w2l0b(c.l0BWe2, c.sWe2, 16, 16);
    ls82_mm::ls82_c_w2l0b(c.l0BWn0, c.sWn0, 16, 16);
    m82_vu::lca<false, inc>(static_cast<uint8_t>((c.n16 >> 4) * 2), 1, 0, 0, 0, c.l1Node, c.l0ANode);
    m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);

    m82_vu::mm<true, false, true>(c.mmN, 16, 16, 0, c.l0ANode, c.l0BWe0, c.l0CPsrc);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID0);
    m82_vu::mm<true, false, true>(c.mmN, 16, 16, 0, c.l0ANode, c.l0BWe1, c.l0CPdst);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID1);
    m82_vu::mm<true, false, true>(c.mmN, 16, 16, 0, c.l0ANode, c.l0BWn0, c.l0CPnod);
    m82_vu::sf<PIPE_M, PIPE_FIX>(EVENT_ID2);
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID0);
    copy_matrix_cc_to_gm(c.mySlot, c.l0CPsrc, 0, 16, static_cast<uint16_t>(c.nRows),
                         16, static_cast<uint16_t>(c.n16), 0, QuantMode_t::NoQuant, 0, false, true);
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID1);
    copy_matrix_cc_to_gm(c.mySlot + c.nRows * 16, c.l0CPdst, 0, 16, static_cast<uint16_t>(c.nRows),
                         16, static_cast<uint16_t>(c.n16), 0, QuantMode_t::NoQuant, 0, false, true);
    m82_vu::wf<PIPE_M, PIPE_FIX>(EVENT_ID2);
    copy_matrix_cc_to_gm(c.mySlot + c.nRows * 32, c.l0CPnod, 0, 16, static_cast<uint16_t>(c.nRows),
                         16, static_cast<uint16_t>(c.n16), 0, QuantMode_t::NoQuant, 0, false, true);
    m82_vu::xs<0x2, PIPE_FIX>(1);
}

static __aicore__ inline void CubeEaTileStep(const CubeCtx& c, int32_t t, int32_t nTiles)
{
    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};
    const int32_t cur = t & 1;
    const int32_t nxt = cur ^ 1;
    const int64_t lo = static_cast<int64_t>(t) << 7;
    const int32_t m = static_cast<int32_t>((c.myEa - lo < 128) ? (c.myEa - lo) : 128);
    const int32_t m16 = (m + 15) & ~15;
    if (t + 1 < nTiles) {
        if (t >= 1) {
            m82_vu::wf<PIPE_MTE1, PIPE_MTE2>(ev[nxt]);
        }
        const int64_t lon = lo + 128;
        const int32_t mn = static_cast<int32_t>((c.myEa - lon < 128) ? (c.myEa - lon) : 128);
        ls82_mm::ls82_c_nd2nz(c.l1Ea[nxt], c.gm.ea + (c.eaBeg + lon) * 16, mn, 16);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(ev[nxt]);
    }
    if (t > 0) {
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(ev[cur]);
    }
    if (t >= 2) {
        m82_vu::wf<PIPE_M, PIPE_MTE1>(ev[cur]);
    }
    m82_vu::lca<false, inc>(static_cast<uint8_t>((m16 >> 4) * 2), 1, 0, 0, 0, c.l1Ea[cur], c.l0AEa[cur]);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_MTE1, PIPE_MTE2>(ev[cur]);
    }
    m82_vu::sy<PIPE_MTE1, PIPE_M>(ev[cur]);
    if (t >= 2) {
        m82_vu::wf<PIPE_FIX, PIPE_M>(ev[cur]);
    }
    m82_vu::mm<true, false, true>(static_cast<uint16_t>((m == 1) ? 2 : m), 16, 16, 0,
                                  c.l0AEa[cur], c.l0BWe2, c.l0CPea[cur]);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_M, PIPE_MTE1>(ev[cur]);
    }
    m82_vu::sy<PIPE_M, PIPE_FIX>(ev[cur]);
    copy_matrix_cc_to_gm(c.gPea + (c.eaBeg + lo) * 16, c.l0CPea[cur], 0, 16, static_cast<uint16_t>(m),
                         16, static_cast<uint16_t>(m16), 0, QuantMode_t::NoQuant, 0, false, true);
    if (t + 2 < nTiles) {
        m82_vu::sf<PIPE_FIX, PIPE_M>(ev[cur]);
    }
}

static __aicore__ inline void CubeRun(const ls82_common::GmArgs& gm, int32_t aicNum,
                                      int64_t vNodes, int64_t vEdges, __gm__ float* gProjBase, __gm__ float* gPea)
{
    CubeCtx c;
    c.gm = gm;
    c.gPea = gPea;
    const int32_t aicId = static_cast<int32_t>(AscendC::GetBlockIdx());
    c.eaBeg = CalcEaBound(vEdges, aicId, aicNum, vEdges >= 64 && aicId > 0);
    const int64_t eaEnd = CalcEaBound(vEdges, aicId + 1, aicNum, vEdges >= 64 && aicId + 1 < aicNum);
    c.myEa = eaEnd - c.eaBeg;
    c.nRows = static_cast<int32_t>(vNodes);
    c.n16 = (c.nRows + 15) & ~15;
    c.mmN = static_cast<uint16_t>((c.nRows == 1) ? 2 : c.nRows);
    c.mySlot = gProjBase + static_cast<int64_t>(aicId) * 2048LL;

    CubeInitBuffers(c);
    const bool singleShotEa = (c.myEa > 0 && c.myEa <= 256);
    const int32_t m0 = singleShotEa
        ? static_cast<int32_t>(c.myEa)
        : static_cast<int32_t>((c.myEa < 128) ? c.myEa : 128);
    CubeNodeProjStage(c, m0);

    if (m0 > 0) {
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    }
    if (singleShotEa) {
        const int32_t m016 = (m0 + 15) & ~15;
        m82_vu::lca<false, inc>(static_cast<uint8_t>((m016 >> 4) * 2), 1, 0, 0, 0, c.l1Ea[0], c.l0AEa[0]);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        m82_vu::mm<true, false, true>(static_cast<uint16_t>((m0 == 1) ? 2 : m0), 16, 16, 0,
                                      c.l0AEa[0], c.l0BWe2, c.l0CPea[0]);
        m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID0);
        copy_matrix_cc_to_gm(c.gPea + c.eaBeg * 16, c.l0CPea[0], 0, 16, static_cast<uint16_t>(m0),
                             16, static_cast<uint16_t>(m016), 0, QuantMode_t::NoQuant, 0, false, true);
    } else if (c.myEa > 0) {
        const int32_t nTiles = static_cast<int32_t>((c.myEa + 127) >> 7);
        for (int32_t t = 0; t < nTiles; ++t) {
            CubeEaTileStep(c, t, nTiles);
        }
    }
    m82_vu::xs<0x2, PIPE_FIX>(4);
    m82_vu::apb<PIPE_ALL>();
}
#endif

#ifdef __DAV_C220_VEC__
struct VecCtx {
    ls82_common::GmArgs gm;
    __gm__ float* gPea;
    __gm__ float* gPartBase;
    __gm__ float* mySlot;
    int32_t vWid;
    int32_t aivNum;
    int32_t nRows;
    int32_t eRows;
    int32_t n16;
    int32_t act;
    int32_t vRes;
    bool useTransPagg;
    int32_t perOwn;
    int32_t owners;
    int32_t nLo;
    int32_t cntN;
    int32_t eLo;
    int32_t cntE;
    int32_t kBankStr;
    __ubuf__ int32_t* ubSrc;
    __ubuf__ int32_t* ubDst;
    __ubuf__ uint32_t* ubSrcB;
    __ubuf__ uint32_t* ubDstB;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* ubWn1;
    __ubuf__ float* ubRnode;
    __ubuf__ float* ubPAll;
    __ubuf__ float* uPs;
    __ubuf__ float* uPd;
    __ubuf__ float* ubPnod;
    __ubuf__ float* ubMyPnod;
    __ubuf__ float* ubAgg8;
    __ubuf__ float* ubEo[2];
    __ubuf__ float* ubAllP;
    __ubuf__ float* uTa;
    __ubuf__ float* uTb;
    __ubuf__ float* ubBx0;
    __ubuf__ float* uAc;
};

static __aicore__ inline void VecInitUb(VecCtx& v)
{
    v.ubSrc = ls82_core::ls82_ubp<int32_t>(0);
    v.ubDst = ls82_core::ls82_ubp<int32_t>(512);
    v.ubSrcB = ls82_core::ls82_ubp<uint32_t>(1024);
    v.ubDstB = ls82_core::ls82_ubp<uint32_t>(1536);
    v.uBe = ls82_core::ls82_ubp<float>(2048);
    v.uBn = ls82_core::ls82_ubp<float>(2112);
    v.ubWn1 = ls82_core::ls82_ubp<float>(2176);
    v.ubRnode = ls82_core::ls82_ubp<float>(2432);
    v.ubPAll = ls82_core::ls82_ubp<float>(3072);
    v.uPs = v.ubPAll;
    v.uPd = v.ubPAll + v.n16;
    v.ubPnod = v.ubPAll + (v.n16 << 1);
    v.ubMyPnod = v.ubPnod + v.nLo * 16;
    v.ubAgg8 = ls82_core::ls82_ubp<float>(5248);
    v.ubEo[0] = ls82_core::ls82_ubp<float>(9344);
    v.ubEo[1] = ls82_core::ls82_ubp<float>(11392);
    v.ubAllP = ls82_core::ls82_ubp<float>(9344);
    v.uTa = ls82_core::ls82_ubp<float>(13440);
    v.uTb = ls82_core::ls82_ubp<float>(15488);
    v.ubBx0 = ls82_core::ls82_ubp<float>(17536);
    v.uAc = ls82_core::ls82_ubp<float>(25728);
}

static __aicore__ inline void VecShiftAndPadIdx(const VecCtx& v, int32_t cnt, event_t ev)
{
    const uint8_t rSh = static_cast<uint8_t>((cnt + 63) >> 6);
    m82_vu::vmk(~0ULL, ~0ULL);
    vshl(v.ubSrcB, reinterpret_cast<__ubuf__ uint32_t*>(v.ubSrc), 6u, rSh, 1, 1, 8, 8);
    vshl(v.ubDstB, reinterpret_cast<__ubuf__ uint32_t*>(v.ubDst), 6u, rSh, 1, 1, 8, 8);
    m82_vu::bv();
    const int32_t mp8 = (cnt + 7) & ~7;
    if (mp8 > cnt) {
        m82_vu::sy<PIPE_V, PIPE_S>(ev);
        for (int32_t p = cnt; p < mp8; ++p) {
            v.ubSrcB[p] = 0U;
            v.ubDstB[p] = 0U;
        }
        m82_vu::sy<PIPE_S, PIPE_V>(ev);
    }
}

static __aicore__ inline void VecScatter8Bank(const VecCtx& v, __ubuf__ float* curEo, int32_t lo, int32_t m)
{
    ls82_core::ls82_lmask(16);
    __ubuf__ float* banks[8];
    for (int32_t b = 0; b < 8; ++b) {
        banks[b] = v.ubAgg8 + b * v.kBankStr;
    }
    int32_t j = 0;
    for (; j + 7 < m; j += 8) {
        __ubuf__ float* eb = curEo + (j << 4);
#pragma unroll
        for (int32_t b = 0; b < 8; ++b) {
            const int32_t dOff = v.ubDst[lo + j + b] << 4;
            m82_vu::a3(1, 1, 1, 1, 2, 2, 2, banks[b] + dOff, eb + (b << 4), banks[b] + dOff);
        }
        m82_vu::bv();
    }
    if (j < m) {
        for (int32_t tb = 0; j + tb < m; ++tb) {
            __ubuf__ float* bt = banks[tb] + (v.ubDst[lo + j + tb] << 4);
            m82_vu::a3(1, 1, 1, 1, 2, 2, 2, bt, curEo + ((j + tb) << 4), bt);
        }
        m82_vu::bv();
    }
    m82_vu::vmk(~0ULL, ~0ULL);
}
#endif

}  // namespace ls82_d16_cube_detail

#endif  // MESH_MP_D16_CUBE_HELPERS_H

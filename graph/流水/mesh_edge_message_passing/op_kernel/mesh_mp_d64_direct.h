/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D64_DIRECT_H
#define MESH_MP_D64_DIRECT_H

#include "mesh_mp_d64_fused.h"
#include "mesh_mp_ls82_common.h"

namespace ls82_d64_direct_detail {

#ifdef __DAV_C220_CUBE__
struct CubeCtx {
    ls82_common::GmArgs gm;
    int32_t vEdges;
    int32_t eLo;
    int32_t eLen;
    int32_t nLo;
    int32_t nLen;
    uint16_t ePad;
    uint16_t eMadM;
    uint16_t nPad;
    uint16_t nMadM;
    __cbuf__ float* sAs;
    __cbuf__ float* sAd;
    __cbuf__ float* sAe;
    __cbuf__ float* l1An;
    __cbuf__ float* l1Ag;
    __cbuf__ float* sWe0;
    __cbuf__ float* sWe1;
    __cbuf__ float* sWe2;
    __cbuf__ float* sWn0;
    __cbuf__ float* sWn1;
    __ca__ float* l0A0;
    __ca__ float* l0A1;
    __cb__ float* l0B0;
    __cb__ float* l0B1;
    __cc__ float* cCe;
    __cc__ float* l0Cn;
};

static __aicore__ inline void CubeInitBuffers(CubeCtx& c)
{
    AscendC::SetHF32Mode(false);
    set_nd_para(0x1);
    set_l3d_rpt(1ULL << 16);
    set_padding(0);
    c.sAs = reinterpret_cast<__cbuf__ float*>(0);
    c.sAd = reinterpret_cast<__cbuf__ float*>(32768);
    c.sAe = reinterpret_cast<__cbuf__ float*>(65536);
    c.l1An = reinterpret_cast<__cbuf__ float*>(98304);
    c.l1Ag = reinterpret_cast<__cbuf__ float*>(114688);
    c.sWe0 = reinterpret_cast<__cbuf__ float*>(131072);
    c.sWe1 = reinterpret_cast<__cbuf__ float*>(147456);
    c.sWe2 = reinterpret_cast<__cbuf__ float*>(163840);
    c.sWn0 = reinterpret_cast<__cbuf__ float*>(180224);
    c.sWn1 = reinterpret_cast<__cbuf__ float*>(196608);
    c.l0A0 = reinterpret_cast<__ca__ float*>(0);
    c.l0A1 = reinterpret_cast<__ca__ float*>(32768);
    c.l0B0 = reinterpret_cast<__cb__ float*>(0);
    c.l0B1 = reinterpret_cast<__cb__ float*>(32768);
    c.cCe = reinterpret_cast<__cc__ float*>(0);
    c.l0Cn = reinterpret_cast<__cc__ float*>(32768);
}

static __aicore__ inline void CubeInitRange(CubeCtx& c, int32_t aicNum, int32_t nB16, int32_t eB16)
{
    const int32_t aicId = static_cast<int32_t>(AscendC::GetBlockIdx());
    c.eLo = ls82_common::SafeDiv32(eB16 * aicId, aicNum) << 4;
    const int32_t eHi = ls82_common::SafeDiv32(eB16 * (aicId + 1), aicNum) << 4;
    c.eLen = eHi - c.eLo;
    c.nLo = ls82_common::SafeDiv32(nB16 * aicId, aicNum) << 4;
    const int32_t nHi = ls82_common::SafeDiv32(nB16 * (aicId + 1), aicNum) << 4;
    c.nLen = nHi - c.nLo;
    c.ePad = static_cast<uint16_t>(c.eLen);
    c.eMadM = (c.ePad >= 48) ? c.ePad : static_cast<uint16_t>(48);
    c.nPad = static_cast<uint16_t>(c.nLen);
    c.nMadM = (c.nPad >= 48) ? c.nPad : static_cast<uint16_t>(48);
}

static __aicore__ inline void CubeEdgeStage(const CubeCtx& c)
{
    if (c.eLen > 0) {
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(c.gm.we), c.sWe0);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
        const int32_t hRows = (c.eLen <= 32) ? c.eLen : 32;
        ls82_mm::ls82_c_gathk(c.sAs, c.gm.node, c.gm.ei + c.eLo, 0, hRows, c.ePad);
        ls82_w64::Ls82Fuse24Cfg fa{
            c.cCe, c.sAs, c.sAd, c.sAe, c.sWe0, c.sWe1, c.sWe2, c.sWn0, c.sWn1, c.l1An,
            c.l0A0, c.l0A1, c.l0B0, c.l0B1, c.gm.node, c.gm.ei, c.gm.ea, c.gm.we, c.gm.wn,
            c.vEdges, c.eLo, c.eLen, c.nLo, c.nLen, c.ePad, c.eMadM, c.nPad
        };
        ls82_w64::ls82_d64_f24(fa);
        m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID2);
        copy_matrix_cc_to_gm(c.gm.eo + static_cast<int64_t>(c.eLo) * 64, c.cCe,
                             0, 64, c.ePad, 64, c.eMadM, 0, QuantMode_t::NoQuant, 0, false, true);
    } else if (c.nLen > 0) {
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(c.gm.wn), c.sWn0);
        m82_vu::ldc<PAD_NONE>(1, 512, 0, 0, 0, const_cast<__gm__ float*>(c.gm.wn + 4096), c.sWn1);
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            c.l1An, const_cast<__gm__ float*>(c.gm.node + static_cast<int64_t>(c.nLo) * 64),
            0, 1, c.nPad, 64, 0, 64, c.nPad, 1, 0);
        m82_vu::sf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
    }
    m82_vu::xs<0x2, PIPE_FIX>(12);
}

static __aicore__ inline void CubeNodeStage(const CubeCtx& c)
{
    if (c.nLen > 0) {
        m82_vu::wf<PIPE_MTE2, PIPE_MTE1>(EVENT_ID3);
        ls82_mm::ls82_c_ldka(c.l0A0, c.l1An, c.nPad, c.nMadM);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
        ls82_mm::ls82_c_exk1(c.l0Cn, c.l0A0, c.sWn0, c.l0B0, c.l0B1, c.nMadM, true, false);
        ls82_mm::ls82_c_exp1h(c.l0B0, c.sWn1);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID0);
        ls82_mm::ls82_c_exp1h(c.l0B1, c.sWn1 + 512);
        m82_vu::sf<PIPE_MTE1, PIPE_M>(EVENT_ID1);
    }
    m82_vu::xw(14);
    if (c.nLen > 0) {
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            c.l1Ag, c.gm.no + static_cast<int64_t>(c.nLo) * 64, 0, 1, c.nPad, 64, 0, 64, c.nPad, 1, 0);
        m82_vu::sy<PIPE_MTE2, PIPE_MTE1>(EVENT_ID2);
        ls82_mm::ls82_c_ldka(c.l0A1, c.l1Ag, c.nPad, c.nMadM);
        m82_vu::sy<PIPE_MTE1, PIPE_M>(EVENT_ID2);
        ls82_mm::ls82_c_exk1(c.l0Cn, c.l0A1, c.sWn1, c.l0B0, c.l0B1, c.nMadM, false, true);
        m82_vu::sy<PIPE_M, PIPE_FIX>(EVENT_ID2);
        copy_matrix_cc_to_gm(c.gm.no + static_cast<int64_t>(c.nLo) * 64, c.l0Cn,
                             0, 64, c.nPad, 64, c.nMadM, 0, QuantMode_t::NoQuant, 0, false, true);
    }
    m82_vu::xs<0x2, PIPE_FIX>(15);
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void CubeRun(const ls82_common::GmArgs& gm, int32_t aicNum,
                                      int32_t nB16, int32_t eB16, int32_t vEdges)
{
    CubeCtx c;
    c.gm = gm;
    c.vEdges = vEdges;
    CubeInitRange(c, aicNum, nB16, eB16);
    CubeInitBuffers(c);
    CubeEdgeStage(c);
    CubeNodeStage(c);
}
#endif

#ifdef __DAV_C220_VEC__
struct VecCtx {
    ls82_common::GmArgs gm;
    int32_t vEdges;
    int32_t act;
    int32_t vRes;
    int32_t myEBeg;
    int32_t myECnt;
    int32_t myNBeg;
    int32_t myNCnt;
    int32_t myInCnt;
    int32_t* sInE;
    int32_t* sInL;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* ubNodeMy;
    __ubuf__ float* uAg;
    __ubuf__ float* ubEo0;
    __ubuf__ float* ubEo1;
    __ubuf__ float* ubBuf[2];
    __ubuf__ float* ubActA;
    __ubuf__ float* ubActB;
    __ubuf__ int32_t* ubEiDst;
    __ubuf__ float* ubDstF;
    __ubuf__ uint64_t* ubMGe;
    __ubuf__ uint64_t* ubMLt;
    __ubuf__ int32_t* ubMyInE;
    __ubuf__ int32_t* ubMyInL;
};

static __aicore__ inline void VecInitUb(VecCtx& v)
{
    v.uBe = ls82_core::ls82_ubp<float>(0);
    v.uBn = ls82_core::ls82_ubp<float>(64);
    v.ubNodeMy = ls82_core::ls82_ubp<float>(128);
    v.uAg = ls82_core::ls82_ubp<float>(2176);
    v.ubEo0 = ls82_core::ls82_ubp<float>(4224);
    v.ubEo1 = ls82_core::ls82_ubp<float>(6272);
    v.ubBuf[0] = ls82_core::ls82_ubp<float>(8320);
    v.ubBuf[1] = ls82_core::ls82_ubp<float>(9344);
    v.ubActA = ls82_core::ls82_ubp<float>(10368);
    v.ubActB = ls82_core::ls82_ubp<float>(14464);
    v.ubEiDst = ls82_core::ls82_ubp<int32_t>(18560);
    v.ubDstF = ls82_core::ls82_ubp<float>(20608);
    v.ubMGe = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(22656));
    v.ubMLt = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(22720));
    v.ubMyInE = ls82_core::ls82_ubp<int32_t>(22784);
    v.ubMyInL = ls82_core::ls82_ubp<int32_t>(24832);
}

static __aicore__ inline void VecInitRange(VecCtx& v, int32_t aicNum, int32_t nB16, int32_t eB16)
{
    const int32_t vWid = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t aicId = vWid >> 1;
    const int32_t vSub = vWid & 1;
    const int32_t eBegA = ls82_common::SafeDiv32(eB16 * aicId, aicNum) << 4;
    const int32_t eEndA = ls82_common::SafeDiv32(eB16 * (aicId + 1), aicNum) << 4;
    const int32_t eLenA = eEndA - eBegA;
    const int32_t eHalf = eLenA >> 1;
    v.myEBeg = (vSub == 0) ? eBegA : (eBegA + eHalf);
    v.myECnt = (vSub == 0) ? eHalf : (eLenA - eHalf);

    const int32_t nBegA = ls82_common::SafeDiv32(nB16 * aicId, aicNum) << 4;
    const int32_t nEndA = ls82_common::SafeDiv32(nB16 * (aicId + 1), aicNum) << 4;
    const int32_t nLenA = nEndA - nBegA;
    const int32_t nHalf = nLenA >> 1;
    v.myNBeg = (vSub == 0) ? nBegA : (nBegA + nHalf);
    v.myNCnt = (vSub == 0) ? nHalf : (nLenA - nHalf);
}

static __aicore__ inline void VecDecodeMaskWord(VecCtx& v, int32_t w)
{
    uint64_t m = v.ubMGe[w] & v.ubMLt[w];
    const int32_t base = w << 6;
    while (m != 0ULL) {
        const int32_t e = base + ls82_core::ls82_tz64(m);
        m &= (m - 1ULL);
        if (e < v.vEdges) {
            const int32_t lu = v.ubEiDst[e] - v.myNBeg;
            if (v.myInCnt < 256) {
                v.sInE[v.myInCnt] = e;
                v.sInL[v.myInCnt] = lu;
            } else {
                v.ubMyInE[v.myInCnt] = e;
                v.ubMyInL[v.myInCnt] = lu;
            }
            v.myInCnt++;
        }
    }
}

static __aicore__ inline void VecPreloadAndFilter(VecCtx& v)
{
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
    if (v.myNCnt > 0 && v.vRes != 0) {
        m82_vu::ld(1, static_cast<uint16_t>(v.myNCnt * 8), 0, 0, 0,
                   const_cast<__gm__ float*>(v.gm.node + static_cast<int64_t>(v.myNBeg) * 64), v.ubNodeMy);
    }
    ls82_core::ls82_gm2ub_lin(v.ubEiDst, v.gm.ei + v.vEdges, v.vEdges);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    if (v.myNCnt > 0) {
        ls82_core::ls82_zfill(v.uAg, v.myNCnt * 64);
        m82_vu::bv();
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    v.myInCnt = 0;
    if (v.myNCnt > 0) {
        const int32_t eWords = (v.vEdges + 63) >> 6;
        ls82_common::CmpDstRange(v.ubDstF, v.ubEiDst, v.ubMGe, v.ubMLt,
                                 v.myNBeg, v.myNBeg + v.myNCnt, static_cast<uint8_t>(eWords));
        m82_vu::sf<PIPE_V, PIPE_S>(EVENT_ID0);
        m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
        m82_vu::wf<PIPE_V, PIPE_S>(EVENT_ID0);
        for (int32_t w = 0; w < eWords; ++w) {
            VecDecodeMaskWord(v, w);
        }
    } else {
        m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID0);
    }
}

static __aicore__ inline void VecEdgeActStore(const VecCtx& v, __ubuf__ float* buf,
                                              int32_t eOff, int32_t cnt, event_t ev)
{
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::a3b(static_cast<uint8_t>(cnt), 1, 1, 1, 8, 8, 0, buf, v.uBe, buf);
    if (v.act == 0) {
        m82_vu::rlb(static_cast<uint8_t>(cnt), 1, 1, 8, 8, buf, buf);
    } else {
        ls82_core::ls82_vact_f32(buf, v.ubActA, v.ubActB, cnt * 64, v.act, 1024);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(ev);
    m82_vu::st(1, static_cast<uint16_t>(cnt * 8), 0, 0, 0, buf,
               v.gm.eo + static_cast<int64_t>(eOff) * 64);
}

static __aicore__ inline void VecEdgePostStage(const VecCtx& v)
{
    m82_vu::xw(12);
    if (v.myECnt > 16 && v.myECnt <= 64) {
        const int32_t h0 = v.myECnt >> 1;
        const int32_t h1 = v.myECnt - h0;
        m82_vu::ld(1, static_cast<uint16_t>(h0 * 8), 0, 0, 0,
                   v.gm.eo + static_cast<int64_t>(v.myEBeg) * 64, v.ubEo0);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        m82_vu::ld(1, static_cast<uint16_t>(h1 * 8), 0, 0, 0,
                   v.gm.eo + static_cast<int64_t>(v.myEBeg + h0) * 64, v.ubEo1);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
        m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        VecEdgeActStore(v, v.ubEo0, v.myEBeg, h0, EVENT_ID0);
        m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID1);
        VecEdgeActStore(v, v.ubEo1, v.myEBeg + h0, h1, EVENT_ID1);
    } else if (v.myECnt > 0) {
        m82_vu::ld(1, static_cast<uint16_t>(v.myECnt * 8), 0, 0, 0,
                   v.gm.eo + static_cast<int64_t>(v.myEBeg) * 64, v.ubEo0);
        m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID1);
        VecEdgeActStore(v, v.ubEo0, v.myEBeg, v.myECnt, EVENT_ID1);
    }
    m82_vu::xs<0x0, PIPE_MTE3>(13);
    m82_vu::xw(13);
}

static __aicore__ inline void VecLoadEdgeChunk(const VecCtx& v, __ubuf__ float* dst,
                                               int32_t off, int32_t cnt, event_t ev)
{
    for (int32_t i = 0; i < cnt; ++i) {
        const int32_t idx = off + i;
        const int32_t e = (idx < 256) ? v.sInE[idx] : v.ubMyInE[idx];
        m82_vu::ld(1, 8, 0, 0, 0, v.gm.eo + static_cast<int64_t>(e) * 64, dst + i * 64);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(ev);
}

static __aicore__ inline void VecAccumEdgeChunk(const VecCtx& v, __ubuf__ float* src, int32_t off, int32_t cnt)
{
    m82_vu::vmk(~0ULL, ~0ULL);
    uint32_t seen = 0U;
    for (int32_t i = 0; i < cnt; ++i) {
        const int32_t idx = off + i;
        const int32_t lu = (idx < 256) ? v.sInL[idx] : v.ubMyInL[idx];
        const uint32_t bit = 1U << lu;
        if ((seen & bit) != 0U) {
            m82_vu::bv();
            seen = 0U;
        }
        seen |= bit;
        m82_vu::a3(1, 1, 1, 1, 8, 8, 8, v.uAg + lu * 64, src + i * 64, v.uAg + lu * 64);
    }
    m82_vu::bv();
}

static __aicore__ inline void VecGatherAggStage(const VecCtx& v)
{
    if (v.myInCnt > 0) {
        const int32_t nCh = (v.myInCnt + 15) >> 4;
        const event_t chEv[2] = {EVENT_ID2, EVENT_ID3};
        const int32_t c0 = (v.myInCnt < 16) ? v.myInCnt : 16;
        VecLoadEdgeChunk(v, v.ubBuf[0], 0, c0, chEv[0]);
        for (int32_t ch = 0; ch < nCh; ++ch) {
            const int32_t cs = ch & 1;
            const int32_t ns = cs ^ 1;
            const int32_t off = ch << 4;
            const int32_t cnt = (v.myInCnt - off < 16) ? (v.myInCnt - off) : 16;
            if (ch + 1 < nCh) {
                if (ch >= 1) {
                    m82_vu::wf<PIPE_V, PIPE_MTE2>(chEv[ns]);
                }
                const int32_t nOff = (ch + 1) << 4;
                const int32_t nCnt = (v.myInCnt - nOff < 16) ? (v.myInCnt - nOff) : 16;
                VecLoadEdgeChunk(v, v.ubBuf[ns], nOff, nCnt, chEv[ns]);
            }
            m82_vu::wf<PIPE_MTE2, PIPE_V>(chEv[cs]);
            VecAccumEdgeChunk(v, v.ubBuf[cs], off, cnt);
            if (ch + 2 < nCh) {
                m82_vu::sf<PIPE_V, PIPE_MTE2>(chEv[cs]);
            }
        }
    }
    if (v.myNCnt > 0) {
        m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
        m82_vu::st(1, static_cast<uint16_t>(v.myNCnt * 8), 0, 0, 0, v.uAg,
                   v.gm.no + static_cast<int64_t>(v.myNBeg) * 64);
    }
    m82_vu::xs<0x2, PIPE_MTE3>(14);
    m82_vu::xw(15);
}

static __aicore__ inline void VecNodePostStage(const VecCtx& v)
{
    if (v.myNCnt > 0) {
        m82_vu::ld(1, static_cast<uint16_t>(v.myNCnt * 8), 0, 0, 0,
                   v.gm.no + static_cast<int64_t>(v.myNBeg) * 64, v.uAg);
        m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::a3b(static_cast<uint8_t>(v.myNCnt), 1, 1, 1, 8, 8, 0, v.uAg, v.uBn, v.uAg);
        if (v.act == 0) {
            m82_vu::rlb(static_cast<uint8_t>(v.myNCnt), 1, 1, 8, 8, v.uAg, v.uAg);
        } else {
            ls82_core::ls82_vact_f32(v.uAg, v.ubActA, v.ubActB, v.myNCnt * 64, v.act, 1024);
        }
        if (v.vRes != 0) {
            m82_vu::a3b(static_cast<uint8_t>(v.myNCnt), 1, 1, 1, 8, 8, 8, v.uAg, v.ubNodeMy, v.uAg);
        }
        m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
        m82_vu::st(1, static_cast<uint16_t>(v.myNCnt * 8), 0, 0, 0, v.uAg,
                   v.gm.no + static_cast<int64_t>(v.myNBeg) * 64);
    }
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void VecRun(const ls82_common::GmArgs& gm, int32_t aicNum,
                                     int32_t nB16, int32_t eB16, int32_t vEdges, int32_t act, int32_t vRes)
{
    set_mask_norm();
    int32_t sInE[256];
    int32_t sInL[256];
    VecCtx v;
    v.gm = gm;
    v.vEdges = vEdges;
    v.act = act;
    v.vRes = vRes;
    v.sInE = sInE;
    v.sInL = sInL;
    VecInitRange(v, aicNum, nB16, eB16);
    VecInitUb(v);
    VecPreloadAndFilter(v);
    VecEdgePostStage(v);
    VecGatherAggStage(v);
    VecNodePostStage(v);
}
#endif

}  // namespace ls82_d64_direct_detail

__aicore__ inline void ls82_d64_direct(
    __gm__ const float* node, __gm__ const int32_t* ei, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* be, __gm__ const float* wn, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo,
    int32_t vNodes, int32_t vEdges, int32_t act, int32_t vRes)
{
    const int32_t aicNum = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t nB16 = vNodes >> 4;
    const int32_t eB16 = vEdges >> 4;
    const ls82_common::GmArgs gm{node, ei, ea, we, be, wn, bn, no, eo};
#ifdef __DAV_C220_CUBE__
    ls82_d64_direct_detail::CubeRun(gm, aicNum, nB16, eB16, vEdges);
#endif
#ifdef __DAV_C220_VEC__
    ls82_d64_direct_detail::VecRun(gm, aicNum, nB16, eB16, vEdges, act, vRes);
#endif
}

#endif  // MESH_MP_D64_DIRECT_H

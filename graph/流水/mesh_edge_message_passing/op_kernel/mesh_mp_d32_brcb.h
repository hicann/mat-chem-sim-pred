/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D32_BRCB_H
#define MESH_MP_D32_BRCB_H

#include "mesh_mp_ls82_common.h"

namespace ls82_d32_brcb_detail {

#ifdef __DAV_C220_VEC__
struct D32BrcbCtx {
    ls82_common::GmArgs gm;
    ls82_common::NodeRangeCfg cfg;
    int32_t dstOff;
    int32_t mCnt;
    int32_t* inEid;
    int32_t* inSrc;
    int32_t* inLoc;
    __ubuf__ int32_t* uIdx;
    __ubuf__ float* ubDstF;
    __ubuf__ uint64_t* ubM0;
    __ubuf__ uint64_t* ubM1;
    __ubuf__ float* uBe;
    __ubuf__ float* uBn;
    __ubuf__ float* uPd;
    __ubuf__ float* uPn;
    __ubuf__ float* ubAgg0;
    __ubuf__ float* ubAgg1;
    __ubuf__ float* ubNo;
    __ubuf__ float* uEo;
    __ubuf__ float* uTa;
    __ubuf__ float* uTb;
    __ubuf__ float* uWe;
    __ubuf__ float* uWn;
    __ubuf__ float* uNd;
    __ubuf__ float* ubEaBuf;
    __ubuf__ float* uBr;
    __ubuf__ float* uAc;
    __ubuf__ float* ubWp;
};

static __aicore__ inline void InitUb(D32BrcbCtx& v)
{
    v.uIdx = ls82_core::ls82_ubp<int32_t>(0);
    v.ubDstF = ls82_core::ls82_ubp<float>(512);
    v.ubM0 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(768));
    v.ubM1 = reinterpret_cast<__ubuf__ uint64_t*>(ls82_core::ls82_ubp<float>(800));
    v.uBe = ls82_core::ls82_ubp<float>(832);
    v.uBn = ls82_core::ls82_ubp<float>(864);
    v.uPd = ls82_core::ls82_ubp<float>(896);
    v.uPn = ls82_core::ls82_ubp<float>(1408);
    v.ubAgg0 = ls82_core::ls82_ubp<float>(1920);
    v.ubAgg1 = ls82_core::ls82_ubp<float>(2432);
    v.ubNo = ls82_core::ls82_ubp<float>(2944);
    v.uEo = ls82_core::ls82_ubp<float>(3456);
    v.uTa = ls82_core::ls82_ubp<float>(5504);
    v.uTb = ls82_core::ls82_ubp<float>(6528);
    v.uWe = ls82_core::ls82_ubp<float>(7552);
    v.uWn = ls82_core::ls82_ubp<float>(10624);
    v.uNd = ls82_core::ls82_ubp<float>(12672);
    v.ubEaBuf = ls82_core::ls82_ubp<float>(14720);
    v.uBr = ls82_core::ls82_ubp<float>(23040);
    v.uAc = ls82_core::ls82_ubp<float>(31232);
    v.ubWp = v.uAc + 4096;
}

static __aicore__ inline void PreloadInputs(D32BrcbCtx& v)
{
    const bool eAl8 = ((v.cfg.vEdges & 7) == 0);
    v.dstOff = eAl8 ? v.cfg.vEdges : 256;
    if (v.cfg.vEdges > 0) {
        if (eAl8) {
            ls82_core::ls82_gm2ub_lin(v.uIdx, v.gm.ei, 2 * v.cfg.vEdges);
        } else {
            ls82_core::ls82_gm2ub_lin(v.uIdx, v.gm.ei, v.cfg.vEdges);
            copy_gm_to_ubuf_align_b32(v.uIdx + 256, const_cast<__gm__ int32_t*>(v.gm.ei + v.cfg.vEdges),
                                      0, 1, static_cast<uint32_t>(v.cfg.vEdges * 4), 0, 0, 0, 0);
        }
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    m82_vu::sf<PIPE_MTE2, PIPE_S>(EVENT_ID3);

    m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we + 1024), v.uWe + 1024);
    m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn), v.uWn);
    m82_vu::ld(1, static_cast<uint16_t>(v.cfg.cntN * 4), 0, 0, 0,
               const_cast<__gm__ float*>(v.gm.node + v.cfg.nLo * 32), v.ubNo);
    m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.be), v.uBe);
    m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.bn), v.uBn);
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    if (v.cfg.vEdges > 0) {
        m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we), v.uWe);
        m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.we + 2048), v.uWe + 2048);
        m82_vu::ld(1, 128, 0, 0, 0, const_cast<__gm__ float*>(v.gm.wn + 1024), v.uWn + 1024);
        m82_vu::ld(1, static_cast<uint16_t>(v.cfg.vNodes * 4), 0, 0, 0,
                   const_cast<__gm__ float*>(v.gm.node), v.uNd);
    }
    ls82_core::ls82_zfill(v.ubAgg0, v.cfg.cntN * 32);
    ls82_core::ls82_zfill(v.ubAgg1, v.cfg.cntN * 32);
    m82_vu::bv();
}

static __aicore__ inline void BuildDstMask(const D32BrcbCtx& v)
{
    __ubuf__ const int32_t* eiDst = v.uIdx + v.dstOff;
    if (v.cfg.vEdges > 16) {
        const uint8_t eRep = static_cast<uint8_t>((v.cfg.vEdges + 63) >> 6);
        m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
        ls82_common::CmpDstRange(v.ubDstF, eiDst, v.ubM0, v.ubM1, v.cfg.nLo, v.cfg.nHi, eRep);
        m82_vu::sf<PIPE_V, PIPE_S>(EVENT_ID3);
    } else {
        m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    }
}

static __aicore__ inline void ProjNodeTile(const D32BrcbCtx& v, int32_t r0, int32_t rm)
{
    __ubuf__ float* wpWe1 = v.uWe + 1024;
    __ubuf__ float* wpWn0 = v.uWn;
    ls82_core::ls82_bpack(v.uBr, v.ubNo + r0 * 32, rm, 32);
    const uint8_t mRep = static_cast<uint8_t>(rm);
    const int32_t stride = rm * 32;
    __ubuf__ float* a[8];
    __ubuf__ float* b[8];
    for (int32_t s = 0; s < 8; ++s) {
        a[s] = v.uAc + s * stride;
        b[s] = v.ubWp + s * stride;
    }
    ls82_core::ls82_lmask(32);
#pragma unroll
    for (int32_t s = 0; s < 8; ++s) {
        m82_vu::m3(mRep, 1, 0, 1, 4, 32, 0, v.uBr + s * 8, wpWe1 + s * 32, a[s]);
        m82_vu::m3(mRep, 1, 0, 1, 4, 32, 0, v.uBr + s * 8, wpWn0 + s * 32, b[s]);
    }
    m82_vu::bv();
    for (int32_t k = 8; k < 32; k += 8) {
#pragma unroll
        for (int32_t s = 0; s < 8; ++s) {
            m82_vu::f3(mRep, 1, 0, 1, 4, 32, 0, v.uBr + (k + s) * 8, wpWe1 + (k + s) * 32, a[s]);
            m82_vu::f3(mRep, 1, 0, 1, 4, 32, 0, v.uBr + (k + s) * 8, wpWn0 + (k + s) * 32, b[s]);
        }
        m82_vu::bv();
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    ls82_core::ls82_vadd_lin(a[0], a[0], a[4], stride << 2);
    ls82_core::ls82_vadd_lin(b[0], b[0], b[4], stride << 2);
    m82_vu::bv();
    ls82_core::ls82_vadd_lin(a[0], a[0], a[2], stride << 1);
    ls82_core::ls82_vadd_lin(b[0], b[0], b[2], stride << 1);
    m82_vu::bv();
    ls82_core::ls82_vadd_lin(v.uPd + r0 * 32, a[0], a[1], stride);
    ls82_core::ls82_vadd_lin(v.uPn + r0 * 32, b[0], b[1], stride);
    m82_vu::bv();
    ls82_core::ls82_lmask(32);
    m82_vu::a3(mRep, 1, 1, 1, 4, 4, 0, v.uPd + r0 * 32, v.uBe, v.uPd + r0 * 32);
    m82_vu::a3b(mRep, 1, 1, 1, 4, 4, 0, v.uPn + r0 * 32, v.uBn, v.uPn + r0 * 32);
    m82_vu::vmk(~0ULL, ~0ULL);
}

static __aicore__ inline void DecodeWordD32(D32BrcbCtx& v, int32_t w,
                                            __ubuf__ const int32_t* eiSrc, __ubuf__ const int32_t* eiDst)
{
    uint64_t mask = ls82_common::MaskWord(v.ubM0, v.ubM1, w, v.cfg.vEdges);
    const int32_t base = w << 6;
    while (mask != 0ULL) {
        const int32_t e = base + ls82_core::ls82_tz64(mask);
        mask &= (mask - 1ULL);
        v.inEid[v.mCnt] = e;
        v.inSrc[v.mCnt] = eiSrc[e];
        v.inLoc[v.mCnt] = eiDst[e] - v.cfg.nLo;
        m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.ea + static_cast<int64_t>(e) * 32),
                   v.ubEaBuf + v.mCnt * 32);
        v.mCnt++;
    }
}

static __aicore__ inline void FilterInEdges(D32BrcbCtx& v)
{
    __ubuf__ const int32_t* eiSrc = v.uIdx;
    __ubuf__ const int32_t* eiDst = v.uIdx + v.dstOff;
    v.mCnt = 0;
    if (v.cfg.vEdges <= 16) {
        m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID3);
        for (int32_t e = 0; e < v.cfg.vEdges; ++e) {
            const int32_t d = eiDst[e];
            if (d >= v.cfg.nLo && d < v.cfg.nHi) {
                v.inEid[v.mCnt] = e;
                v.inSrc[v.mCnt] = eiSrc[e];
                v.inLoc[v.mCnt] = d - v.cfg.nLo;
                m82_vu::ld(1, 4, 0, 0, 0, const_cast<__gm__ float*>(v.gm.ea + static_cast<int64_t>(e) * 32),
                           v.ubEaBuf + v.mCnt * 32);
                v.mCnt++;
            }
        }
    } else {
        m82_vu::wf<PIPE_MTE2, PIPE_S>(EVENT_ID3);
        m82_vu::wf<PIPE_V, PIPE_S>(EVENT_ID3);
        const int32_t nWords = (v.cfg.vEdges + 63) >> 6;
        for (int32_t w = 0; w < nWords; ++w) {
            DecodeWordD32(v, w, eiSrc, eiDst);
        }
    }
    if (v.mCnt > 0) {
        m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID1);
    }
}

static __aicore__ inline void EdgeChunkLoop(const D32BrcbCtx& v)
{
    __ubuf__ float* wpWe0 = v.uWe;
    __ubuf__ float* wpWe2 = v.uWe + 2048;
    for (int32_t c0 = 0; c0 < v.mCnt; c0 += 32) {
        const int32_t cc = (v.mCnt - c0 < 32) ? (v.mCnt - c0) : 32;
        if (c0 > 0) {
            m82_vu::wf<PIPE_MTE3, PIPE_V>(EVENT_ID2);
        }
        ls82_core::ls82_mm32_dual(v.uEo, v.uNd, v.inSrc + c0, wpWe0, v.ubEaBuf + c0 * 32, wpWe2,
                                  v.uPd, v.inLoc + c0, v.uBr, v.uAc, cc);
        if (v.cfg.act == 0) {
            m82_vu::vmk(~0ULL, ~0ULL);
            m82_vu::rlb(static_cast<uint8_t>((cc * 32 + 63) >> 6), 1, 1, 8, 8, v.uEo, v.uEo);
        } else {
            ls82_core::ls82_vact_pad(v.uEo, v.uTa, v.uTb, cc * 32, v.cfg.act, 1024);
        }
        m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
        for (int32_t si = 0; si < cc; ++si) {
            m82_vu::st(1, 4, 0, 0, 0, v.uEo + si * 32,
                       v.gm.eo + static_cast<int64_t>(v.inEid[c0 + si]) * 32);
        }
        if (c0 + 32 < v.mCnt) {
            m82_vu::sf<PIPE_MTE3, PIPE_V>(EVENT_ID2);
        }
        ls82_common::DualBankScatter<uint64_t, int32_t, 5, 4>(v.ubAgg0, v.ubAgg1, v.uEo, v.inLoc + c0, cc);
        m82_vu::vmk(~0ULL, ~0ULL);
    }
}

static __aicore__ inline void NodeEpilogue(const D32BrcbCtx& v)
{
    __ubuf__ float* wpWn1 = v.uWn + 1024;
    if (v.mCnt > 0) {
        ls82_core::ls82_vadd_lin(v.ubAgg0, v.ubAgg0, v.ubAgg1, v.cfg.cntN * 32);
        m82_vu::bv();
        for (int32_t r0 = 0; r0 < v.cfg.cntN; r0 += 32) {
            const int32_t rm = (v.cfg.cntN - r0 < 32) ? (v.cfg.cntN - r0) : 32;
            ls82_core::ls82_bpack(v.uBr, v.ubAgg0 + r0 * 32, rm, 32);
            ls82_core::ls82_mm32_oct(v.uPn + r0 * 32, v.uBr, wpWn1, v.uAc, rm, true);
        }
    }
    if (v.cfg.act == 0) {
        m82_vu::vmk(~0ULL, ~0ULL);
        m82_vu::rlb(static_cast<uint8_t>((v.cfg.cntN * 32 + 63) >> 6), 1, 1, 8, 8, v.uPn, v.uPn);
    } else {
        ls82_core::ls82_vact_pad(v.uPn, v.uTa, v.uTb, v.cfg.cntN * 32, v.cfg.act, 1024);
    }
    if (v.cfg.vRes != 0) {
        ls82_core::ls82_vadd_lin(v.uPn, v.uPn, v.ubNo, v.cfg.cntN * 32);
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    m82_vu::st(1, static_cast<uint16_t>(v.cfg.cntN * 4), 0, 0, 0, v.uPn,
               v.gm.no + static_cast<int64_t>(v.cfg.nLo) * 32);
    m82_vu::apb<PIPE_ALL>();
}

static __aicore__ inline void RunD32Brcb(const ls82_common::GmArgs& gm,
                                         ls82_common::NodeRangeCfg cfg, int32_t activeAiv)
{
    set_mask_norm();
    if (!ls82_common::SplitNodeRange(cfg, activeAiv)) {
        return;
    }
    int32_t inEid[256];
    int32_t inSrc[256];
    int32_t inLoc[256];
    D32BrcbCtx v;
    v.gm = gm;
    v.cfg = cfg;
    v.inEid = inEid;
    v.inSrc = inSrc;
    v.inLoc = inLoc;
    InitUb(v);
    PreloadInputs(v);
    BuildDstMask(v);
    m82_vu::wf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    for (int32_t r0 = 0; r0 < v.cfg.cntN; r0 += 16) {
        const int32_t rm = (v.cfg.cntN - r0 < 16) ? (v.cfg.cntN - r0) : 16;
        ProjNodeTile(v, r0, rm);
    }
    FilterInEdges(v);
    EdgeChunkLoop(v);
    NodeEpilogue(v);
}
#endif

}  // namespace ls82_d32_brcb_detail

#endif  // MESH_MP_D32_BRCB_H

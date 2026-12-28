/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MESH_MP_D64_DSTLOCAL_AIV2_H
#define MESH_MP_D64_DSTLOCAL_AIV2_H

#include "mesh_mp_d64_dstlocal_aiv1.h"

namespace mesh_mp_d64_dstlocal_detail {

#ifdef __DAV_C220_VEC__

static __aicore__ inline void dstlocal_aiv_prep_repair_thresh(
    const DstLocalAivCtx& ctx, __ubuf__ float* ubWT0, __ubuf__ float* ubWT1) {
    for (int32_t m = 0; m < 8; ++m) {
        for (int32_t b = 0; b < 8; ++b) {
            ctx.ubOneHot[m * 64 + b * 8 + m] = 1.0f;
        }
    }
    for (int32_t b = 0; b < 4; ++b) {
        for (int32_t r = 0; r < 16; ++r) {
            ctx.ubRowOff16[b * 16 + r] = static_cast<uint32_t>((r * 32 + b) * 4);
        }
    }
    if (ctx.cntN <= 0) {
        return;
    }
    __ubuf__ float* ubAbsBn = ls82_core::ls82_ubp<float>(128);
    __ubuf__ float* ubColMax = ls82_core::ls82_ubp<float>(192);
    const uint8_t nRep = static_cast<uint8_t>(ctx.cntN);
    const float thRatio = (ctx.act == 0) ? 4.0e-4f : 3.0e-4f;
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::ab(nRep, 1, 1, 8, 8, ctx.ubNodeMy, ubWT0);
    m82_vu::abb(nRep, 1, 1, 8, 8, ctx.uAg, ubWT1);
    m82_vu::a3b(nRep, 1, 1, 1, 8, 8, 8, ubWT0, ubWT1, ubWT0);
    for (int32_t step = 32; step >= 8; step >>= 1) {
        ls82_core::ls82_lmask(step);
        m82_vu::a3b(nRep, 1, 1, 1, 8, 8, 8, ubWT0, ubWT0 + step, ubWT0);
    }
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID3);
    for (int32_t r = 0; r < ctx.cntN; ++r) {
        __ubuf__ float* cr = ubWT0 + r * 64;
        const float l1 = (cr[0] + cr[1]) + (cr[2] + cr[3]) + (cr[4] + cr[5]) + (cr[6] + cr[7]);
        m82_vu::ms(1, 1, 1, 8, 8, l1, ubColMax, ubWT1 + r * 64);
    }
    m82_vu::bv();
    m82_vu::a3b(nRep, 1, 1, 1, 8, 8, 0, ubWT1, ubAbsBn, ubWT1);
    m82_vu::msb(nRep, 1, 1, 8, 8, thRatio, ubWT1, ubWT1);
}

static __aicore__ inline void dstlocal_aiv_detect_triggers(
    DstLocalAivCtx& ctx, __ubuf__ float* ubWT0, __ubuf__ float* ubWT1, __ubuf__ float* uTa) {
    const uint8_t nRep = static_cast<uint8_t>(ctx.cntN);
    if (ctx.act == 0) {
        m82_vu::s3(nRep, 1, 1, 1, 8, 8, 8, ctx.ubNoMy, ubWT1, ubWT0);
        m82_vu::msb(nRep, 1, 1, 8, 8, -0.04f, ubWT1, uTa);
        m82_vu::s3b(nRep, 1, 1, 1, 8, 8, 8, uTa, ctx.ubNoMy, uTa);
        m82_vu::mx(nRep, 1, 1, 1, 8, 8, 8, ubWT0, uTa, ubWT0);
        m82_vu::bv();
    } else {
        m82_vu::abb(nRep, 1, 1, 8, 8, ctx.ubNoMy, ubWT0);
        m82_vu::s3b(nRep, 1, 1, 1, 8, 8, 8, ubWT0, ubWT1, ubWT0);
    }
    __ubuf__ uint64_t* ubRowMasks = reinterpret_cast<__ubuf__ uint64_t*>(uTa);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(ubRowMasks), ubWT0, 0.0f, nRep, 1, 1, 8, 8);
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_S>(EVENT_ID3);
    for (int32_t r = 0; r < ctx.cntN; ++r) {
        const uint64_t m = ubRowMasks[r];
        if (m != 0ULL) {
            ctx.trigSlot[r] = ctx.myTrigCnt;
            ctx.myTrigLd[ctx.myTrigCnt] = r;
            ctx.myTrigMasks[ctx.myTrigCnt] = m;
            ctx.myTrigCnt++;
        } else {
            ctx.trigSlot[r] = -1;
        }
    }
}

static __aicore__ inline void dstlocal_aiv_node_finalize(
    DstLocalAivCtx& ctx, __ubuf__ float* ubPagg, __ubuf__ float* ubWT0, __ubuf__ float* ubWT1, __ubuf__ float* uTa) {
    m82_vu::ld(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.gmPag + ctx.nLo * 64, ubPagg);
    m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    const uint8_t nRep = static_cast<uint8_t>(ctx.cntN);
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::a3b(nRep, 1, 1, 1, 8, 8, 8, ctx.ubPself, ubPagg, ctx.ubNoMy);
    if (ctx.hasBn) {
        m82_vu::a3b(nRep, 1, 1, 1, 8, 8, 0, ctx.ubNoMy, ctx.uBn, ctx.ubNoMy);
    }
    if (ctx.needRepair) {
        dstlocal_aiv_detect_triggers(ctx, ubWT0, ubWT1, uTa);
    }
    dstlocal_aiv_act(ctx.ubNoMy, ubWT0, ubWT1, ctx.cntN, ctx.act);
    if (ctx.vRes) {
        m82_vu::a3b(nRep, 1, 1, 1, 8, 8, 8, ctx.ubNoMy, ctx.ubNodeMy, ctx.ubNoMy);
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID0);
    m82_vu::st(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.ubNoMy, ctx.no + ctx.nLo * 64);
}

static __aicore__ inline void dstlocal_aiv_node_pass(
    DstLocalAivCtx& ctx, __gm__ int32_t* myLoc, __ubuf__ int32_t* ubLocHdr) {
    m82_vu::xs<0x2, PIPE_MTE3>(2);
    __ubuf__ float* ubPagg = ls82_core::ls82_ubp<float>(23936);
    __ubuf__ float* ubWT0 = ls82_core::ls82_ubp<float>(25984);
    __ubuf__ float* ubWT1 = ls82_core::ls82_ubp<float>(28032);
    __ubuf__ float* uTa = ls82_core::ls82_ubp<float>(30080);
    if (ctx.useStackIdx && ctx.cntN > 0) {
        m82_vu::ld(1, static_cast<uint16_t>(ctx.cntN * 8), 0, 0, 0, ctx.gPself + ctx.nLo * 64, ctx.ubPself);
    }
    if (ctx.needRepair) {
        dstlocal_aiv_prep_repair_thresh(ctx, ubWT0, ubWT1);
    } else {
        ubLocHdr[0] = 0;
        ubLocHdr[1] = 0;
        m82_vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID2);
        m82_vu::st(1, 1, 0, 0, 0, ubLocHdr, myLoc);
        m82_vu::xs<0x2, PIPE_MTE3>(10);
    }
    m82_vu::sf<PIPE_S, PIPE_V>(EVENT_ID3);
    m82_vu::xw(3);
    if (ctx.cntN > 0) {
        dstlocal_aiv_node_finalize(ctx, ubPagg, ubWT0, ubWT1, uTa);
    }
}

static __aicore__ inline void dstlocal_aiv_publish_rep(
    const DstLocalAivCtx& ctx, __gm__ int32_t* myLoc, __ubuf__ int32_t* ubLocHdr,
    __ubuf__ int32_t* ubMyRepE, __ubuf__ int32_t* ubMyRepS, __ubuf__ int32_t* ubMyRepD) {
    __ubuf__ int32_t* ubMyTrigNid = ls82_core::ls82_ubp<int32_t>(43840);
    int32_t myRepCnt = 0;
    if (ctx.myTrigCnt > 0) {
        for (int32_t i = 0; i < ctx.cntE; ++i) {
            const int32_t ld = ctx.useStackIdx ? ctx.sMyLd[i] : ctx.ubMyLd[i];
            if (ctx.trigSlot[ld] >= 0) {
                ubMyRepE[myRepCnt] = ctx.useStackIdx ? ctx.sMyEid[i] : ctx.ubMyEid[i];
                ubMyRepS[myRepCnt] = ctx.useStackIdx ? ctx.sMySrc[i] : ctx.ubMySrc[i];
                ubMyRepD[myRepCnt] = ld + ctx.iNBeg;
                myRepCnt++;
            }
        }
    }
    ubLocHdr[0] = myRepCnt;
    ubLocHdr[1] = ctx.myTrigCnt;
    for (int32_t ti = 0; ti < ctx.myTrigCnt; ++ti) {
        ubMyTrigNid[ti] = ctx.myTrigLd[ti] + ctx.iNBeg;
    }
    m82_vu::sy<PIPE_S, PIPE_MTE3>(EVENT_ID1);
    m82_vu::st(1, 1, 0, 0, 0, ubLocHdr, myLoc);
    if (myRepCnt > 0) {
        const uint16_t repBlks = static_cast<uint16_t>((myRepCnt + 7) >> 3);
        m82_vu::st(1, repBlks, 0, 0, 0, ubMyRepE, myLoc + 8);
        m82_vu::st(1, repBlks, 0, 0, 0, ubMyRepS, myLoc + 2056);
        m82_vu::st(1, repBlks, 0, 0, 0, ubMyRepD, myLoc + 4104);
    }
    if (ctx.myTrigCnt > 0) {
        m82_vu::st(1, static_cast<uint16_t>((ctx.myTrigCnt + 7) >> 3), 0, 0, 0, ubMyTrigNid, myLoc + 6152);
    }
    m82_vu::xs<0x2, PIPE_MTE3>(10);
    m82_vu::xw(12);
    m82_vu::wf<PIPE_S, PIPE_V>(EVENT_ID3);
}

static __aicore__ inline void dstlocal_aiv_load_rep_peer(
    __gm__ int32_t* peerLoc, int32_t cnt, int32_t dstOff,
    __ubuf__ int32_t* ubMyRepE, __ubuf__ int32_t* ubMyRepS, __ubuf__ int32_t* ubMyRepD) {
    __ubuf__ int32_t* ubTmpE = ls82_core::ls82_ubp<int32_t>(23936);
    __ubuf__ int32_t* ubTmpS = ls82_core::ls82_ubp<int32_t>(25984);
    __ubuf__ int32_t* ubTmpD = ls82_core::ls82_ubp<int32_t>(28032);
    ls82_core::ls82_gm2ub_lin(ubTmpE, peerLoc + 8, cnt);
    ls82_core::ls82_gm2ub_lin(ubTmpS, peerLoc + 2056, cnt);
    ls82_core::ls82_gm2ub_lin(ubTmpD, peerLoc + 4104, cnt);
    m82_vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID1);
    for (int32_t i = 0; i < cnt; ++i) {
        ubMyRepE[dstOff + i] = ubTmpE[i];
        ubMyRepS[dstOff + i] = ubTmpS[i];
        ubMyRepD[dstOff + i] = ubTmpD[i];
    }
}

static __aicore__ inline void dstlocal_aiv_merge_rep_lists(
    DstLocalAivCtx& ctx, __gm__ int32_t* locSub0, __gm__ int32_t* locSub1,
    int32_t cnt0, int32_t cnt1, int32_t totRep,
    __ubuf__ int32_t* ubMyRepE, __ubuf__ int32_t* ubMyRepS, __ubuf__ int32_t* ubMyRepD) {
    if (ctx.vSub == 0) {
        if (cnt1 > 0) {
            dstlocal_aiv_load_rep_peer(locSub1, cnt1, cnt0, ubMyRepE, ubMyRepS, ubMyRepD);
        }
    } else if (cnt0 > 0) {
        for (int32_t i = cnt1 - 1; i >= 0; --i) {
            ubMyRepE[cnt0 + i] = ubMyRepE[i];
            ubMyRepS[cnt0 + i] = ubMyRepS[i];
            ubMyRepD[cnt0 + i] = ubMyRepD[i];
        }
        dstlocal_aiv_load_rep_peer(locSub0, cnt0, 0, ubMyRepE, ubMyRepS, ubMyRepD);
    }
    if (totRep <= 256) {
        for (int32_t i = 0; i < totRep; ++i) {
            ctx.sMyEid[i] = ubMyRepE[i];
            ctx.sMySrc[i] = ubMyRepS[i];
            ctx.sMyLd[i] = ubMyRepD[i];
        }
    }
    if (ctx.myTrigCnt > 0) {
        ls82_core::ls82_zfill(ctx.uAg, ctx.myTrigCnt * 64);
        m82_vu::bv();
    }
}

static __aicore__ inline void dstlocal_aiv_rep_load_rows(
    __ubuf__ const int32_t* ubIdx, const int32_t* sIdx, __gm__ const float* baseGm,
    __ubuf__ float* dstUb, int32_t eBase, int32_t mCnt, int32_t subOff, bool useStackRep) {
    for (int32_t r = 0; r < mCnt; ++r) {
        const int32_t idx = useStackRep ? sIdx[eBase + r] : ubIdx[eBase + r];
        m82_vu::ld(1, 4, 0, 0, 0,
                   const_cast<__gm__ float*>(baseGm + static_cast<int64_t>(idx) * 64 + subOff), dstUb + r * 32);
    }
}

static __aicore__ inline void dstlocal_aiv_rep_pack_nz(
    const DstLocalAivCtx& ctx, __ubuf__ float* srcRow, __ubuf__ float* dstH,
    __gm__ float* anzAic, int32_t ch, event_t evCur) {
    __ubuf__ float* ubGath = ls82_core::ls82_ubp<float>(33152);
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t lk = 0; lk < 32; lk += 4) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubGath + lk * 16), ctx.ubRowOff16,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcRow + lk)), 0, 1);
    }
    m82_vu::bv();
    if (ch + 2 < 3) {
        m82_vu::sf<PIPE_V, PIPE_MTE2>(evCur);
    }
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dstH), reinterpret_cast<__ubuf__ uint32_t*>(ubGath), 1, 8, 64);
    m82_vu::bv();
    for (int32_t ph = 0; ph < 8; ++ph) {
        const int32_t off0 = ph << 7;
        __ubuf__ float* oh = ctx.ubOneHot + ph * 64;
        m82_vu::m3(4, 1, 1, 1, 128, 128, 0, dstH + off0, oh, dstH + off0);
        m82_vu::m3(4, 1, 1, 1, 128, 128, 0, dstH + off0 + 64, oh, dstH + off0 + 64);
    }
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_MTE3>(evCur);
    m82_vu::st(1, 512, 0, 0, 0, dstH, anzAic + ch * 8192 + ctx.vSub * 4096);
    if (ch + 2 < 3) {
        m82_vu::sf<PIPE_MTE3, PIPE_V>(evCur);
    }
    if (ch == 0) {
        m82_vu::xs<0x2, PIPE_MTE3>(10);
    } else if (ch == 1) {
        m82_vu::xs<0x2, PIPE_MTE3>(4);
    } else {
        m82_vu::xs<0x2, PIPE_MTE3>(5);
    }
}

static __aicore__ inline void dstlocal_aiv_rep_channel(
    const DstLocalAivCtx& ctx, int32_t ch, int32_t eBase, int32_t mCnt, bool useStackRep,
    __ubuf__ int32_t* ubMyRepE, __ubuf__ int32_t* ubMyRepD,
    __ubuf__ float* ubAnz[2], __ubuf__ float* ubRowIn[2], __gm__ float* anzAic) {
    const event_t tEv[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t subOff = ctx.vSub * 32;
    const int32_t cur = ch & 1;
    const int32_t nxt = cur ^ 1;
    if (ch + 1 < 3) {
        if (ch >= 1) {
            m82_vu::wf<PIPE_V, PIPE_MTE2>(tEv[nxt]);
        }
        if (ch == 0) {
            dstlocal_aiv_rep_load_rows(ubMyRepD, ctx.sMyLd, ctx.node, ubRowIn[nxt], eBase, mCnt, subOff, useStackRep);
        } else {
            dstlocal_aiv_rep_load_rows(ubMyRepE, ctx.sMyEid, ctx.ea, ubRowIn[nxt], eBase, mCnt, subOff, useStackRep);
        }
        m82_vu::sf<PIPE_MTE2, PIPE_V>(tEv[nxt]);
    }
    m82_vu::wf<PIPE_MTE2, PIPE_V>(tEv[cur]);
    if (ch >= 2) {
        m82_vu::wf<PIPE_MTE3, PIPE_V>(tEv[cur]);
    }
    dstlocal_aiv_rep_pack_nz(ctx, ubRowIn[cur], ubAnz[cur], anzAic, ch, tEv[cur]);
}

static __aicore__ inline void dstlocal_aiv_rep_wave_post(
    const DstLocalAivCtx& ctx, int32_t wb, int32_t myWaves, int32_t eBase, int32_t lo, int32_t rNum,
    bool useStackRep, __ubuf__ int32_t* ubMyRepE, __ubuf__ int32_t* ubMyRepD, __gm__ const float* eoAic) {
    __ubuf__ float* ubEoBuf = ls82_core::ls82_ubp<float>(33664);
    __ubuf__ float* ubActSc = ls82_core::ls82_ubp<float>(23936);
    m82_vu::ld(1, static_cast<uint16_t>(rNum * 8), 0, 0, 0,
               const_cast<__gm__ float*>(eoAic + (lo - eBase) * 64), ubEoBuf);
    m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    m82_vu::vmk(~0ULL, ~0ULL);
    if (ctx.hasBe) {
        m82_vu::a3b(static_cast<uint8_t>(rNum), 1, 1, 1, 8, 8, 0, ubEoBuf, ctx.uBe, ubEoBuf);
    }
    dstlocal_aiv_act(ubEoBuf, ubActSc, ubActSc + 1024, rNum, ctx.act);
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    for (int32_t r = 0; r < rNum; ++r) {
        const int32_t er = useStackRep ? ctx.sMyEid[lo + r] : ubMyRepE[lo + r];
        m82_vu::st(1, 8, 0, 0, 0, ubEoBuf + r * 64, ctx.eo + static_cast<int64_t>(er) * 64);
    }
    uint32_t seenR = 0U;
    for (int32_t r = 0; r < rNum; ++r) {
        const int32_t dr = useStackRep ? ctx.sMyLd[lo + r] : ubMyRepD[lo + r];
        const int32_t ts = ctx.trigSlot[dr - ctx.iNBeg];
        const uint32_t bit = 1U << ts;
        if (seenR & bit) {
            m82_vu::bv();
            seenR = 0U;
        }
        seenR |= bit;
        m82_vu::a3(1, 1, 1, 1, 8, 8, 8, ctx.uAg + ts * 64, ubEoBuf + r * 64, ctx.uAg + ts * 64);
    }
    m82_vu::bv();
    if (wb + 1 < myWaves) {
        m82_vu::sy<PIPE_MTE3, PIPE_MTE2>(EVENT_ID3);
    }
}

static __aicore__ inline void dstlocal_aiv_rep_waves(
    const DstLocalAivCtx& ctx, int32_t myWaves, int32_t cnt0, int32_t totRep,
    __ubuf__ int32_t* ubMyRepE, __ubuf__ int32_t* ubMyRepS, __ubuf__ int32_t* ubMyRepD) {
    __ubuf__ float* ubAnz[2] = { ls82_core::ls82_ubp<float>(23936), ls82_core::ls82_ubp<float>(28032) };
    __ubuf__ float* ubRowIn[2] = { ls82_core::ls82_ubp<float>(32128), ls82_core::ls82_ubp<float>(32640) };
    __gm__ float* anzAic = ctx.gAnz + static_cast<int64_t>(ctx.aicId) * 24576LL;
    __gm__ const float* eoAic = ctx.gEoEx + static_cast<int64_t>(ctx.aicId) * 1024LL;
    const bool useStackRep = (totRep <= 256);
    const int32_t subOff = ctx.vSub * 32;
    const int32_t ownBeg = (ctx.vSub == 0) ? 0 : cnt0;
    const int32_t ownEnd = (ctx.vSub == 0) ? cnt0 : totRep;
    ls82_core::ls82_zfill(ubRowIn[0], 1024);
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID0);
    for (int32_t wb = 0; wb < myWaves; ++wb) {
        const int32_t eBase = wb * 16;
        const int32_t mCnt = (totRep - eBase < 16) ? (totRep - eBase) : 16;
        if (wb > 0 && mCnt < 16) {
            ls82_core::ls82_zfill(ubRowIn[0], 1024);
            m82_vu::bv();
            m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID0);
        }
        dstlocal_aiv_rep_load_rows(ubMyRepS, ctx.sMySrc, ctx.node, ubRowIn[0], eBase, mCnt, subOff, useStackRep);
        m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
        for (int32_t ch = 0; ch < 3; ++ch) {
            dstlocal_aiv_rep_channel(ctx, ch, eBase, mCnt, useStackRep, ubMyRepE, ubMyRepD, ubAnz, ubRowIn, anzAic);
        }
        m82_vu::xw(11);
        const int32_t lo = (eBase > ownBeg) ? eBase : ownBeg;
        const int32_t hi = (eBase + mCnt < ownEnd) ? (eBase + mCnt) : ownEnd;
        if (hi > lo) {
            dstlocal_aiv_rep_wave_post(ctx, wb, myWaves, eBase, lo, hi - lo, useStackRep, ubMyRepE, ubMyRepD, eoAic);
        }
        if (wb + 1 < myWaves) {
            m82_vu::sy<PIPE_MTE3, PIPE_V>(EVENT_ID0);
            m82_vu::sy<PIPE_MTE3, PIPE_V>(EVENT_ID1);
            m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID0);
            m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID1);
        }
    }
}

static __aicore__ inline void dstlocal_aiv_repair_stage(
    DstLocalAivCtx& ctx, __gm__ int32_t* myLoc, __ubuf__ int32_t* ubLocHdr) {
    __gm__ int32_t* locSub0 = ctx.gLoc + static_cast<int64_t>(ctx.aicId * 2 + 0) * 6400LL;
    __gm__ int32_t* locSub1 = ctx.gLoc + static_cast<int64_t>(ctx.aicId * 2 + 1) * 6400LL;
    __ubuf__ int32_t* ubMyRepE = ls82_core::ls82_ubp<int32_t>(37696);
    __ubuf__ int32_t* ubMyRepS = ls82_core::ls82_ubp<int32_t>(39744);
    __ubuf__ int32_t* ubMyRepD = ls82_core::ls82_ubp<int32_t>(41792);
    dstlocal_aiv_publish_rep(ctx, myLoc, ubLocHdr, ubMyRepE, ubMyRepS, ubMyRepD);
    ls82_core::ls82_gm2ub_lin(ubLocHdr, locSub0, 8);
    ls82_core::ls82_gm2ub_lin(ubLocHdr + 8, locSub1, 8);
    m82_vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID1);
    const int32_t cnt0 = ubLocHdr[0];
    const int32_t tr0 = ubLocHdr[1];
    const int32_t cnt1 = ubLocHdr[8];
    const int32_t tr1 = ubLocHdr[9];
    const int32_t totRep = cnt0 + cnt1;
    const int32_t totTrig = tr0 + tr1;
    const int32_t myWaves = (totRep + 15) >> 4;
    const int32_t nodeWaves = (totTrig > 4) ? ((totTrig + 15) >> 4) : 0;
    if (myWaves > 0) {
        dstlocal_aiv_merge_rep_lists(ctx, locSub0, locSub1, cnt0, cnt1, totRep, ubMyRepE, ubMyRepS, ubMyRepD);
        dstlocal_aiv_rep_waves(ctx, myWaves, cnt0, totRep, ubMyRepE, ubMyRepS, ubMyRepD);
    }
    if (nodeWaves > 0) {
        ls82_w64::Ls82NodeMmFixCfg ca{
            ctx.node, ctx.gmAg, ctx.gAnz, ctx.gEoEx, ctx.no, locSub0, locSub1, ctx.uBn, ctx.ubNodeMy, ctx.uAg,
            ctx.ubOneHot, ctx.ubRowOff16, ctx.myTrigLd, ctx.aicId, ctx.vSub, ctx.iNBeg,
            ctx.myTrigCnt, myWaves, tr0, tr1, nodeWaves, ctx.act, ctx.vRes
        };
        ls82_w64::ls82_d64_nmmfix(ca);
    } else if (ctx.myTrigCnt > 0) {
        ls82_w64::Ls82NodeScFixCfg sa{
            ctx.no, ctx.ubNodeMy, ctx.uAg, ctx.ubNoMy, ctx.uWn, ctx.uBn,
            ctx.myTrigLd, ctx.myTrigMasks, ctx.nLo, ctx.myTrigCnt, myWaves, ctx.act, ctx.vRes
        };
        ls82_w64::ls82_d64_nscfix(sa);
    }
}

static __aicore__ inline void dstlocal_aiv_run(
    __gm__ const float* node, __gm__ const int32_t* ei, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* be, __gm__ const float* wn, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo, __gm__ int32_t* gLoc, __gm__ float* gEoEx, __gm__ float* gAnz,
    __gm__ float* gmAg, __gm__ float* gmPag, __gm__ float* gmPs, __gm__ float* gmPd,
    __gm__ float* gPself, __gm__ float* gPea,
    int32_t aicNum, int64_t vNodes, int64_t vEdges, int32_t act, int32_t vRes) {
    DstLocalAivCtx ctx{
        node, ei, ea, we, be, wn, bn, no, eo, gLoc, gEoEx, gAnz,
        gmAg, gmPag, gmPs, gmPd, gPself, gPea, vNodes, vEdges, act, vRes
    };
    dstlocal_aiv_init_ctx(ctx, aicNum);
    dstlocal_aiv_stage1(ctx);
    __gm__ int32_t* myLoc = ctx.gLoc + static_cast<int64_t>(ctx.aicId * 2 + ctx.vSub) * 6400LL;
    __ubuf__ int32_t* ubLocHdr = ls82_core::ls82_ubp<int32_t>(47488);
    dstlocal_aiv_node_pass(ctx, myLoc, ubLocHdr);
    if (!ctx.needRepair) {
        m82_vu::xw(12);
        m82_vu::wf<PIPE_S, PIPE_V>(EVENT_ID3);
        m82_vu::apb<PIPE_ALL>();
        m82_vu::pb<PIPE_ALL>();
        return;
    }
    dstlocal_aiv_repair_stage(ctx, myLoc, ubLocHdr);
    m82_vu::apb<PIPE_ALL>();
}

#endif

}  // namespace mesh_mp_d64_dstlocal_detail

#endif  // MESH_MP_D64_DSTLOCAL_AIV2_H

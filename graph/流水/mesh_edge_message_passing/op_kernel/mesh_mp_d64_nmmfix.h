/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_D64_NMMFIX_H
#define MESH_MP_D64_NMMFIX_H

#include "mesh_mp_vu_act.h"

namespace ls82_w64 {

#ifdef __DAV_C220_VEC__

struct Ls82NodeMmFixCfg {
    __gm__ const float* node;
    __gm__ float* gmAg;
    __gm__ float* gAnz;
    __gm__ const float* gEoEx;
    __gm__ float* no;
    __gm__ const int32_t* locSub0;
    __gm__ const int32_t* locSub1;
    __ubuf__ const float* uBn;
    __ubuf__ const float* ubNodeMy;
    __ubuf__ float* uAg;
    __ubuf__ float* ubOneHot;
    __ubuf__ uint32_t* ubRowOff16;
    const int32_t* trigLd;
    int32_t aicId;
    int32_t vSub;
    int32_t iNBeg;
    int32_t trigCnt;
    int32_t myWaves;
    int32_t tr0;
    int32_t tr1;
    int32_t nodeWaves;
    int32_t act;
    int32_t vRes;
};

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nmm_push_ag(
    const Ls82NodeMmFixCfg& a, int32_t* sTrigNid) {
    if (a.trigCnt > 0) {
        if (a.myWaves == 0) {
            ls82_core::ls82_zfill(a.uAg, a.trigCnt * 64);
            m82_vu::bv();
        }
        m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID2);
        for (int32_t ti = 0; ti < a.trigCnt; ++ti) {
            const int32_t ld = a.trigLd[ti];
            m82_vu::st(1, 8, 0, 0, 0, a.uAg + ti * 64, a.gmAg + static_cast<int64_t>(a.iNBeg + ld) * 64);
        }
    }
    m82_vu::xs<0x2, PIPE_MTE3>(6);
    m82_vu::xw(12);

    __ubuf__ int32_t* ubTrigAll = ls82_core::ls82_ubp<int32_t>(43840);
    if (a.tr0 > 0) {
        ls82_core::ls82_gm2ub_lin(ubTrigAll, a.locSub0 + 6152, a.tr0);
    }
    if (a.tr1 > 0) {
        ls82_core::ls82_gm2ub_lin(ubTrigAll + 64, a.locSub1 + 6152, a.tr1);
    }
    m82_vu::sy<PIPE_MTE2, PIPE_S>(EVENT_ID2);
    for (int32_t i = 0; i < a.tr0; ++i) {
        sTrigNid[i] = ubTrigAll[i];
    }
    for (int32_t i = 0; i < a.tr1; ++i) {
        sTrigNid[a.tr0 + i] = ubTrigAll[64 + i];
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nmm_pack(
    const Ls82NodeMmFixCfg& a, __ubuf__ float* rowIn, __ubuf__ float* dstH,
    __ubuf__ float* ubGath, __gm__ float* anzAic, event_t evCur, int32_t ch) {
    m82_vu::vmk(~0ULL, ~0ULL);
    for (int32_t lk = 0; lk < 32; lk += 4) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubGath + lk * 16), a.ubRowOff16,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(rowIn + lk)), 0, 1);
    }
    m82_vu::bv();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dstH), reinterpret_cast<__ubuf__ uint32_t*>(ubGath), 1, 8, 64);
    m82_vu::bv();
    for (int32_t ph = 0; ph < 8; ++ph) {
        const int32_t off0 = ph << 7;
        __ubuf__ float* oh = a.ubOneHot + ph * 64;
        m82_vu::m3(4, 1, 1, 1, 128, 128, 0, dstH + off0, oh, dstH + off0);
        m82_vu::m3(4, 1, 1, 1, 128, 128, 0, dstH + off0 + 64, oh, dstH + off0 + 64);
    }
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_MTE3>(evCur);
    m82_vu::st(1, 512, 0, 0, 0, dstH, anzAic + ch * 8192 + a.vSub * 4096);
    if (ch == 0) {
        m82_vu::xs<0x2, PIPE_MTE3>(10);
    } else {
        m82_vu::xs<0x2, PIPE_MTE3>(4);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nmm_post(
    const Ls82NodeMmFixCfg& a, const int32_t* sTrigNid, __gm__ const float* eoAic,
    __ubuf__ float* ubEoBuf, __ubuf__ float* ubActSc, int32_t nBase, int32_t lo, int32_t rNum) {
    m82_vu::ld(1, static_cast<uint16_t>(rNum * 8), 0, 0, 0,
               const_cast<__gm__ float*>(eoAic + (lo - nBase) * 64), ubEoBuf);
    m82_vu::sy<PIPE_MTE2, PIPE_V>(EVENT_ID3);
    m82_vu::vmk(~0ULL, ~0ULL);
    m82_vu::a3b(static_cast<uint8_t>(rNum), 1, 1, 1, 8, 8, 0,
                ubEoBuf, const_cast<__ubuf__ float*>(a.uBn), ubEoBuf);
    if (a.act == 0) {
        m82_vu::rlb(static_cast<uint8_t>(rNum), 1, 1, 8, 8, ubEoBuf, ubEoBuf);
    } else {
        m82_vu::sy<PIPE_MTE3, PIPE_V>(EVENT_ID0);
        ls82_core::ls82_vact_f32(ubEoBuf, ubActSc, ubActSc + 1024, rNum * 64, a.act, 1024);
    }
    if (a.vRes != 0) {
        for (int32_t r = 0; r < rNum; ++r) {
            const int32_t ld = sTrigNid[lo + r] - a.iNBeg;
            m82_vu::a3(1, 1, 1, 1, 8, 8, 8, ubEoBuf + r * 64,
                       const_cast<__ubuf__ float*>(a.ubNodeMy + ld * 64), ubEoBuf + r * 64);
        }
        m82_vu::bv();
    }
    m82_vu::sy<PIPE_V, PIPE_MTE3>(EVENT_ID3);
    for (int32_t r = 0; r < rNum; ++r) {
        m82_vu::st(1, 8, 0, 0, 0, ubEoBuf + r * 64, a.no + static_cast<int64_t>(sTrigNid[lo + r]) * 64);
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nmm_wave(
    const Ls82NodeMmFixCfg& a, const int32_t* sTrigNid,
    __ubuf__ float* const* ubAnz, __ubuf__ float* const* ubRowIn,
    __ubuf__ float* ubGath, __ubuf__ float* ubEoBuf,
    __gm__ float* anzAic, __gm__ const float* eoAic, int32_t nw) {
    const int32_t totTrig = a.tr0 + a.tr1;
    const int32_t subOff = a.vSub * 32;
    const int32_t ownBeg = (a.vSub == 0) ? 0 : a.tr0;
    const int32_t ownEnd = (a.vSub == 0) ? a.tr0 : totTrig;
    const event_t ev[2] = { EVENT_ID0, EVENT_ID1 };
    const int32_t nBase = nw * 16;
    const int32_t mCnt = (totTrig - nBase < 16) ? (totTrig - nBase) : 16;
    for (int32_t r = 0; r < mCnt; ++r) {
        m82_vu::ld(1, 4, 0, 0, 0,
                   const_cast<__gm__ float*>(a.node + static_cast<int64_t>(sTrigNid[nBase + r]) * 64 + subOff),
                   ubRowIn[0] + r * 32);
    }
    m82_vu::sf<PIPE_MTE2, PIPE_V>(EVENT_ID0);
    for (int32_t ch = 0; ch < 2; ++ch) {
        const int32_t cur = ch & 1;
        const int32_t nxt = cur ^ 1;
        if (ch == 0) {
            for (int32_t r = 0; r < mCnt; ++r) {
                m82_vu::ld(1, 4, 0, 0, 0,
                           const_cast<__gm__ float*>(a.gmAg + static_cast<int64_t>(sTrigNid[nBase + r]) * 64 + subOff),
                           ubRowIn[nxt] + r * 32);
            }
            m82_vu::sf<PIPE_MTE2, PIPE_V>(ev[nxt]);
        }
        m82_vu::wf<PIPE_MTE2, PIPE_V>(ev[cur]);
        ls82_d64_nmm_pack(a, ubRowIn[cur], ubAnz[cur], ubGath, anzAic, ev[cur], ch);
    }
    m82_vu::xw(11);
    const int32_t lo = (nBase > ownBeg) ? nBase : ownBeg;
    const int32_t hi = (nBase + mCnt < ownEnd) ? (nBase + mCnt) : ownEnd;
    if (hi > lo) {
        ls82_d64_nmm_post(a, sTrigNid, eoAic, ubEoBuf, ubAnz[0], nBase, lo, hi - lo);
    }
    if (nw + 1 < a.nodeWaves) {
        m82_vu::pb<PIPE_ALL>();
    }
}

static __aicore__ __attribute__((always_inline)) inline void ls82_d64_nmmfix(Ls82NodeMmFixCfg a) {
    int32_t sTrigNid[64];
    ls82_d64_nmm_push_ag(a, sTrigNid);

    __ubuf__ float* ubAnz[2] = { ls82_core::ls82_ubp<float>(23936), ls82_core::ls82_ubp<float>(28032) };
    __ubuf__ float* ubRowIn[2] = { ls82_core::ls82_ubp<float>(32128), ls82_core::ls82_ubp<float>(32640) };
    __ubuf__ float* ubGath = ls82_core::ls82_ubp<float>(33152);
    __ubuf__ float* ubEoBuf = ls82_core::ls82_ubp<float>(33664);
    __gm__ float* anzAic = a.gAnz + static_cast<int64_t>(a.aicId) * 24576LL;
    __gm__ const float* eoAic = a.gEoEx + static_cast<int64_t>(a.aicId) * 1024LL;

    m82_vu::pb<PIPE_ALL>();
    ls82_core::ls82_zfill(ubRowIn[0], 1024);
    m82_vu::bv();
    m82_vu::sy<PIPE_V, PIPE_MTE2>(EVENT_ID0);

    for (int32_t nw = 0; nw < a.nodeWaves; ++nw) {
        ls82_d64_nmm_wave(a, sTrigNid, ubAnz, ubRowIn, ubGath, ubEoBuf, anzAic, eoAic, nw);
    }
}

static __aicore__ inline void ls82_d64_ftch_byte(
    int32_t cnt, __ubuf__ const int32_t* sPtr, __ubuf__ const int32_t* dPtr,
    __ubuf__ float* dstSrc, __ubuf__ float* dstDst,
    __gm__ const uint8_t* psrcB, __gm__ const uint8_t* pdstB) {
    int32_t i = 0;
    for (; i + 3 < cnt; i += 4) {
        const uint64_t s0 = static_cast<uint32_t>(sPtr[i + 0]);
        const uint64_t s1 = static_cast<uint32_t>(sPtr[i + 1]);
        const uint64_t s2 = static_cast<uint32_t>(sPtr[i + 2]);
        const uint64_t s3 = static_cast<uint32_t>(sPtr[i + 3]);
        const uint64_t d0 = static_cast<uint32_t>(dPtr[i + 0]);
        const uint64_t d1 = static_cast<uint32_t>(dPtr[i + 1]);
        const uint64_t d2 = static_cast<uint32_t>(dPtr[i + 2]);
        const uint64_t d3 = static_cast<uint32_t>(dPtr[i + 3]);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(psrcB + s0), dstSrc + (i + 0) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(psrcB + s1), dstSrc + (i + 1) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(psrcB + s2), dstSrc + (i + 2) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(psrcB + s3), dstSrc + (i + 3) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(pdstB + d0), dstDst + (i + 0) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(pdstB + d1), dstDst + (i + 1) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(pdstB + d2), dstDst + (i + 2) * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(pdstB + d3), dstDst + (i + 3) * 64);
    }
    for (; i < cnt; ++i) {
        const uint32_t so = static_cast<uint32_t>(sPtr[i]);
        const uint32_t doff = static_cast<uint32_t>(dPtr[i]);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(psrcB + so), dstSrc + i * 64);
        m82_vu::ld(1, 8, 0, 0, 0, reinterpret_cast<__gm__ const float*>(pdstB + doff), dstDst + i * 64);
    }
}

static __aicore__ inline void ls82_d64_ftch32(
    int64_t e0, int32_t cnt,
    __ubuf__ const int32_t* sPtr, __ubuf__ const int32_t* dPtr, bool useByteOff,
    __ubuf__ float* dstPea, __ubuf__ float* dstSrc, __ubuf__ float* dstDst,
    __gm__ const float* gPea, __gm__ const uint8_t* psrcB, __gm__ const uint8_t* pdstB,
    __gm__ const float* gmPs, __gm__ const float* gmPd) {
    m82_vu::ld(1, static_cast<uint16_t>(cnt * 8), 0, 0, 0, const_cast<__gm__ float*>(gPea + e0 * 64), dstPea);
    if (useByteOff) {
        ls82_d64_ftch_byte(cnt, sPtr, dPtr, dstSrc, dstDst, psrcB, pdstB);
    } else {
        for (int32_t i = 0; i < cnt; ++i) {
            m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(gmPs + static_cast<int64_t>(sPtr[i]) * 64),
                       dstSrc + i * 64);
            m82_vu::ld(1, 8, 0, 0, 0, const_cast<__gm__ float*>(gmPd + static_cast<int64_t>(dPtr[i]) * 64),
                       dstDst + i * 64);
        }
    }
}

#endif

}  // namespace ls82_w64

#endif  // MESH_MP_D64_NMMFIX_H

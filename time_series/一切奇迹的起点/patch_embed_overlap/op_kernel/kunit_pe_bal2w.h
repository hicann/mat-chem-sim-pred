/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_BAL2W_H
#define QIJI_PE_BAL2W_H

#include "kunit_pe_mask.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

struct PeBalWave {
    int32_t pBeg;
    int32_t pTot;
    int32_t s0;
    int32_t s1;
    int32_t s2;
    int32_t u1;
    int32_t u2;
};

struct PeBalGeom {
    int32_t stepS;
    int32_t patchD;
    int32_t numP;
    int32_t seqL;
    int32_t dBlk;
    int32_t sBlk;
    uint8_t db;
    uint8_t sb;
    uint8_t drs;
    uint8_t srs;
};

__aicore__ __attribute__((always_inline)) inline int32_t PeBalLoadOneSeg(
    __gm__ const uint32_t *xg, uintptr_t ubAddr,
    const PeBalGeom &g, int32_t &cr, int32_t &cp, int32_t want, int32_t &taken)
{
    int32_t tk = g.numP - cp;
    if (tk > want) {
        tk = want;
    }
    taken = tk;
    int32_t nw = (tk - 1) * g.stepS + g.patchD;
    copy_gm_to_ubuf(
        PeUbPtr<uint32_t>(ubAddr),
        xg + static_cast<int64_t>(cr) * g.seqL + static_cast<int64_t>(cp) * g.stepS,
        0, 1, static_cast<uint16_t>(nw >> 3), 0, 0);
    cp += tk;
    if (cp == g.numP) {
        ++cr;
        cp = 0;
    }
    return (nw + 7) & ~7;
}

__aicore__ __attribute__((always_inline)) inline int32_t PeLoadBalWave(
    __gm__ const uint32_t *xg, uintptr_t ubBase, const PeBalGeom &g,
    int32_t &cr, int32_t &cp, int32_t wantP, int32_t pBeg, PeBalWave &bw)
{
    bw.pBeg = pBeg;
    bw.pTot = wantP;
    bw.s1 = 0;
    bw.s2 = 0;
    bw.u2 = 0;
    int32_t u1 = PeBalLoadOneSeg(xg, ubBase, g, cr, cp, wantP, bw.s0);
    bw.u1 = u1;
    int32_t r1 = wantP - bw.s0;
    if (r1 <= 0) {
        return pBeg + wantP;
    }
    int32_t w1 = PeBalLoadOneSeg(
        xg, ubBase + (static_cast<uintptr_t>(u1) << 2), g, cr, cp, r1, bw.s1);
    int32_t r2 = r1 - bw.s1;
    if (r2 > 0) {
        bw.u2 = u1 + w1;
        PeBalLoadOneSeg(
            xg, ubBase + (static_cast<uintptr_t>(bw.u2) << 2), g, cr, cp, r2, bw.s2);
    }
    return pBeg + wantP;
}

__aicore__ __attribute__((always_inline)) inline void PeVcopySeg(
    __ubuf__ uint32_t *dst, __ubuf__ uint32_t *src, int32_t nP, const PeBalGeom &g)
{
    set_mask_norm();
    int32_t n8 = nP >> 3;
    int32_t r8 = nP & 7;
    if (n8 > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t rep = static_cast<uint8_t>(n8);
        if (g.dBlk == 4 && g.sBlk == 2) {
            vcopy(dst, src, rep, 4, 2, 32, 16);
            vcopy(dst + 8, src + 8, rep, 4, 2, 32, 16);
            vcopy(dst + 16, src + 16, rep, 4, 2, 32, 16);
            vcopy(dst + 24, src + 24, rep, 4, 2, 32, 16);
        } else {
            for (int32_t b = 0; b < g.dBlk; ++b) {
                int32_t ln = b << 3;
                vcopy(dst + ln, src + ln, rep, g.db, g.sb, g.drs, g.srs);
            }
        }
    }
    if (r8 > 0) {
        set_vector_mask(0ULL, (1ULL << (r8 << 3)) - 1ULL);
        int32_t p0 = n8 << 3;
        for (int32_t b = 0; b < g.dBlk; ++b) {
            int32_t ln = b << 3;
            vcopy(dst + p0 * g.patchD + ln, src + p0 * g.stepS + ln, 1, g.db, g.sb, 0, 0);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void PeBalRunWaves(
    __gm__ uint32_t *zg, const PeBalGeom &g,
    const PeBalWave &bw0, const PeBalWave &bw1, int32_t nWaves)
{
    set_mask_norm();
    for (int32_t w = 0; w < nWaves; ++w) {
        if (w == 0) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        uintptr_t bin = (w == 0) ? 65792u : 82304u;
        __ubuf__ uint32_t *outUb = PeUbPtr<uint32_t>((w == 0) ? 0u : 32896u);
        const PeBalWave &bw = (w == 0) ? bw0 : bw1;
        int32_t op = 0;
        for (int32_t si = 0; si < 3; ++si) {
            int32_t sn = (si == 0) ? bw.s0 : ((si == 1) ? bw.s1 : bw.s2);
            if (sn <= 0) {
                break;
            }
            int32_t su = (si == 0) ? 0 : ((si == 1) ? bw.u1 : bw.u2);
            PeVcopySeg(
                outUb + op * g.patchD, PeUbPtr<uint32_t>(bin + (static_cast<uintptr_t>(su) << 2)), sn, g);
            op += sn;
        }
        if (w == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        }
        copy_ubuf_to_gm(
            zg + static_cast<int64_t>(bw.pBeg) * g.patchD, outUb,
            0, 1, static_cast<uint16_t>((bw.pTot * g.patchD) >> 3), 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeBalParseGeom(uint64_t geom, PeBalGeom &g)
{
    PeUnpackGeom(geom, g.stepS, g.patchD, g.numP, g.seqL);
    g.dBlk = g.patchD >> 3;
    g.sBlk = g.stepS >> 3;
    g.db = static_cast<uint8_t>(g.dBlk);
    g.sb = static_cast<uint8_t>(g.sBlk);
    g.drs = static_cast<uint8_t>(g.dBlk << 3);
    g.srs = static_cast<uint8_t>(g.sBlk << 3);
}

__aicore__ __attribute__((always_inline)) inline void PeBalPrimeWaves(
    __gm__ const uint32_t *xg, const PeBalGeom &g,
    int32_t pBeg, int32_t w0P, int32_t w1P, uint32_t recip,
    PeBalWave &bw0, PeBalWave &bw1)
{
    int32_t cr = static_cast<int32_t>((static_cast<uint64_t>(pBeg) * recip) >> 32);
    while (cr > 0 && cr * g.numP > pBeg) {
        --cr;
    }
    int32_t cp = pBeg - cr * g.numP;
    while (cp >= g.numP) {
        ++cr;
        cp -= g.numP;
    }
    int32_t pMid = PeLoadBalWave(xg, 65792u, g, cr, cp, w0P, pBeg, bw0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (w1P > 0) {
        PeLoadBalWave(xg, 82304u, g, cr, cp, w1P, pMid, bw1);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRunBal2w(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask,
    uint64_t geom, uint64_t sched, uint64_t dpack)
{
    int32_t nw = static_cast<int32_t>(sched & 0xFFULL);
    int32_t wid = static_cast<int32_t>(get_block_idx());
    if (wid >= nw) {
        return;
    }
    PeBalGeom g{};
    PeBalParseGeom(geom, g);
    int32_t pUnit = static_cast<int32_t>((sched >> 8) & 0xFFFULL);
    int32_t remU = static_cast<int32_t>((sched >> 20) & 0xFFFULL);
    int32_t baseU = static_cast<int32_t>((sched >> 32) & 0xFFFFFULL);
    int64_t totM = static_cast<int64_t>(dpack & 0xFFFFFFFFULL);
    uint32_t recip = static_cast<uint32_t>(dpack >> 32);
    int32_t uLo = wid * baseU + ((wid < remU) ? wid : remU);
    int32_t uCt = baseU + ((wid < remU) ? 1 : 0);
    int32_t pBeg = uLo * pUnit;
    int32_t pTot = uCt * pUnit;
    int32_t mf = (remU > 0 && remU < nw) ? remU : 0;
    int32_t halfU = uCt >> 1;
    int32_t w0P = (halfU > 0) ? (halfU * pUnit) : pTot;
    int32_t w1P = pTot - w0P;
    PeBalWave bw0{};
    PeBalWave bw1{};
    if (pTot > 0) {
        PeBalPrimeWaves(reinterpret_cast<__gm__ const uint32_t *>(x), g, pBeg, w0P, w1P, recip, bw0, bw1);
    }
    PeEmitMaskSlice(reinterpret_cast<__gm__ uint8_t *>(padMask), 165120u, totM, wid, mf, nw, 1, 4096);
    if (pTot > 0) {
        PeBalRunWaves(reinterpret_cast<__gm__ uint32_t *>(z), g, bw0, bw1, (w1P > 0) ? 2 : 1);
    }
}

#endif

}

#endif

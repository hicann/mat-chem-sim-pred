/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_RING_H
#define QIJI_PE_RING_H

#include "kunit_pe_mask.h"
#include "kunit_pe_sync.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

struct PeRingParams {
    int32_t stepS;
    int32_t patchD;
    int32_t numP;
    int32_t seqL;
    int32_t nw;
    int32_t tg;
    int32_t ns;
    int32_t ah;
    int32_t fw;
    int32_t rbase;
    int32_t rmod;
    int32_t rowOut;
    int32_t dBlk;
    int32_t sBlk;
    int32_t pGrp;
    int32_t pRem;
    int32_t dStep;
    int32_t sStep;
    int32_t tailD;
    int32_t tailS;
    int32_t smask;
    uint8_t db;
    uint8_t sb;
    uint8_t drs;
    uint8_t srs;
};

struct PeRingTileCtx {
    __gm__ const uint32_t *xg;
    __gm__ uint32_t *zg;
    uintptr_t outSt;
    uintptr_t inBase;
    uintptr_t inSt;
    int64_t wr;
    int64_t tailR0;
    int32_t myTail;
    int32_t ntiles;
    int32_t mSl;
    uint16_t fib;
    uint16_t fob;
    uint16_t tib;
    uint16_t tob;
    bool didM;
};

__aicore__ __attribute__((always_inline)) inline void PeRingParse(
    uint64_t geom, uint64_t rcfg, PeRingParams &p)
{
    PeUnpackGeom(geom, p.stepS, p.patchD, p.numP, p.seqL);
    p.nw = static_cast<int32_t>(rcfg & 0xFFULL);
    p.tg = static_cast<int32_t>((rcfg >> 8) & 0xFFFULL);
    p.ns = static_cast<int32_t>((rcfg >> 20) & 0xFULL);
    p.ah = static_cast<int32_t>((rcfg >> 24) & 0xFULL);
    p.fw = static_cast<int32_t>((rcfg >> 28) & 0xFFFFFULL);
    p.rbase = static_cast<int32_t>((rcfg >> 48) & 0xFFULL);
    p.rmod = static_cast<int32_t>((rcfg >> 56) & 0xFFULL);
    p.rowOut = p.numP * p.patchD;
    p.dBlk = p.patchD >> 3;
    p.sBlk = p.stepS >> 3;
    p.db = static_cast<uint8_t>(p.dBlk);
    p.sb = static_cast<uint8_t>(p.sBlk);
    p.drs = static_cast<uint8_t>(p.rowOut >> 3);
    p.srs = static_cast<uint8_t>(p.seqL >> 3);
    p.pGrp = p.numP >> 3;
    p.pRem = p.numP & 7;
    p.dStep = p.patchD << 3;
    p.sStep = p.stepS << 3;
    p.tailD = (p.pGrp << 3) * p.patchD;
    p.tailS = (p.pGrp << 3) * p.stepS;
    p.smask = p.ns - 1;
}

__aicore__ __attribute__((always_inline)) inline void PeRingVcopyGroups(
    __ubuf__ uint32_t *du, __ubuf__ uint32_t *su, uint8_t rep, const PeRingParams &p)
{
    if (p.pGrp <= 0) {
        return;
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    __ubuf__ uint32_t *dc = du;
    __ubuf__ uint32_t *sc = su;
    if (p.dBlk == 2 && p.sBlk == 1) {
        for (int32_t g = 0; g < p.pGrp; ++g) {
            vcopy(dc, sc, rep, 2, 1, p.drs, p.srs);
            vcopy(dc + 8, sc + 8, rep, 2, 1, p.drs, p.srs);
            dc += 128;
            sc += 64;
        }
        return;
    }
    for (int32_t g = 0; g < p.pGrp; ++g) {
        for (int32_t b = 0; b < p.dBlk; ++b) {
            int32_t ln = b << 3;
            vcopy(dc + ln, sc + ln, rep, p.db, p.sb, p.drs, p.srs);
        }
        dc += p.dStep;
        sc += p.sStep;
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRingVcopyTail(
    __ubuf__ uint32_t *du, __ubuf__ uint32_t *su, uint8_t rep, const PeRingParams &p)
{
    if (p.pRem <= 0) {
        return;
    }
    set_mask_norm();
    if (p.pRem == 1 && p.dBlk == 2) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vcopy(du + p.tailD, su + p.tailS, rep, 1, 1, p.drs, p.srs);
        return;
    }
    set_vector_mask(0ULL, (1ULL << (p.pRem << 3)) - 1ULL);
    for (int32_t b = 0; b < p.dBlk; ++b) {
        int32_t ln = b << 3;
        vcopy(du + p.tailD + ln, su + p.tailS + ln, rep, p.db, p.sb, p.drs, p.srs);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRingPrefetchOne(
    const PeRingParams &p, const PeRingTileCtx &ctx, int32_t pf, int32_t psl, int64_t &pfR)
{
    if (pf >= p.ns) {
        PeRingSync::WaitVM2(psl);
    }
    int64_t srcRow = (pf < p.fw) ? pfR : ctx.tailR0;
    uint16_t inBlk = (pf < p.fw) ? ctx.fib : ctx.tib;
    copy_gm_to_ubuf(
        PeUbPtr<uint32_t>(ctx.inBase + static_cast<uintptr_t>(psl) * ctx.inSt),
        ctx.xg + srcRow * p.seqL, 0, 1, inBlk, 0, 0);
    PeRingSync::SetM2V(psl);
    pfR += ctx.wr;
}

__aicore__ __attribute__((always_inline)) inline void PeRingRunLoop(
    const PeRingParams &p, const PeRingTileCtx &ctx, int32_t wid, int64_t pfR)
{
    set_mask_norm();
    int32_t sl = 0;
    int64_t curWr = static_cast<int64_t>(wid) * p.tg;
    for (int32_t ti = 0; ti < ctx.ntiles; ++ti) {
        int32_t pf = ti + p.ah;
        if (pf < ctx.ntiles) {
            PeRingPrefetchOne(p, ctx, pf, (sl + p.ah) & p.smask, pfR);
        }
        PeRingSync::WaitM2V(sl);
        if (ti >= p.ns || (ctx.didM && ti == ctx.mSl)) {
            PeRingSync::WaitM3V(sl);
        }
        int64_t cr = (ti < p.fw) ? curWr : ctx.tailR0;
        uint8_t rep = static_cast<uint8_t>((ti < p.fw) ? p.tg : ctx.myTail);
        uint16_t ob = (ti < p.fw) ? ctx.fob : ctx.tob;
        __ubuf__ uint32_t *su = PeUbPtr<uint32_t>(ctx.inBase + static_cast<uintptr_t>(sl) * ctx.inSt);
        __ubuf__ uint32_t *du = PeUbPtr<uint32_t>(static_cast<uintptr_t>(sl) * ctx.outSt);
        PeRingVcopyGroups(du, su, rep, p);
        PeRingVcopyTail(du, su, rep, p);
        if (ti + p.ns < ctx.ntiles) {
            PeRingSync::SetVM2(sl);
        }
        PeRingSync::FenceVM3(sl);
        copy_ubuf_to_gm(ctx.zg + cr * p.rowOut, du, 0, 1, ob, 0, 0);
        if (ti + p.ns < ctx.ntiles) {
            PeRingSync::SetM3V(sl);
        }
        curWr += ctx.wr;
        sl = (sl + 1) & p.smask;
    }
    if (ctx.didM && ctx.ntiles <= ctx.mSl) {
        PeRingSync::WaitM3V(ctx.mSl);
    }
}

__aicore__ __attribute__((always_inline)) inline int32_t PeRingInitCtx(
    GM_ADDR x, GM_ADDR z, const PeRingParams &p, int32_t wid, PeRingTileCtx &ctx)
{
    ctx.wr = static_cast<int64_t>(p.nw) * p.tg;
    ctx.myTail = p.rbase + ((wid < p.rmod) ? 1 : 0);
    ctx.ntiles = p.fw + ((ctx.myTail > 0) ? 1 : 0);
    ctx.tailR0 = static_cast<int64_t>(p.fw) * ctx.wr +
        static_cast<int64_t>(wid) * p.rbase + ((wid < p.rmod) ? wid : p.rmod);
    ctx.outSt = static_cast<uintptr_t>((((p.tg * p.rowOut) << 2) + 31) & ~31) + 64u;
    ctx.inBase = static_cast<uintptr_t>(((p.ns * static_cast<int32_t>(ctx.outSt)) + 63) & ~63);
    ctx.inSt = static_cast<uintptr_t>((((p.tg * p.seqL) << 2) + 31) & ~31) + 64u;
    ctx.mSl = p.ns - 1;
    ctx.xg = reinterpret_cast<__gm__ const uint32_t *>(x);
    ctx.zg = reinterpret_cast<__gm__ uint32_t *>(z);
    ctx.fib = static_cast<uint16_t>((p.tg * p.seqL) >> 3);
    ctx.fob = static_cast<uint16_t>((p.tg * p.rowOut) >> 3);
    ctx.tib = static_cast<uint16_t>((ctx.myTail * p.seqL) >> 3);
    ctx.tob = static_cast<uint16_t>((ctx.myTail * p.rowOut) >> 3);
    int32_t mCap = static_cast<int32_t>(ctx.outSt - 64u);
    if (mCap > 16384) {
        mCap = 16384;
    }
    mCap &= ~31;
    return (mCap < 32) ? 32 : mCap;
}

__aicore__ __attribute__((always_inline)) inline void PeRunRingCyc(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask,
    uint64_t geom, uint64_t rcfg, int64_t totalRows)
{
    PeRingParams p{};
    PeRingParse(geom, rcfg, p);
    int32_t wid = static_cast<int32_t>(get_block_idx());
    if (wid >= p.nw) {
        return;
    }
    PeRingTileCtx ctx{};
    int32_t mCap = PeRingInitCtx(x, z, p, wid, ctx);
    int64_t pfR = static_cast<int64_t>(wid) * p.tg;
    int32_t prime = (p.ah < ctx.ntiles) ? p.ah : ctx.ntiles;
    for (int32_t k = 0; k < prime; ++k) {
        int64_t srcRow = (k < p.fw) ? pfR : ctx.tailR0;
        copy_gm_to_ubuf(
            PeUbPtr<uint32_t>(ctx.inBase + static_cast<uintptr_t>(k) * ctx.inSt),
            ctx.xg + srcRow * p.seqL, 0, 1, (k < p.fw) ? ctx.fib : ctx.tib, 0, 0);
        PeRingSync::SetM2V(k);
        pfR += ctx.wr;
    }
    int32_t mWf = (p.rmod > 0 && p.rmod < p.nw) ? p.rmod : 0;
    uintptr_t mUb = static_cast<uintptr_t>(ctx.mSl) * ctx.outSt;
    ctx.didM = PeEmitMaskSlice(
        reinterpret_cast<__gm__ uint8_t *>(padMask), mUb, totalRows * p.numP, wid, mWf, p.nw, 1, mCap);
    if (ctx.didM) {
        PeRingSync::SetM3V(ctx.mSl);
    }
    if (ctx.ntiles <= 0) {
        if (ctx.didM) {
            PeRingSync::WaitM3V(ctx.mSl);
        }
        return;
    }
    PeRingRunLoop(p, ctx, wid, pfR);
}

#endif

}

#endif

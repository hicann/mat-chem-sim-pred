/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_PHASE_H
#define QIJI_PE_PHASE_H

#include "kunit_pe_mask.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

struct PePhaseCfg {
    int32_t stepS;
    int32_t patchD;
    int32_t numP;
    int32_t seqL;
    int32_t nw;
    int32_t rChunk;
    int32_t pPh;
    int32_t nPh;
    int64_t totR;
    bool tailM;
};

struct PeBitCursor {
    __ubuf__ uint64_t *b0;
    __ubuf__ uint64_t *b1;
    __ubuf__ uint64_t *b2;
    uint64_t carry;
    uint64_t prev;
    int32_t ow;
    int32_t bp;
    int32_t sh1;
    int32_t rs1;
    int32_t sh2;
    int32_t rs2;
    int32_t nPh;
};

__aicore__ __attribute__((always_inline)) inline void PeEmitBitWord(PeBitCursor &c, uint64_t w)
{
    c.b0[c.ow] = w;
    c.b1[c.ow] = (w << c.sh1) | (c.prev >> c.rs1);
    if (c.nPh == 3) {
        c.b2[c.ow] = (w << c.sh2) | (c.prev >> c.rs2);
    }
    c.prev = w;
    ++c.ow;
}

__aicore__ __attribute__((always_inline)) inline int32_t PeBuildBitsLongPair3(
    PeBitCursor &c, int32_t r0, int32_t seqL, uint64_t bmLo, uint64_t bmHi)
{
    int32_t hiBits = seqL - 64;
    int32_t pairRem = (seqL << 1) - 192;
    if (pairRem < 0 || pairRem >= 64) {
        return 0;
    }
    uint64_t bmLo1 = bmLo >> 1;
    uint64_t bmHi1 = bmHi >> 1;
    uint64_t t0 = bmLo;
    uint64_t t1 = bmHi | (bmLo << hiBits);
    uint64_t t2 = (bmLo1 >> (63 - hiBits)) | (bmHi << hiBits);
    uint64_t t3 = bmHi1 >> (63 - hiBits);
    uint64_t t0s = t0 >> 1;
    uint64_t t1s = t1 >> 1;
    uint64_t t2s = t2 >> 1;
    uint64_t t3s = t3 >> 1;
    int32_t r = 0;
    for (; r + 1 < r0; r += 2) {
        int32_t inv = 63 - c.bp;
        uint64_t w0 = c.carry | (t0 << c.bp);
        uint64_t w1 = (t0s >> inv) | (t1 << c.bp);
        uint64_t w2 = (t1s >> inv) | (t2 << c.bp);
        PeEmitBitWord(c, w0);
        PeEmitBitWord(c, w1);
        PeEmitBitWord(c, w2);
        uint64_t c3 = (t2s >> inv) | (t3 << c.bp);
        int32_t np = c.bp + pairRem;
        if (np >= 64) {
            PeEmitBitWord(c, c3);
            c.carry = t3s >> inv;
            c.bp = np - 64;
        } else {
            c.carry = c3;
            c.bp = np;
        }
    }
    return r;
}

__aicore__ __attribute__((always_inline)) inline void PeBuildBitsLongRem(
    PeBitCursor &c, int32_t rStart, int32_t r0, int32_t seqL, uint64_t bmLo, uint64_t bmHi)
{
    uint64_t bmLo1 = bmLo >> 1;
    uint64_t bmHi1 = bmHi >> 1;
    int32_t hiBits = seqL - 64;
    for (int32_t r = rStart; r < r0; ++r) {
        PeEmitBitWord(c, c.carry | (bmLo << c.bp));
        int32_t inv = 63 - c.bp;
        uint64_t hiP = (bmLo1 >> inv) | (bmHi << c.bp);
        int32_t np = c.bp + hiBits;
        if (np >= 64) {
            PeEmitBitWord(c, hiP);
            c.carry = bmHi1 >> inv;
            c.bp = np - 64;
        } else {
            c.carry = hiP;
            c.bp = np;
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void PeBuildBitsShort(
    PeBitCursor &c, int32_t r0, int32_t seqL, uint64_t bmLo)
{
    uint64_t bmLo1 = bmLo >> 1;
    for (int32_t r = 0; r < r0; ++r) {
        c.carry |= (bmLo << c.bp);
        int32_t np = c.bp + seqL;
        if (np >= 64) {
            PeEmitBitWord(c, c.carry);
            c.carry = bmLo1 >> (63 - c.bp);
            c.bp = np - 64;
        } else {
            c.bp = np;
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void PeBuildPhaseMasks(
    const PePhaseCfg &cfg, int32_t r0, uint64_t bmLo, uint64_t bmHi)
{
    PeBitCursor c{};
    c.b0 = PeUbPtr<uint64_t>(176128u);
    c.b1 = PeUbPtr<uint64_t>(178176u);
    c.b2 = PeUbPtr<uint64_t>(180224u);
    c.sh1 = cfg.stepS;
    c.rs1 = 64 - c.sh1;
    c.sh2 = (cfg.nPh == 3) ? (cfg.stepS << 1) : 1;
    c.rs2 = 64 - c.sh2;
    c.nPh = cfg.nPh;
    if (cfg.seqL > 64) {
        int32_t r = (cfg.nPh == 3) ? PeBuildBitsLongPair3(c, r0, cfg.seqL, bmLo, bmHi) : 0;
        PeBuildBitsLongRem(c, r, r0, cfg.seqL, bmLo, bmHi);
    } else {
        PeBuildBitsShort(c, r0, cfg.seqL, bmLo);
    }
    if (c.bp > 0) {
        PeEmitBitWord(c, c.carry);
    }
    c.b0[c.ow] = 0ULL;
    c.b1[c.ow] = c.prev >> c.rs1;
    if (c.nPh == 3) {
        c.b2[c.ow] = c.prev >> c.rs2;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

__aicore__ __attribute__((always_inline)) inline void PeScatterPhaseD1P3(
    __ubuf__ uint32_t *outUb, int32_t totPp)
{
    set_mask_norm();
    int32_t n8 = totPp >> 3;
    int32_t r8 = totPp & 7;
    if (n8 > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t rep = static_cast<uint8_t>(n8);
        vcopy(outUb, PeUbPtr<uint32_t>(114688u), rep, 3, 1, 24, 8);
        vcopy(outUb + 8, PeUbPtr<uint32_t>(135168u), rep, 3, 1, 24, 8);
        vcopy(outUb + 16, PeUbPtr<uint32_t>(155648u), rep, 3, 1, 24, 8);
    }
    if (r8 > 0) {
        set_vector_mask(0ULL, (1ULL << (r8 << 3)) - 1ULL);
        int32_t so = n8 << 6;
        int32_t doff = so * 3;
        vcopy(outUb + doff, PeUbPtr<uint32_t>(114688u) + so, 1, 3, 1, 0, 0);
        vcopy(outUb + doff + 8, PeUbPtr<uint32_t>(135168u) + so, 1, 3, 1, 0, 0);
        vcopy(outUb + doff + 16, PeUbPtr<uint32_t>(155648u) + so, 1, 3, 1, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeScatterPhaseGen(
    __ubuf__ uint32_t *outUb, int32_t totPp, int32_t patchD, int32_t dBlk, int32_t nPh)
{
    set_mask_norm();
    int32_t n8 = totPp >> 3;
    int32_t r8 = totPp & 7;
    uint8_t db = static_cast<uint8_t>(nPh * dBlk);
    uint8_t sb = static_cast<uint8_t>(dBlk);
    uint8_t drs = static_cast<uint8_t>((nPh * dBlk) << 3);
    uint8_t srs = static_cast<uint8_t>(dBlk << 3);
    if (n8 > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t rep = static_cast<uint8_t>(n8);
        for (int32_t ph = 0; ph < nPh; ++ph) {
            __ubuf__ uint32_t *sp = PeUbPtr<uint32_t>(114688u + static_cast<uintptr_t>(ph) * 20480u);
            for (int32_t b = 0; b < dBlk; ++b) {
                vcopy(outUb + ((ph * dBlk + b) << 3), sp + (b << 3), rep, db, sb, drs, srs);
            }
        }
    }
    if (r8 > 0) {
        set_vector_mask(0ULL, (1ULL << (r8 << 3)) - 1ULL);
        int32_t so = (n8 << 3) * patchD;
        int32_t doff = so * nPh;
        for (int32_t ph = 0; ph < nPh; ++ph) {
            __ubuf__ uint32_t *sp = PeUbPtr<uint32_t>(114688u + static_cast<uintptr_t>(ph) * 20480u) + so;
            for (int32_t b = 0; b < dBlk; ++b) {
                vcopy(outUb + doff + ((ph * dBlk + b) << 3), sp + (b << 3), 1, db, sb, 0, 0);
            }
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void PeExecPhaseWaves(
    __gm__ uint32_t *zg, const PePhaseCfg &cfg, int64_t rLo, int32_t r0, int32_t r1)
{
    int32_t dBlk = cfg.patchD >> 3;
    int32_t rowOut = cfg.numP * cfg.patchD;
    int32_t nWaves = (r1 > 0) ? 2 : 1;
    for (int32_t w = 0; w < nWaves; ++w) {
        if (w == 0) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        int32_t nr = (w == 0) ? r0 : r1;
        uintptr_t inOff = (w == 0) ? 0u : 24576u;
        __ubuf__ uint32_t *outUb = PeUbPtr<uint32_t>((w == 0) ? 49152u : 81920u);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(nr * cfg.seqL));
        vreducev2(PeUbPtr<uint32_t>(114688u), PeUbPtr<uint32_t>(inOff), PeUbPtr<uint32_t>(176128u), 1, 1, 0, 8, 0);
        vreducev2(PeUbPtr<uint32_t>(135168u), PeUbPtr<uint32_t>(inOff), PeUbPtr<uint32_t>(178176u), 1, 1, 0, 8, 0);
        if (cfg.nPh == 3) {
            vreducev2(PeUbPtr<uint32_t>(155648u), PeUbPtr<uint32_t>(inOff), PeUbPtr<uint32_t>(180224u), 1, 1, 0, 8, 0);
        }
        pipe_barrier(PIPE_V);
        set_mask_norm();
        if (dBlk == 1 && cfg.nPh == 3) {
            PeScatterPhaseD1P3(outUb, nr * cfg.pPh);
        } else {
            PeScatterPhaseGen(outUb, nr * cfg.pPh, cfg.patchD, dBlk, cfg.nPh);
        }
        if (w == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        }
        int64_t rCur = (w == 0) ? rLo : (rLo + r0);
        copy_ubuf_to_gm(
            zg + rCur * rowOut, outUb, 0, 1, static_cast<uint16_t>((nr * rowOut) >> 3), 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void PeRunPhaseVred(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask,
    uint64_t geom, uint64_t pcfg, uint64_t bmLo, uint64_t bmHi)
{
    PePhaseCfg cfg{};
    PeUnpackGeom(geom, cfg.stepS, cfg.patchD, cfg.numP, cfg.seqL);
    cfg.tailM = ((pcfg & 1ULL) != 0ULL);
    cfg.nw = static_cast<int32_t>((pcfg >> 1) & 0x7FULL);
    cfg.totR = static_cast<int64_t>((pcfg >> 8) & 0xFFFFFFULL);
    cfg.rChunk = static_cast<int32_t>((pcfg >> 32) & 0x7FFFULL);
    cfg.pPh = static_cast<int32_t>((pcfg >> 47) & 0xFFULL);
    cfg.nPh = static_cast<int32_t>((pcfg >> 55) & 0x3ULL);
    int32_t wid = static_cast<int32_t>(get_block_idx());
    if (wid >= cfg.nw) {
        return;
    }
    int64_t rLo = static_cast<int64_t>(wid) * cfg.rChunk;
    int64_t rHi = rLo + cfg.rChunk;
    if (rHi > cfg.totR) {
        rHi = cfg.totR;
    }
    int32_t myR = (rHi > rLo) ? static_cast<int32_t>(rHi - rLo) : 0;
    int32_t r0 = (myR + 1) >> 1;
    int32_t r1 = myR - r0;
    __gm__ const uint32_t *xg = reinterpret_cast<__gm__ const uint32_t *>(x);
    if (r0 > 0) {
        PeLoadU32(PeUbPtr<uint32_t>(0u), xg + rLo * cfg.seqL, r0 * cfg.seqL);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    if (r1 > 0) {
        PeLoadU32(PeUbPtr<uint32_t>(24576u), xg + (rLo + r0) * cfg.seqL, r1 * cfg.seqL);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (r0 > 0) {
        PeBuildPhaseMasks(cfg, r0, bmLo, bmHi);
        PeExecPhaseWaves(reinterpret_cast<__gm__ uint32_t *>(z), cfg, rLo, r0, r1);
    }
    PeEmitMaskSlice(
        reinterpret_cast<__gm__ uint8_t *>(padMask), 182272u,
        cfg.totR * cfg.numP, wid, cfg.tailM ? (cfg.nw - 1) : 0, cfg.nw, 1, 13312);
}

#endif

}

#endif

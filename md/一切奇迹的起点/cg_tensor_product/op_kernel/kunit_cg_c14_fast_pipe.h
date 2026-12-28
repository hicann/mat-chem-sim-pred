/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_FAST_PIPE_H
#define QIJI_KUNIT_CG_C14_FAST_PIPE_H

#include "kunit_cg_c14_fast_mbuild.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

struct C14FastPlan {
    int64_t blkR[64];
    int32_t blkM[64];
    int32_t blkSab[64];
    int32_t blkT0[64];
    int32_t nBlks;
    int64_t tlR[96];
    int32_t tlM[96];
    __gm__ float* tlDst[96];
    int8_t tlWait[96];
    int8_t tlSig[96];
    int8_t tlDrain[96];
    int32_t nt;
};

struct C14FastFlatState {
    int32_t locCnt[32];
    uint16_t rawR[kFastFlatCap];
    int8_t rawO[kFastFlatCap];
    int32_t rawN;
    int32_t localOvf;
};

__aicore__ inline void AppendFastSubTiles(
    const C14FastLayout& lay, __gm__ float* gmBuf, int64_t r0, int32_t myOff, int32_t myLen,
    int32_t dbl, int32_t slot, int64_t mi, C14FastPlan& plan) {
    for (int32_t lo = 0; lo < myLen; lo += 64) {
        const int32_t mSub = ((myLen - lo) < 64) ? (myLen - lo) : 64;
        plan.tlR[plan.nt] = r0 + myOff + lo;
        plan.tlM[plan.nt] = mSub;
        plan.tlDst[plan.nt] = gmBuf + static_cast<int64_t>(myOff + lo) * lay.g.kPad;
        plan.tlWait[plan.nt] = (dbl != 0 && lo == 0 && mi >= 2)
            ? static_cast<int8_t>(2 + slot) : static_cast<int8_t>(-1);
        plan.tlSig[plan.nt] = (lo + 64 >= myLen)
            ? static_cast<int8_t>(slot) : static_cast<int8_t>(-1);
        plan.tlDrain[plan.nt] = (dbl == 0 && lo + 64 >= myLen)
            ? static_cast<int8_t>(1) : static_cast<int8_t>(0);
        ++plan.nt;
    }
}

__aicore__ inline void AppendFastStageTiles(
    const C14FastLayout& lay, int32_t s, C14FastPlan& plan, int32_t& sabWp) {
    const int32_t mega = lay.stMega[s];
    const int32_t dbl = lay.stDbl[s];
    __gm__ float* bufs[2] = {lay.stBuf0[s], lay.stBuf1[s]};
    int64_t mi = 0;
    for (int64_t r0 = lay.stBeg[s]; r0 < lay.stEnd[s]; r0 += mega, ++mi) {
        const int32_t mTot = ((lay.stEnd[s] - r0) < mega)
            ? static_cast<int32_t>(lay.stEnd[s] - r0) : mega;
        const int32_t slot = (dbl != 0) ? static_cast<int32_t>(mi & 1LL) : 0;
        const int32_t hTot = (mTot >> 1) & ~7;
        const int32_t myOff = (lay.g.sub == 0) ? 0 : hTot;
        const int32_t myLen = (lay.g.sub == 0) ? hTot : (mTot - hTot);
        plan.blkR[plan.nBlks] = r0 + myOff;
        plan.blkM[plan.nBlks] = myLen;
        plan.blkSab[plan.nBlks] = sabWp;
        plan.blkT0[plan.nBlks] = plan.nt;
        sabWp += myLen;
        ++plan.nBlks;
        AppendFastSubTiles(lay, bufs[slot], r0, myOff, myLen, dbl, slot, mi, plan);
    }
    if (dbl != 0 && plan.nt > 0) {
        plan.tlDrain[plan.nt - 1] = (mi >= 2)
            ? static_cast<int8_t>(2) : ((mi == 1) ? static_cast<int8_t>(1) : static_cast<int8_t>(0));
    }
}

__aicore__ inline void BuildC14FastPlan(const C14FastLayout& lay, C14FastPlan& plan) {
    plan.nBlks = 0;
    plan.nt = 0;
    int32_t sabWp = 0;
    for (int32_t s = 0; s < kFastStages; ++s) {
        if (lay.stEnd[s] > lay.stBeg[s]) {
            AppendFastStageTiles(lay, s, plan, sabWp);
        }
    }
}

__aicore__ inline void C14FastPrefetchTile(
    const CgKernelArgs& args, int32_t slot, int64_t rSub, int32_t mSub) {
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(slot == 0 ? 16384ULL : 18432ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(slot == 0 ? 20480ULL : 22528ULL);
    const uint32_t abBytes = static_cast<uint32_t>(mSub * 28);
    CopyGmToUbAuto(uaRaw, args.a + rSub * 7, rSub * 28LL, abBytes);
    CopyGmToUbAuto(ubRaw, args.b + rSub * 7, rSub * 28LL, abBytes);
    set_flag(PIPE_MTE2, PIPE_V, (slot == 0) ? EVENT_ID0 : EVENT_ID1);
}

__aicore__ inline void C14FastBuildTileOuter(
    int32_t cur, int32_t mSub, int32_t t) {
    const event_t ev01 = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t ev23 = (cur == 0) ? EVENT_ID2 : EVENT_ID3;
    wait_flag(PIPE_MTE2, PIPE_V, ev01);
    if (t >= 2) {
        wait_flag(PIPE_MTE3, PIPE_V, ev23);
    }
    __ubuf__ uint32_t* up8Off = reinterpret_cast<__ubuf__ uint32_t*>(14336ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 16384ULL : 18432ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 20480ULL : 22528ULL);
    __ubuf__ float* uaPad8 = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 24576ULL : 26624ULL);
    __ubuf__ float* ubPad8 = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 28672ULL : 30720ULL);
    __ubuf__ float* uaBrc = reinterpret_cast<__ubuf__ float*>(32768ULL);
    __ubuf__ float* uabNd = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 49152ULL : 65536ULL);

    const uint8_t rep8 = static_cast<uint8_t>((mSub + 7) >> 3);
    SetNormMask(-1ULL, -1ULL);
    const uint32_t baseA = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uaRaw));
    const uint32_t baseB = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ubRaw));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(uaPad8), up8Off, baseA, 8, rep8);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubPad8), up8Off, baseB, 8, rep8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uaBrc), reinterpret_cast<__ubuf__ uint32_t*>(uaRaw),
          1, 8, static_cast<uint8_t>((mSub * 7 + 7) >> 3));
    set_flag(PIPE_V, PIPE_MTE2, ev01);
    pipe_barrier(PIPE_V);
    for (int32_t m1 = 0; m1 < 7; ++m1) {
        vmul(uabNd + m1 * 8, uaBrc + m1 * 8, ubPad8, rep8, 7, 7, 1, 56, 56, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, ev23);
}

__aicore__ inline void C14FastStoreAndSyncTile(
    const C14FastLayout& lay, const C14FastPlan& plan, int32_t t, int32_t cur) {
    __ubuf__ float* uabNd = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 49152ULL : 65536ULL);
    if (plan.tlWait[t] >= 0) {
        CrossWait(static_cast<uint8_t>(plan.tlWait[t]));
    }
    const event_t ev23 = (cur == 0) ? EVENT_ID2 : EVENT_ID3;
    wait_flag(PIPE_V, PIPE_MTE3, ev23);
    copy_ubuf_to_gm(plan.tlDst[t], uabNd, 0, 1,
                    CeilBlocks32(static_cast<uint32_t>(plan.tlM[t] * lay.g.kPad * 4)), 0, 0);
    if (plan.tlSig[t] >= 0) {
        CrossSetMte3(static_cast<uint8_t>(plan.tlSig[t]));
    }
    set_flag(PIPE_MTE3, PIPE_V, ev23);
    if (plan.tlDrain[t] == 1) {
        CrossWait(2);
    } else if (plan.tlDrain[t] == 2) {
        CrossWait(2);
        CrossWait(3);
    }
}

__aicore__ inline void C14FastSabAndStoreTile(
    const C14FastLayout& lay, const C14FastPlan& plan, int32_t t, int32_t cur, int32_t& curSabWp) {
    __ubuf__ float* uaPad8 = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 24576ULL : 26624ULL);
    __ubuf__ float* ubPad8 = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 28672ULL : 30720ULL);
    __ubuf__ float* usTmp0 = reinterpret_cast<__ubuf__ float*>(81920ULL);
    __ubuf__ float* usTmp1 = reinterpret_cast<__ubuf__ float*>(83968ULL);
    __ubuf__ float* uAllSab = reinterpret_cast<__ubuf__ float*>(163840ULL);
    __ubuf__ float* uMaxTl = reinterpret_cast<__ubuf__ float*>(176128ULL);
    __ubuf__ float* uSabScr = reinterpret_cast<__ubuf__ float*>(180224ULL);
    const int32_t mSub = plan.tlM[t];
    const uint8_t rep8 = static_cast<uint8_t>((mSub + 7) >> 3);
    __ubuf__ float* sd = uAllSab + curSabWp;
    vmul(usTmp0, uaPad8, uaPad8, rep8, 1, 1, 1, 8, 8, 8);
    vmul(usTmp1, ubPad8, ubPad8, rep8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcgadd(sd, usTmp0, rep8, 1, 1, 8);
    vcgadd(uSabScr, usTmp1, rep8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vmul(sd, sd, uSabScr, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (mSub == 64) {
        vcmax(uMaxTl + t * 8, sd, 1, 1, 1, 8, ONLY_VALUE);
    } else {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(mSub));
        vcmax(uMaxTl + t * 8, sd, 1, 1, 1, 8, ONLY_VALUE);
        SetNormMask(-1ULL, -1ULL);
    }
    curSabWp += mSub;
    C14FastStoreAndSyncTile(lay, plan, t, cur);
}

__aicore__ inline void C14FastRunAbProducer(
    const CgKernelArgs& args, const C14FastLayout& lay, const C14FastPlan& plan) {
    if (plan.nt <= 0) {
        return;
    }
    C14FastPrefetchTile(args, 0, plan.tlR[0], plan.tlM[0]);
    int32_t curSabWp = 0;
    for (int32_t t = 0; t < plan.nt; ++t) {
        const int32_t cur = t & 1;
        const int32_t nxt = 1 - cur;
        if (t + 1 < plan.nt) {
            if (t >= 1) {
                wait_flag(PIPE_V, PIPE_MTE2, (nxt == 0) ? EVENT_ID0 : EVENT_ID1);
            }
            C14FastPrefetchTile(args, nxt, plan.tlR[t + 1], plan.tlM[t + 1]);
        }
        C14FastBuildTileOuter(cur, plan.tlM[t], t);
        C14FastSabAndStoreTile(lay, plan, t, cur, curSabWp);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (plan.nt >= 2) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    if (plan.nt >= 2) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }
}

__aicore__ inline C14TailEvalBufs MakeC14FastTailBufs() {
    C14TailEvalBufs tb;
    tb.uMNd = reinterpret_cast<__ubuf__ float*>(4352ULL);
    tb.up8Off = reinterpret_cast<__ubuf__ uint32_t*>(14336ULL);
    tb.uaRaw0 = reinterpret_cast<__ubuf__ float*>(16384ULL);
    tb.ubRaw0 = reinterpret_cast<__ubuf__ float*>(20480ULL);
    tb.uaPad8 = reinterpret_cast<__ubuf__ float*>(24576ULL);
    tb.ubPad8 = reinterpret_cast<__ubuf__ float*>(28672ULL);
    tb.uaBrc = reinterpret_cast<__ubuf__ float*>(32768ULL);
    tb.uabNd0 = reinterpret_cast<__ubuf__ float*>(49152ULL);
    tb.udot = reinterpret_cast<__ubuf__ float*>(118784ULL);
    tb.ud8 = reinterpret_cast<__ubuf__ float*>(151552ULL);
    tb.uoutSc = reinterpret_cast<__ubuf__ float*>(86016ULL);
    tb.usab0 = reinterpret_cast<__ubuf__ float*>(180224ULL);
    tb.usTmp0 = reinterpret_cast<__ubuf__ float*>(81920ULL);
    tb.usTmp1 = reinterpret_cast<__ubuf__ float*>(83968ULL);
    tb.ucmpM = reinterpret_cast<__ubuf__ uint64_t*>(94208ULL);
    return tb;
}

__aicore__ inline void C14FastPushFlat(C14FastFlatState& fs, int32_t o, uint16_t encRow) {
    if (fs.rawN < kFastFlatCap) {
        fs.rawR[fs.rawN] = encRow;
        fs.rawO[fs.rawN] = static_cast<int8_t>(o);
        ++fs.rawN;
    } else {
        fs.localOvf = 1;
    }
    fs.locCnt[o]++;
}

__aicore__ inline void C14FastTailChunkEval(
    const CgKernelArgs& args, int64_t r, int32_t rows, __ubuf__ float* uoDst,
    bool storeGm, uint16_t encBase, float maxWl2Sq, C14FastFlatState& fs) {
    const C14TailEvalBufs tb = MakeC14FastTailBufs();
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    const uint8_t nw2 = C14TailDotAndCmp(args, tb, r, rows, uoDst, 32, storeGm, maxWl2Sq);
    for (int32_t w = 0; w < static_cast<int32_t>(nw2); ++w) {
        uint64_t bits = tb.ucmpM[w];
        while (bits != 0ULL) {
            const int32_t bi = __builtin_ctzll(bits);
            bits &= (bits - 1ULL);
            const int32_t idx = (w << 6) + bi;
            const int32_t lr = idx >> 5;
            const int32_t o = idx & 31;
            if (lr < rows && o < args.width && tb.uoutSc[idx] < tb.usab0[lr] * uWl2Sq[o]) {
                C14FastPushFlat(fs, o, static_cast<uint16_t>(encBase + lr));
            }
        }
    }
    if (storeGm) {
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void C14FastRunTails(
    const CgKernelArgs& args, const C14FastLayout& lay, float maxWl2Sq, C14FastFlatState& fs) {
    __ubuf__ float* uoRow = reinterpret_cast<__ubuf__ float*>(65536ULL);
    __ubuf__ float* ud8 = reinterpret_cast<__ubuf__ float*>(151552ULL);
    __ubuf__ float* uoP3 = reinterpret_cast<__ubuf__ float*>(159744ULL);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(ud8, zeroVal, 16, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    const int64_t tTot = lay.rEnd - lay.rCubeEnd;
    const int64_t tH = (tTot + 1LL) >> 1;
    const int64_t tr0 = lay.rCubeEnd + static_cast<int64_t>(lay.g.sub) * tH;
    int64_t tr1 = tr0 + tH;
    if (tr1 > lay.rEnd) {
        tr1 = lay.rEnd;
    }
    for (int64_t r = tr0; r < tr1; r += 64LL) {
        const int32_t rows = ((tr1 - r) < 64LL) ? static_cast<int32_t>(tr1 - r) : 64;
        const uint16_t baseRel = static_cast<uint16_t>(r - lay.rStart);
        C14FastTailChunkEval(args, r, rows, uoRow, true, baseRel, maxWl2Sq, fs);
    }
    if (lay.useGlobEx) {
        const int64_t gPer = SafeCeilDiv64(lay.globTail, static_cast<int64_t>(lay.g.naiv));
        const int64_t gr0 = lay.bnMain + lay.g.vid * gPer;
        int64_t gr1 = gr0 + gPer;
        if (gr1 > args.bn) {
            gr1 = args.bn;
        }
        const int32_t rows = (gr1 > gr0) ? static_cast<int32_t>(gr1 - gr0) : 0;
        if (rows > 0) {
            const uint16_t p3Base = static_cast<uint16_t>(0x8000u | static_cast<uint32_t>(gr0 - lay.bnMain));
            C14FastTailChunkEval(args, gr0, rows, uoP3, false, p3Base, maxWl2Sq, fs);
        }
    }
}

#endif

}

#endif

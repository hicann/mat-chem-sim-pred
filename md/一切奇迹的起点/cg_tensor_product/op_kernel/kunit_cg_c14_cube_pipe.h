/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_CUBE_PIPE_H
#define QIJI_KUNIT_CG_C14_CUBE_PIPE_H

#include "kunit_cg_c14_cube_mbuild.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

struct C14CubeBinState {
    int32_t myCnt[32];
    int32_t localOvf;
};

__aicore__ inline C14TailEvalBufs MakeC14CubeTailBufs() {
    C14TailEvalBufs tb;
    tb.uMNd = reinterpret_cast<__ubuf__ float*>(4352ULL);
    tb.up8Off = reinterpret_cast<__ubuf__ uint32_t*>(12544ULL);
    tb.uaRaw0 = reinterpret_cast<__ubuf__ float*>(20736ULL);
    tb.ubRaw0 = reinterpret_cast<__ubuf__ float*>(24832ULL);
    tb.uaPad8 = reinterpret_cast<__ubuf__ float*>(28928ULL);
    tb.ubPad8 = reinterpret_cast<__ubuf__ float*>(33024ULL);
    tb.uaBrc = reinterpret_cast<__ubuf__ float*>(37120ULL);
    tb.uabNd0 = reinterpret_cast<__ubuf__ float*>(53504ULL);
    tb.udot = reinterpret_cast<__ubuf__ float*>(108544ULL);
    tb.ud8 = reinterpret_cast<__ubuf__ float*>(141312ULL);
    tb.uoutSc = reinterpret_cast<__ubuf__ float*>(86272ULL);
    tb.usab0 = reinterpret_cast<__ubuf__ float*>(102656ULL);
    tb.usTmp0 = reinterpret_cast<__ubuf__ float*>(103680ULL);
    tb.usTmp1 = reinterpret_cast<__ubuf__ float*>(105728ULL);
    tb.ucmpM = reinterpret_cast<__ubuf__ uint64_t*>(107776ULL);
    return tb;
}

__aicore__ inline void C14CubePushBin(
    __ubuf__ uint16_t* uLocBins, C14CubeBinState& st, int32_t o, uint16_t rowRel) {
    const int32_t c = st.myCnt[o];
    if (c < kCubeBinCap) {
        uLocBins[o * kCubeBinCap + c] = rowRel;
    } else {
        st.localOvf = 1;
    }
    st.myCnt[o] = c + 1;
}

__aicore__ inline void C14CubeScanScreenWord(
    uint64_t bits, int32_t w, int32_t ne, int32_t width, uint16_t baseRel,
    __ubuf__ const float* uoutSc, __ubuf__ const float* psab,
    __ubuf__ uint16_t* uLocBins, C14CubeBinState& st) {
    while (bits != 0ULL) {
        const int32_t bi = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        const int32_t idx = (w << 6) + bi;
        if (idx >= ne) {
            break;
        }
        const int32_t lr = C14IdxToLocalRow(idx, width);
        if (uoutSc[idx] < psab[lr]) {
            C14CubePushBin(uLocBins, st, idx - lr * width, static_cast<uint16_t>(baseRel + lr));
        }
    }
}

__aicore__ inline void C14CubeScreenRows(
    const CgKernelArgs& args, int64_t rStart, int64_t pr0, int32_t pm,
    __ubuf__ const float* psab, float maxSab, C14CubeBinState& st) {
    __ubuf__ uint16_t* uLocBins = reinterpret_cast<__ubuf__ uint16_t*>(18688ULL);
    __ubuf__ float* uoutSc = reinterpret_cast<__ubuf__ float*>(86272ULL);
    __ubuf__ float* uInvWl2 = reinterpret_cast<__ubuf__ float*>(94464ULL);
    __ubuf__ uint64_t* ucmpM = reinterpret_cast<__ubuf__ uint64_t*>(107776ULL);
    const int32_t ne = pm * args.width;
    const uint8_t nw = static_cast<uint8_t>((ne + 63) >> 6);
    CopyGmToUbAuto(uoutSc, args.out + pr0 * args.width, pr0 * args.width * 4LL, static_cast<uint32_t>(ne * 4));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    SetNormMask(-1ULL, -1ULL);
    vmul(uoutSc, uoutSc, uoutSc, nw, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(uoutSc, uoutSc, uInvWl2, nw, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    float thrVal = maxSab;
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(ucmpM), uoutSc, thrVal, nw, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    const uint16_t baseRel = static_cast<uint16_t>(pr0 - rStart);
    for (int32_t w = 0; w < static_cast<int32_t>(nw); ++w) {
        C14CubeScanScreenWord(ucmpM[w], w, ne, args.width, baseRel, uoutSc, psab, uLocBins, st);
    }
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
}

__aicore__ inline float C14CubeProduceSubTile(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    int32_t cur, int64_t rSub, int32_t mSub, __gm__ float* gmDst,
    bool& usedV2, bool& usedM3) {
    __ubuf__ uint32_t* up8Off = reinterpret_cast<__ubuf__ uint32_t*>(12544ULL);
    __ubuf__ float* uaRaw = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 20736ULL : 22784ULL);
    __ubuf__ float* ubRaw = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 24832ULL : 26880ULL);
    __ubuf__ float* uaPad8 = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 28928ULL : 30976ULL);
    __ubuf__ float* ubPad8 = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 33024ULL : 35072ULL);
    __ubuf__ float* uaBrc = reinterpret_cast<__ubuf__ float*>(37120ULL);
    __ubuf__ float* uabNd = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 53504ULL : 69888ULL);
    __ubuf__ float* usab = reinterpret_cast<__ubuf__ float*>(cur == 0 ? 102656ULL : 103168ULL);
    __ubuf__ float* usTmp0 = reinterpret_cast<__ubuf__ float*>(103680ULL);
    __ubuf__ float* usTmp1 = reinterpret_cast<__ubuf__ float*>(105728ULL);
    const event_t ev01 = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t ev23 = (cur == 0) ? EVENT_ID2 : EVENT_ID3;
    if (usedV2) {
        wait_flag(PIPE_V, PIPE_MTE2, ev01);
        usedV2 = false;
    }
    const uint32_t abBytes = static_cast<uint32_t>(mSub * 28);
    CopyGmToUbAuto(uaRaw, args.a + rSub * 7, rSub * 28LL, abBytes);
    CopyGmToUbAuto(ubRaw, args.b + rSub * 7, rSub * 28LL, abBytes);
    set_flag(PIPE_MTE2, PIPE_V, ev01);
    wait_flag(PIPE_MTE2, PIPE_V, ev01);
    if (usedM3) {
        wait_flag(PIPE_MTE3, PIPE_V, ev23);
        usedM3 = false;
    }
    C14BuildOuter7x7(uaRaw, ubRaw, uaPad8, ubPad8, uaBrc, uabNd, up8Off, mSub);
    set_flag(PIPE_V, PIPE_MTE3, ev23);
    wait_flag(PIPE_V, PIPE_MTE3, ev23);
    copy_ubuf_to_gm(gmDst, uabNd, 0, 1, CeilBlocks32(static_cast<uint32_t>(mSub * lay.g.kPad * 4)), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, ev23);
    usedM3 = true;
    return C14ComputeSabAndMax(uaPad8, ubPad8, usTmp0, usTmp1, usab, usab + 64, mSub);
}

__aicore__ inline void C14CubeDrainMainPipe(
    const C14CubeLayout& lay, int64_t ti, const bool usedV2[2], const bool usedM3[2]) {
    if (ti >= 2) {
        CrossWait(2);
        CrossWait(3);
    } else if (ti == 1) {
        CrossWait(2);
    }
    if (usedV2[0]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    if (usedV2[1]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    if (usedM3[0]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    if (usedM3[1]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }
    if (lay.rC1End > lay.rStart) {
        CrossWait(6);
    }
}

__aicore__ inline void C14CubeWaitAndScreenSlot(
    const CgKernelArgs& args, int64_t rStart, int32_t slot, int64_t pr0, int32_t pm,
    __ubuf__ const float* psab, float maxSab, bool signalV2, bool& usedV2Slot, C14CubeBinState& st) {
    CrossWait(static_cast<uint8_t>(4 + slot));
    if (pm > 0) {
        C14CubeScreenRows(args, rStart, pr0, pm, psab, maxSab, st);
    }
    if (signalV2) {
        set_flag(PIPE_V, PIPE_MTE2, (slot == 0) ? EVENT_ID0 : EVENT_ID1);
        usedV2Slot = true;
    }
}

__aicore__ inline void C14CubeRunMainPipe(
    const CgKernelArgs& args, const C14CubeLayout& lay, C14CubeBinState& st) {
    constexpr int32_t kHalfM = kCubeMTile >> 1;
    int64_t ti = 0;
    bool usedM3[2] = {false, false};
    bool usedV2[2] = {false, false};
    int64_t prevRsub[2] = {0, 0};
    int32_t prevMsub[2] = {0, 0};
    float prevMaxSab[2] = {0.0f, 0.0f};
    __ubuf__ float* usabB[2] = {
        reinterpret_cast<__ubuf__ float*>(102656ULL),
        reinterpret_cast<__ubuf__ float*>(103168ULL)
    };
    for (int64_t r0 = lay.rStart; r0 < lay.rC1End; r0 += kCubeMTile, ++ti) {
        const int32_t cur = static_cast<int32_t>(ti & 1LL);
        const int32_t mCur = ((lay.rC1End - r0) < kCubeMTile)
            ? static_cast<int32_t>(lay.rC1End - r0) : kCubeMTile;
        const int64_t rSub = r0 + static_cast<int64_t>(lay.g.sub) * kHalfM;
        int32_t mSub = mCur - lay.g.sub * kHalfM;
        mSub = (mSub < 0) ? 0 : ((mSub > kHalfM) ? kHalfM : mSub);
        if (ti >= 2) {
            CrossWait(static_cast<uint8_t>(2 + cur));
        }
        if (mSub > 0) {
            __gm__ float* gmDst = lay.gmAb[cur] + static_cast<int64_t>(lay.g.sub) * kHalfM * lay.g.kPad;
            prevMaxSab[cur] = C14CubeProduceSubTile(args, lay, cur, rSub, mSub, gmDst, usedV2[cur], usedM3[cur]);
        }
        prevRsub[cur] = rSub;
        prevMsub[cur] = mSub;
        CrossSetMte3(static_cast<uint8_t>(cur));
        if (ti >= 1) {
            const int32_t prev = 1 - cur;
            C14CubeWaitAndScreenSlot(args, lay.rStart, prev, prevRsub[prev], prevMsub[prev],
                                     usabB[prev], prevMaxSab[prev], true, usedV2[prev], st);
        }
    }
    if (ti >= 1) {
        const int32_t last = static_cast<int32_t>((ti - 1) & 1LL);
        C14CubeWaitAndScreenSlot(args, lay.rStart, last, prevRsub[last], prevMsub[last],
                                 usabB[last], prevMaxSab[last], false, usedV2[last], st);
    }
    C14CubeDrainMainPipe(lay, ti, usedV2, usedM3);
}

__aicore__ inline void C14CubeRunOneTailPhase(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    int64_t pBeg, int64_t pEnd, int64_t pStep, __gm__ float* gmDstBase,
    uint8_t fSend, uint8_t fAck, C14CubeBinState& st) {
    __ubuf__ float* usab0 = reinterpret_cast<__ubuf__ float*>(102656ULL);
    const int32_t pHalf = static_cast<int32_t>(pStep >> 1);
    for (int64_t r0 = pBeg; r0 < pEnd; r0 += pStep) {
        const int32_t mCur = ((pEnd - r0) < pStep)
            ? static_cast<int32_t>(pEnd - r0) : static_cast<int32_t>(pStep);
        const int64_t rSub = r0 + static_cast<int64_t>(lay.g.sub) * pHalf;
        int32_t mSub = mCur - lay.g.sub * pHalf;
        mSub = (mSub < 0) ? 0 : ((mSub > pHalf) ? pHalf : mSub);
        float maxSabCur = 0.0f;
        if (mSub > 0) {
            bool dummyV = false;
            bool dummyM = false;
            __gm__ float* gmDst = gmDstBase + static_cast<int64_t>(lay.g.sub) * pHalf * lay.g.kPad;
            maxSabCur = C14CubeProduceSubTile(args, lay, 0, rSub, mSub, gmDst, dummyV, dummyM);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
        CrossSetMte3(fSend);
        CrossWait(fAck);
        CrossWait(4);
        if (mSub > 0) {
            C14CubeScreenRows(args, lay.rStart, rSub, mSub, usab0, maxSabCur, st);
        }
    }
    if (lay.rC1End > lay.rStart) {
        CrossWait(6);
    }
}

__aicore__ inline void C14CubeRunTailPhases(
    const CgKernelArgs& args, const C14CubeLayout& lay, C14CubeBinState& st) {
    C14CubeRunOneTailPhase(args, lay, lay.rC1End, lay.rC2End, 128LL, lay.gmAb[1], 1, 3, st);
    C14CubeRunOneTailPhase(args, lay, lay.rC2End, lay.rC3End, 64LL, lay.gmAbSm, 0, 2, st);
    C14CubeRunOneTailPhase(args, lay, lay.rC3End, lay.rC4End, 32LL, lay.gmAbTi, 1, 3, st);
}

__aicore__ inline void C14CubeScanTailWord(
    uint64_t bits, int32_t w, int32_t rows, int32_t width, uint16_t baseRel,
    __ubuf__ const float* uoutSc, __ubuf__ const float* usab0, __ubuf__ const float* uWl2Sq,
    __ubuf__ uint16_t* uLocBins, C14CubeBinState& st) {
    while (bits != 0ULL) {
        const int32_t bi = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        const int32_t idx = (w << 6) + bi;
        const int32_t lr = idx >> 5;
        const int32_t o = idx & 31;
        if (lr < rows && o < width && uoutSc[idx] < usab0[lr] * uWl2Sq[o]) {
            C14CubePushBin(uLocBins, st, o, static_cast<uint16_t>(baseRel + lr));
        }
    }
}

__aicore__ inline void C14CubeRunVecTail(
    const CgKernelArgs& args, const C14CubeLayout& lay, float maxWl2Sq, C14CubeBinState& st) {
    const int64_t tTot = lay.rEnd - lay.rC4End;
    const int64_t tH = (tTot + 1LL) >> 1;
    const int64_t tr0 = lay.rC4End + static_cast<int64_t>(lay.g.sub) * tH;
    int64_t tr1 = tr0 + tH;
    if (tr1 > lay.rEnd) {
        tr1 = lay.rEnd;
    }
    if (tr0 >= tr1) {
        return;
    }
    const C14TailEvalBufs tb = MakeC14CubeTailBufs();
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ uint16_t* uLocBins = reinterpret_cast<__ubuf__ uint16_t*>(18688ULL);
    __ubuf__ float* uoRow = reinterpret_cast<__ubuf__ float*>(69888ULL);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(tb.ud8, zeroVal, 16, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    const int32_t outRowS = (args.width + 7) & ~7;
    for (int64_t r = tr0; r < tr1; r += 64LL) {
        const int32_t rows = ((tr1 - r) < 64LL) ? static_cast<int32_t>(tr1 - r) : 64;
        const uint8_t nw2 = C14TailDotAndCmp(args, tb, r, rows, uoRow, outRowS, true, maxWl2Sq);
        const uint16_t baseRel = static_cast<uint16_t>(r - lay.rStart);
        for (int32_t w = 0; w < static_cast<int32_t>(nw2); ++w) {
            C14CubeScanTailWord(tb.ucmpM[w], w, rows, args.width, baseRel,
                                tb.uoutSc, tb.usab0, uWl2Sq, uLocBins, st);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
}

#endif

}

#endif

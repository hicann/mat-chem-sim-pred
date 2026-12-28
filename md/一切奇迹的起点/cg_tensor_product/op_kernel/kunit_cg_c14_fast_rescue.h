/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_FAST_RESCUE_H
#define QIJI_KUNIT_CG_C14_FAST_RESCUE_H

#include "kunit_cg_c14_fast_pipe.h"
#include "kunit_cg_rescue_batch_b.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

struct C14FastScreenBufs {
    __ubuf__ float* uosB[3];
    __ubuf__ uint64_t* ucmB[3];
    __ubuf__ uint64_t* ucmOr[3];
};

__aicore__ inline C14FastScreenBufs MakeC14FastScreenBufs() {
    C14FastScreenBufs sb;
    sb.uosB[0] = reinterpret_cast<__ubuf__ float*>(24576ULL);
    sb.uosB[1] = reinterpret_cast<__ubuf__ float*>(57344ULL);
    sb.uosB[2] = reinterpret_cast<__ubuf__ float*>(90112ULL);
    sb.ucmB[0] = reinterpret_cast<__ubuf__ uint64_t*>(122880ULL);
    sb.ucmB[1] = reinterpret_cast<__ubuf__ uint64_t*>(123904ULL);
    sb.ucmB[2] = reinterpret_cast<__ubuf__ uint64_t*>(124928ULL);
    sb.ucmOr[0] = reinterpret_cast<__ubuf__ uint64_t*>(125952ULL);
    sb.ucmOr[1] = reinterpret_cast<__ubuf__ uint64_t*>(126464ULL);
    sb.ucmOr[2] = reinterpret_cast<__ubuf__ uint64_t*>(126976ULL);
    return sb;
}

__aicore__ inline event_t C14FastSlotEv(int32_t slot) {
    if (slot == 0) {
        return EVENT_ID0;
    }
    return (slot == 1) ? EVENT_ID1 : EVENT_ID2;
}

__aicore__ inline void C14FastOrReduceMask(
    __ubuf__ uint64_t* ucm, __ubuf__ uint64_t* uor, int32_t nCh) {
    if (nCh > 1) {
        vor(reinterpret_cast<__ubuf__ uint16_t*>(uor),
            reinterpret_cast<__ubuf__ uint16_t*>(ucm),
            reinterpret_cast<__ubuf__ uint16_t*>(ucm + 32), 1, 1, 1, 1, 8, 8, 8);
        if (nCh > 2) {
            vor(reinterpret_cast<__ubuf__ uint16_t*>(uor + 32),
                reinterpret_cast<__ubuf__ uint16_t*>(ucm + 64),
                reinterpret_cast<__ubuf__ uint16_t*>(ucm + 96), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vor(reinterpret_cast<__ubuf__ uint16_t*>(uor),
                reinterpret_cast<__ubuf__ uint16_t*>(uor),
                reinterpret_cast<__ubuf__ uint16_t*>(uor + 32), 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(uor + 32),
            reinterpret_cast<__ubuf__ uint16_t*>(uor),
            reinterpret_cast<__ubuf__ uint16_t*>(uor + 16), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vor(reinterpret_cast<__ubuf__ uint16_t*>(uor + 32),
            reinterpret_cast<__ubuf__ uint16_t*>(ucm),
            reinterpret_cast<__ubuf__ uint16_t*>(ucm + 16), 1, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ inline void C14FastScreenVecBlock(
    const CgKernelArgs& args, const C14FastPlan& plan, const C14FastScreenBufs& sb,
    const float* tlMsab, int32_t bi, int32_t cb) {
    __ubuf__ float* uInv64 = reinterpret_cast<__ubuf__ float*>(14336ULL);
    const int32_t pm = plan.blkM[bi];
    const int32_t nCh = (pm + 63) >> 6;
    const int32_t t0 = plan.blkT0[bi];
    SetNormMask(-1ULL, -1ULL);
    uint32_t zeroU = 0u;
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(sb.ucmB[cb]), zeroU, 4, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (int32_t ci = 0; ci < nCh; ++ci) {
        const int32_t subR = ci << 6;
        const int32_t curM = ((pm - subR) < 64) ? (pm - subR) : 64;
        const uint8_t nw = static_cast<uint8_t>((curM * args.width + 63) >> 6);
        __ubuf__ float* uosSub = sb.uosB[cb] + subR * args.width;
        float thC = tlMsab[t0 + ci];
        vmul(uosSub, uosSub, uosSub, nw, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(uosSub, uosSub, uInv64, nw, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(sb.ucmB[cb] + ci * 32), uosSub, thC, nw, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    C14FastOrReduceMask(sb.ucmB[cb], sb.ucmOr[cb], nCh);
    set_flag(PIPE_V, PIPE_S, C14FastSlotEv(cb));
}

__aicore__ inline void C14FastScanOneChunkBits(
    uint64_t bits, int32_t w, int32_t subR, int32_t ne, int32_t width, uint16_t baseRel,
    __ubuf__ const float* uosSub, __ubuf__ const float* psab, C14FastFlatState& fs) {
    while (bits != 0ULL) {
        const int32_t bix = __builtin_ctzll(bits);
        bits &= (bits - 1ULL);
        const int32_t idx = (w << 6) + bix;
        if (idx >= ne) {
            break;
        }
        const int32_t lr = C14IdxToLocalRow(idx, width);
        if (uosSub[idx] < psab[lr]) {
            C14FastPushFlat(fs, idx - lr * width, static_cast<uint16_t>(baseRel + subR + lr));
        }
    }
}

__aicore__ inline void C14FastScreenScanBlock(
    const CgKernelArgs& args, const C14FastLayout& lay, const C14FastPlan& plan,
    const C14FastScreenBufs& sb, int32_t sbi, int32_t slot, C14FastFlatState& fs) {
    __ubuf__ const float* psab0 = reinterpret_cast<__ubuf__ const float*>(163840ULL) + plan.blkSab[sbi];
    const int32_t pm = plan.blkM[sbi];
    const int32_t nCh = (pm + 63) >> 6;
    const uint16_t baseRel = static_cast<uint16_t>(plan.blkR[sbi] - lay.rStart);
    for (int32_t w0 = 0; w0 < 16; ++w0) {
        if (sb.ucmOr[slot][32 + w0] == 0ULL) {
            continue;
        }
        for (int32_t half = 0; half < 2; ++half) {
            const int32_t w = w0 + (half << 4);
            if (nCh > 1 && sb.ucmOr[slot][w] == 0ULL) {
                continue;
            }
            for (int32_t ci = 0; ci < nCh; ++ci) {
                const uint64_t bits = sb.ucmB[slot][ci * 32 + w];
                if (bits == 0ULL) {
                    continue;
                }
                const int32_t subR = ci << 6;
                const int32_t curM = ((pm - subR) < 64) ? (pm - subR) : 64;
                C14FastScanOneChunkBits(
                    bits, w, subR, curM * args.width, args.width, baseRel,
                    sb.uosB[slot] + subR * args.width, psab0 + subR, fs);
            }
        }
    }
    const event_t ev = C14FastSlotEv(slot);
    set_flag(PIPE_S, PIPE_MTE2, ev);
    set_flag(PIPE_S, PIPE_V, ev);
}

__aicore__ inline void C14FastRunTripleScreen(
    const CgKernelArgs& args, const C14FastLayout& lay, const C14FastPlan& plan,
    const float* tlMsab, C14FastFlatState& fs) {
    if (plan.nBlks <= 0) {
        return;
    }
    const C14FastScreenBufs sb = MakeC14FastScreenBufs();
    const int64_t pr0 = plan.blkR[0];
    const int32_t ne0 = plan.blkM[0] * args.width;
    CopyGmToUbAuto(sb.uosB[0], args.out + pr0 * args.width, pr0 * args.width * 4LL, static_cast<uint32_t>(ne0 * 4));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (int32_t bi = 0; bi <= plan.nBlks; ++bi) {
        if (bi < plan.nBlks) {
            const int32_t cb = bi % 3;
            const int32_t nxt = (bi + 1) % 3;
            if (bi + 1 < plan.nBlks) {
                if (bi + 1 >= 3) {
                    wait_flag(PIPE_S, PIPE_MTE2, C14FastSlotEv(nxt));
                }
                const int64_t pr = plan.blkR[bi + 1];
                const int32_t ne = plan.blkM[bi + 1] * args.width;
                CopyGmToUbAuto(
                    sb.uosB[nxt], args.out + pr * args.width, pr * args.width * 4LL, static_cast<uint32_t>(ne * 4));
                set_flag(PIPE_MTE2, PIPE_V, C14FastSlotEv(nxt));
            }
            if (bi >= 3) {
                wait_flag(PIPE_S, PIPE_V, C14FastSlotEv(cb));
            }
            wait_flag(PIPE_MTE2, PIPE_V, C14FastSlotEv(cb));
            C14FastScreenVecBlock(args, plan, sb, tlMsab, bi, cb);
        }
        if (bi >= 1) {
            const int32_t sbi = bi - 1;
            const int32_t slot = sbi % 3;
            wait_flag(PIPE_V, PIPE_S, C14FastSlotEv(slot));
            C14FastScreenScanBlock(args, lay, plan, sb, sbi, slot, fs);
        }
    }
    const int32_t maxS = (plan.nBlks < 3) ? plan.nBlks : 3;
    for (int32_t sl = 0; sl < maxS; ++sl) {
        wait_flag(PIPE_S, PIPE_MTE2, C14FastSlotEv(sl));
        wait_flag(PIPE_S, PIPE_V, C14FastSlotEv(sl));
    }
}

__aicore__ inline void C14FastAllocChannels(
    const int32_t* totO, int32_t width, int32_t naiv, int32_t* chO, int32_t& totCh) {
    totCh = 0;
    for (int32_t o = 0; o < width; ++o) {
        chO[o] = (totO[o] > 0) ? 1 : 0;
        totCh += chO[o];
    }
    while (totCh < naiv) {
        int32_t bestO = -1;
        int32_t bestTot = 0;
        int32_t bestCh = 1;
        for (int32_t o = 0; o < width; ++o) {
            if (chO[o] > 0 && totO[o] * bestCh > bestTot * chO[o]) {
                bestTot = totO[o];
                bestCh = chO[o];
                bestO = o;
            }
        }
        if (bestO < 0 || bestTot <= bestCh) {
            break;
        }
        chO[bestO]++;
        totCh++;
    }
}

__aicore__ inline void C14FastDecodeAndRescueO(
    const CgKernelArgs& args, const C14FastLayout& lay, __ubuf__ const int32_t* up,
    __ubuf__ const int16_t* uAllMeta, __ubuf__ const uint16_t* uAllFlat,
    int32_t o, int32_t totOO, int32_t nc, int32_t curCh, int32_t cBeg, int32_t cEnd) {
    __ubuf__ int32_t* uMyRows = reinterpret_cast<__ubuf__ int32_t*>(11520ULL);
    const int32_t lc0 = (cBeg > curCh) ? (cBeg - curCh) : 0;
    const int32_t lc1 = (cEnd < curCh + nc) ? (cEnd - curCh) : nc;
    const int32_t st = SafeDiv32(lc0 * totOO, nc);
    const int32_t en = SafeDiv32(lc1 * totOO, nc);
    if (st >= en) {
        return;
    }
    int32_t wp = 0;
    int32_t seen = 0;
    for (int32_t ai = 0; ai < lay.g.naiv && seen < en; ++ai) {
        const int32_t c = static_cast<int32_t>(uAllMeta[ai * 64 + o]);
        if (c == 0) {
            continue;
        }
        if (seen + c <= st) {
            seen += c;
            continue;
        }
        const int32_t off = static_cast<int32_t>(uAllMeta[ai * 64 + 32 + o]);
        const int64_t ac = static_cast<int64_t>(ai >> 1);
        const int64_t acRem = (ac < lay.rBlk) ? ac : lay.rBlk;
        const int32_t aBase = static_cast<int32_t>(((ac * lay.qBlk) + acRem) << 7);
        __ubuf__ const uint16_t* srcR = uAllFlat + ai * kFastFlatCap + off;
        const int32_t j0 = (st > seen) ? (st - seen) : 0;
        const int32_t j1 = (en < seen + c) ? (en - seen) : c;
        for (int32_t j = j0; j < j1 && wp < 704; ++j) {
            const uint16_t enc = srcR[j];
            uMyRows[wp++] = ((enc & 0x8000u) != 0u)
                ? (static_cast<int32_t>(lay.bnMain) + static_cast<int32_t>(enc & 0x7FFFu))
                : (aBase + static_cast<int32_t>(enc));
        }
        seen += c;
    }
    if (wp > 0) {
        RescueSingleOFast22p(args, up, uMyRows, wp, o);
    }
}

__aicore__ inline void C14FastPublishLocalFlat(
    const C14FastLayout& lay, const C14FastFlatState& fs) {
    if (lay.g.naiv > 1) {
        AivSyncAll(8);
    } else {
        pipe_barrier(PIPE_ALL);
    }
    __ubuf__ float* uCntfLoc = reinterpret_cast<__ubuf__ float*>(18432ULL);
    __ubuf__ int16_t* uMetaLoc = reinterpret_cast<__ubuf__ int16_t*>(18560ULL);
    __ubuf__ uint16_t* uFlatLoc = reinterpret_cast<__ubuf__ uint16_t*>(18688ULL);
    int32_t offO[32];
    int32_t accP = 0;
    for (int32_t o = 0; o < 32; ++o) {
        offO[o] = accP;
        uCntfLoc[o] = static_cast<float>(fs.locCnt[o]);
        uMetaLoc[o] = static_cast<int16_t>(fs.locCnt[o]);
        uMetaLoc[32 + o] = static_cast<int16_t>(accP);
        accP += fs.locCnt[o];
    }
    uCntfLoc[31] = static_cast<float>(fs.localOvf);
    uMetaLoc[31] = static_cast<int16_t>(fs.localOvf);
    if (fs.localOvf == 0) {
        for (int32_t k = 0; k < fs.rawN; ++k) {
            const int32_t o = static_cast<int32_t>(fs.rawO[k]);
            uFlatLoc[offO[o]++] = fs.rawR[k];
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(lay.gCntF + lay.g.vid * 32, uCntfLoc, 0, 1, 4, 0, 0);
    copy_ubuf_to_gm(lay.gMeta + lay.g.vid * 64, uMetaLoc, 0, 1, 4, 0, 0);
    if (fs.localOvf == 0 && fs.rawN > 0) {
        copy_ubuf_to_gm(lay.gFlat + lay.g.vid * kFastFlatCap, uFlatLoc, 0, 1,
                        CeilBlocks32(static_cast<uint32_t>(fs.rawN * 2)), 0, 0);
    }
    if (lay.g.naiv > 1) {
        AivSyncAll(9);
    } else {
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void C14FastFlushP3Out(
    const CgKernelArgs& args, const C14FastLayout& lay) {
    __ubuf__ float* uoP3 = reinterpret_cast<__ubuf__ float*>(159744ULL);
    const int64_t gPer = SafeCeilDiv64(lay.globTail, static_cast<int64_t>(lay.g.naiv));
    const int64_t gr0 = lay.bnMain + lay.g.vid * gPer;
    int64_t gr1 = gr0 + gPer;
    if (gr1 > args.bn) {
        gr1 = args.bn;
    }
    if (gr1 > gr0) {
        copy_ubuf_to_gm_align_b32(
            args.out + gr0 * args.width, uoP3, 0,
            static_cast<uint16_t>(gr1 - gr0), static_cast<uint32_t>(args.width * 4), 0, 0, 0, 0);
    }
    if (lay.g.naiv > 1) {
        AivSyncAll(8);
    } else {
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void C14FastReduceCntAndFlushP3(
    const CgKernelArgs& args, const C14FastLayout& lay,
    __ubuf__ float* uAllCntf, __ubuf__ int16_t* uAllMeta, __ubuf__ uint16_t* uAllFlat) {
    copy_gm_to_ubuf(uAllCntf, lay.gCntF, 0, 1, static_cast<uint16_t>(lay.g.naiv * 4), 0, 0);
    copy_gm_to_ubuf(uAllMeta, lay.gMeta, 0, 1, static_cast<uint16_t>(lay.g.naiv * 4), 0, 0);
    copy_gm_to_ubuf(uAllFlat, lay.gFlat, 0, 1, static_cast<uint16_t>(lay.g.naiv * (kFastFlatCap >> 4)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_count();
    int32_t rem = lay.g.naiv;
    for (int32_t stp = 32; stp >= 1; stp >>= 1) {
        if (rem > stp) {
            set_vector_mask(0ULL, static_cast<uint64_t>((rem - stp) * 32));
            vadd(uAllCntf, uAllCntf, uAllCntf + stp * 32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            rem = stp;
        }
    }
    SetNormMask(-1ULL, -1ULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    if (lay.g.naiv > 1) {
        AivSyncAll(10);
    } else {
        pipe_barrier(PIPE_ALL);
    }
    C14FastFlushP3Out(args, lay);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
}

__aicore__ inline bool C14FastGlobalExchangeRescue(
    const CgKernelArgs& args, const C14FastLayout& lay,
    __ubuf__ const int32_t* up, bool badPath, const C14FastFlatState& fs) {
    C14FastPublishLocalFlat(lay, fs);
    __ubuf__ float* uAllCntf = reinterpret_cast<__ubuf__ float*>(20480ULL);
    __ubuf__ int16_t* uAllMeta = reinterpret_cast<__ubuf__ int16_t*>(26624ULL);
    __ubuf__ uint16_t* uAllFlat = reinterpret_cast<__ubuf__ uint16_t*>(32768ULL);
    C14FastReduceCntAndFlushP3(args, lay, uAllCntf, uAllMeta, uAllFlat);
    const bool ovfFlag = (uAllCntf[31] > 0.5f);
    if (!ovfFlag && !badPath) {
        int32_t totO[32];
        int32_t chO[32];
        for (int32_t o = 0; o < args.width; ++o) {
            totO[o] = static_cast<int32_t>(uAllCntf[o]);
        }
        int32_t totCh = 0;
        C14FastAllocChannels(totO, args.width, lay.g.naiv, chO, totCh);
        int32_t cBeg = 0;
        int32_t cEnd = 0;
        C14ComputeChBounds(lay.g.vid, totCh, lay.g.naiv, cBeg, cEnd);
        int32_t curCh = 0;
        for (int32_t o = 0; o < args.width; ++o) {
            const int32_t nc = chO[o];
            if (nc > 0 && curCh + nc > cBeg && curCh < cEnd) {
                C14FastDecodeAndRescueO(args, lay, up, uAllMeta, uAllFlat, o, totO[o], nc, curCh, cBeg, cEnd);
            }
            curCh += nc;
        }
    }
    return ovfFlag;
}

__aicore__ inline void C14FastScreenAndRescue(
    const CgKernelArgs& args, const C14FastLayout& lay, const C14FastPlan& plan,
    __ubuf__ const int32_t* up, bool badPath, C14FastFlatState& fs) {
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uMaxTl = reinterpret_cast<__ubuf__ float*>(176128ULL);
    float maxWl2Sq = 0.0f;
    float invW[32];
    C14BuildInvWl2Table(uWl2Sq, reinterpret_cast<__ubuf__ float*>(14336ULL), args.width, maxWl2Sq, invW);
    if (lay.rCubeEnd > lay.rStart) {
        CrossWait(6);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    float tlMsab[96];
    for (int32_t t = 0; t < plan.nt; ++t) {
        tlMsab[t] = uMaxTl[t * 8];
    }
    C14FastRunTripleScreen(args, lay, plan, tlMsab, fs);
    bool ovfFlag = false;
    if (lay.useGlobEx) {
        ovfFlag = C14FastGlobalExchangeRescue(args, lay, up, badPath, fs);
    }
    if (badPath || (lay.useGlobEx && ovfFlag)) {
        if (lay.g.naiv > 1) {
            AivSyncAll(9);
        } else {
            pipe_barrier(PIPE_ALL);
        }
        C14FallbackGeneralAll(args, lay.g.vid, lay.g.naiv);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunC14FastVec(const CgKernelArgs& args, const C14FastLayout& lay) {
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(0ULL);
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ uint32_t* up8Off = reinterpret_cast<__ubuf__ uint32_t*>(14336ULL);
    __ubuf__ float* uaRaw0 = reinterpret_cast<__ubuf__ float*>(16384ULL);
    __ubuf__ float* uaRaw1 = reinterpret_cast<__ubuf__ float*>(18432ULL);
    __ubuf__ float* ubRaw0 = reinterpret_cast<__ubuf__ float*>(20480ULL);
    __ubuf__ float* ubRaw1 = reinterpret_cast<__ubuf__ float*>(22528ULL);

    const bool badPath = C14VecInitPathAndPad(args, up, up8Off, uaRaw0, uaRaw1, ubRaw0, ubRaw1);
    C14FastBuildMDual(args, lay, up, badPath);
    C14FastPlan plan;
    BuildC14FastPlan(lay, plan);
    C14FastRunAbProducer(args, lay, plan);

    C14FastFlatState fs;
    for (int32_t o = 0; o < 32; ++o) {
        fs.locCnt[o] = 0;
    }
    fs.rawN = 0;
    fs.localOvf = 0;
    float maxWl2Sq = 0.0f;
    for (int32_t o = 0; o < args.width; ++o) {
        maxWl2Sq = (uWl2Sq[o] > maxWl2Sq) ? uWl2Sq[o] : maxWl2Sq;
    }
    C14FastRunTails(args, lay, maxWl2Sq, fs);
    C14FastScreenAndRescue(args, lay, plan, up, badPath, fs);
}

#endif

__aicore__ inline void RunCgC14Fast(const CgKernelArgs& args) {
    const C14FastLayout lay = BuildC14FastLayout(args);
#ifdef __DAV_C220_CUBE__
    RunC14FastAic(args, lay);
#endif
#ifdef __DAV_C220_VEC__
    RunC14FastVec(args, lay);
#endif
}

}

#endif

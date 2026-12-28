/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_FAST_AIC_H
#define QIJI_KUNIT_CG_C14_FAST_AIC_H

#include "kunit_cg_c14_shared.h"

namespace qiji_cg_prod {

constexpr int32_t kFastFlatCap = 160;
constexpr int32_t kFastStages = 6;

struct C14FastLayout {
    C14CoreGeom g;
    int64_t globTail;
    int64_t qBlk;
    int64_t rBlk;
    bool useGlobEx;
    int64_t bnMain;
    int64_t rStart;
    int64_t rEnd;
    int64_t rCubeEnd;
    int32_t stMega[kFastStages];
    int32_t stDbl[kFastStages];
    int64_t stBeg[kFastStages];
    int64_t stEnd[kFastStages];
    __gm__ float* stBuf0[kFastStages];
    __gm__ float* stBuf1[kFastStages];
    __gm__ float* gmMHi;
    __gm__ float* gmMLo;
    __gm__ float* gmWl2Sh;
    __gm__ float* gCntF;
    __gm__ int16_t* gMeta;
    __gm__ uint16_t* gFlat;
};

__aicore__ inline void ComputeC14FastStages(const CgKernelArgs& args, C14FastLayout& lay) {
    const int32_t megaVals[kFastStages] = {512, 256, 128, 64, 32, 16};
    const int64_t rowBytes = static_cast<int64_t>(args.width) * 4LL;
    int64_t curR = lay.rStart;
    for (int32_t s = 0; s < kFastStages; ++s) {
        lay.stMega[s] = megaVals[s];
        lay.stDbl[s] = 1;
        const int64_t slotB = (static_cast<int64_t>(lay.stMega[s] * lay.g.kPad * 4) + 511LL) & ~511LL;
        const int64_t alignR = (lay.stMega[s] >= 32) ? 31LL : 15LL;
        const int64_t slotR = (SafeCeilDiv64(slotB + 512LL, rowBytes) + alignR) & ~alignR;
        const int64_t needR = (lay.stDbl[s] != 0) ? (2LL * slotR) : slotR;
        const int64_t lim = (lay.rEnd - needR) & ~15LL;
        lay.stBeg[s] = curR;
        if (lim > curR) {
            lay.stEnd[s] = lim;
            const uintptr_t p0 = (reinterpret_cast<uintptr_t>(args.out + lim * args.width) + 511ULL) & ~511ULL;
            const uintptr_t p1 = (reinterpret_cast<uintptr_t>(
                args.out + (lim + slotR) * args.width) + 511ULL) & ~511ULL;
            lay.stBuf0[s] = reinterpret_cast<__gm__ float*>(p0);
            lay.stBuf1[s] = reinterpret_cast<__gm__ float*>(p1);
            curR = lim;
        } else {
            lay.stEnd[s] = curR;
            lay.stBuf0[s] = nullptr;
            lay.stBuf1[s] = nullptr;
        }
    }
    lay.rCubeEnd = curR;
}

__aicore__ inline C14FastLayout BuildC14FastLayout(const CgKernelArgs& args) {
    C14FastLayout lay;
    lay.g = BuildC14CoreGeom(args);
    const int64_t exS0 = 17408LL + 512LL;
    const int64_t exP2 = static_cast<int64_t>(lay.g.naiv) * (128LL + 128LL + kFastFlatCap * 2LL) + 1536LL;
    const int64_t exBytes = (exP2 > exS0) ? exP2 : exS0;
    const int64_t rowBytes = static_cast<int64_t>(args.width) * 4LL;
    lay.globTail = (SafeCeilDiv64(exBytes, rowBytes) + 63LL) & ~63LL;
    const int64_t bnChk = (args.bn >= lay.globTail + 2048LL) ? (args.bn - lay.globTail) : args.bn;
    const int64_t totBlk = (bnChk + 127LL) >> 7;
    lay.qBlk = SafeDiv64(totBlk, lay.g.nb);
    lay.rBlk = totBlk - lay.qBlk * lay.g.nb;
    const int64_t maxPer = (lay.qBlk + ((lay.rBlk > 0) ? 1LL : 0LL)) << 7;
    const bool okBasic = (args.bn >= lay.globTail + 2048LL && lay.g.naiv <= 48 && args.width <= 31);
    lay.useGlobEx = (okBasic && maxPer <= 32767LL && lay.globTail <= 512LL);
    lay.bnMain = lay.useGlobEx ? (args.bn - lay.globTail) : args.bn;

    const uintptr_t exBase = (reinterpret_cast<uintptr_t>(args.out + lay.bnMain * args.width) + 511ULL) & ~511ULL;
    lay.gmMHi = reinterpret_cast<__gm__ float*>(exBase);
    lay.gmMLo = reinterpret_cast<__gm__ float*>(exBase + 8192ULL);
    lay.gmWl2Sh = reinterpret_cast<__gm__ float*>(exBase + 16384ULL);
    lay.gCntF = reinterpret_cast<__gm__ float*>(exBase);
    lay.gMeta = reinterpret_cast<__gm__ int16_t*>(exBase + 6144ULL);
    lay.gFlat = reinterpret_cast<__gm__ uint16_t*>(exBase + 12288ULL);

    const int64_t cRem = (lay.g.cid < lay.rBlk) ? lay.g.cid : lay.rBlk;
    const int64_t cExt = (lay.g.cid < lay.rBlk) ? 1LL : 0LL;
    lay.rStart = ((lay.g.cid * lay.qBlk) + cRem) << 7;
    lay.rEnd = lay.rStart + ((lay.qBlk + cExt) << 7);
    if (lay.rEnd > lay.bnMain) {
        lay.rEnd = lay.bnMain;
    }
    ComputeC14FastStages(args, lay);
    return lay;
}

#ifdef __DAV_C220_CUBE__

__aicore__ inline void C14FastAicLoadSubTileA(
    const C14FastLayout& lay, __cbuf__ float* l1Cur, __ca__ float* l0aCur,
    __gm__ float* gmS, int32_t off, int32_t mTot, int32_t mCur, int32_t mPad,
    int32_t slot, int32_t cb, int64_t gTi) {
    const int32_t m1Cnt = mPad >> 4;
    const event_t ev23 = (cb == 0) ? EVENT_ID2 : EVENT_ID3;
    const event_t ev67 = (cb == 0) ? EVENT_ID6 : EVENT_ID7;
    if (gTi >= 2) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev23);
    }
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1Cur, gmS + static_cast<int64_t>(off) * lay.g.kPad, 0, 1,
        static_cast<uint16_t>(mCur), static_cast<uint16_t>(lay.g.kPad),
        0, static_cast<uint16_t>(lay.g.kPad), static_cast<uint16_t>(mPad), 1, 0);
    if (off + 128 >= mTot) {
        CrossSetMte2(static_cast<uint8_t>(2 + slot));
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, ev23);
    wait_flag(PIPE_MTE2, PIPE_MTE1, ev23);
    if (gTi >= 2) {
        wait_flag(PIPE_M, PIPE_MTE1, ev67);
    }
    for (int32_t m1 = 0; m1 < m1Cnt; ++m1) {
        load_cbuf_to_ca(l0aCur + m1 * lay.g.k1 * 128, l1Cur + m1 * 16 * 8, 0,
                        static_cast<uint8_t>(lay.g.k1), static_cast<uint16_t>(m1Cnt), 0, 0, false, inc);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, ev23);
    set_flag(PIPE_MTE1, PIPE_M, ev67);
    wait_flag(PIPE_MTE1, PIPE_M, ev67);
}

__aicore__ inline void C14FastAicDualMadStore(
    const CgKernelArgs& args, const C14FastLayout& lay,
    __ca__ float* l0aCur, __cb__ float* l0bHi, __cb__ float* l0bLo, __cc__ float* l0cCur,
    int64_t rOut, int32_t mCur, int32_t mPad, int32_t cb, int64_t gTi) {
    const event_t ev45 = (cb == 0) ? EVENT_ID4 : EVENT_ID5;
    const event_t ev67 = (cb == 0) ? EVENT_ID6 : EVENT_ID7;
    if (gTi >= 2) {
        wait_flag(PIPE_FIX, PIPE_M, ev45);
    }
    mad(l0cCur, l0aCur, l0bLo, static_cast<uint16_t>(mPad), static_cast<uint16_t>(lay.g.kPad),
        static_cast<uint16_t>(lay.g.nPad), 0, false, false, true);
    pipe_barrier(PIPE_M);
    mad(l0cCur, l0aCur, l0bHi, static_cast<uint16_t>(mPad), static_cast<uint16_t>(lay.g.kPad),
        static_cast<uint16_t>(lay.g.nPad), 0, false, false, false);
    set_flag(PIPE_M, PIPE_MTE1, ev67);
    set_flag(PIPE_M, PIPE_FIX, ev45);
    wait_flag(PIPE_M, PIPE_FIX, ev45);
    copy_matrix_cc_to_gm(
        args.out + rOut * args.width, l0cCur, 0,
        static_cast<uint16_t>(args.width), static_cast<uint16_t>(mCur),
        static_cast<uint32_t>(args.width), static_cast<uint16_t>(mPad),
        0, NoQuant, 0, false, true);
    set_flag(PIPE_FIX, PIPE_M, ev45);
}

__aicore__ inline void C14FastAicRunStage(
    const CgKernelArgs& args, const C14FastLayout& lay, int32_t s,
    __cbuf__ float* l1A[2], __ca__ float* l0a[2], __cb__ float* l0bHi, __cb__ float* l0bLo,
    __cc__ float* l0c[2], int64_t& gTi) {
    const int32_t mega = lay.stMega[s];
    const int32_t dbl = lay.stDbl[s];
    __gm__ float* bufs[2] = {lay.stBuf0[s], lay.stBuf1[s]};
    int64_t mi = 0;
    for (int64_t r0 = lay.stBeg[s]; r0 < lay.stEnd[s]; r0 += mega, ++mi) {
        const int32_t mTot = ((lay.stEnd[s] - r0) < mega)
            ? static_cast<int32_t>(lay.stEnd[s] - r0) : mega;
        const int32_t slot = (dbl != 0) ? static_cast<int32_t>(mi & 1LL) : 0;
        CrossWait(static_cast<uint8_t>(slot));
        for (int32_t off = 0; off < mTot; off += 128, ++gTi) {
            const int32_t cb = static_cast<int32_t>(gTi & 1LL);
            const int32_t mCur = ((mTot - off) < 128) ? (mTot - off) : 128;
            const int32_t mPad = (mCur + 15) & ~15;
            C14FastAicLoadSubTileA(lay, l1A[cb], l0a[cb], bufs[slot], off, mTot, mCur, mPad, slot, cb, gTi);
            C14FastAicDualMadStore(args, lay, l0a[cb], l0bHi, l0bLo, l0c[cb], r0 + off, mCur, mPad, cb, gTi);
        }
    }
}

__aicore__ inline void C14FastAicDrain(int64_t gTi) {
    if (gTi >= 2) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    } else if (gTi == 1) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    }
    pipe_barrier(PIPE_ALL);
    CrossSetFix(6);
}

__aicore__ inline void RunC14FastAic(const CgKernelArgs& args, const C14FastLayout& lay) {
    if (lay.rCubeEnd <= lay.rStart) {
        return;
    }
    __cbuf__ float* l1Mhi = reinterpret_cast<__cbuf__ float*>(0ULL);
    __cbuf__ float* l1Mlo = reinterpret_cast<__cbuf__ float*>(8192ULL);
    __cbuf__ float* l1A[2] = {
        reinterpret_cast<__cbuf__ float*>(16384ULL),
        reinterpret_cast<__cbuf__ float*>(65536ULL)
    };
    __ca__ float* l0a[2] = {
        reinterpret_cast<__ca__ float*>(0ULL),
        reinterpret_cast<__ca__ float*>(32768ULL)
    };
    __cb__ float* l0bHi = reinterpret_cast<__cb__ float*>(0ULL);
    __cb__ float* l0bLo = reinterpret_cast<__cb__ float*>(8192ULL);
    __cc__ float* l0c[2] = {
        reinterpret_cast<__cc__ float*>(0ULL),
        reinterpret_cast<__cc__ float*>(32768ULL)
    };
    set_padding(0);
    set_atomic_none();
    set_nd_para(1ULL);
    CrossWait(7);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1Mhi, lay.gmMHi, 0, 1, static_cast<uint16_t>(lay.g.nPad), static_cast<uint16_t>(lay.g.kPad),
        0, static_cast<uint16_t>(lay.g.kPad), static_cast<uint16_t>(lay.g.nPad), 1, 0);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1Mlo, lay.gmMLo, 0, 1, static_cast<uint16_t>(lay.g.nPad), static_cast<uint16_t>(lay.g.kPad),
        0, static_cast<uint16_t>(lay.g.kPad), static_cast<uint16_t>(lay.g.nPad), 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_cb(l0bHi, l1Mhi, 0, static_cast<uint8_t>(lay.g.k1 * lay.g.n1), 1, 0, 0, false, inc);
    load_cbuf_to_cb(l0bLo, l1Mlo, 0, static_cast<uint8_t>(lay.g.k1 * lay.g.n1), 1, 0, 0, false, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    int64_t gTi = 0;
    for (int32_t s = 0; s < kFastStages; ++s) {
        if (lay.stEnd[s] > lay.stBeg[s]) {
            C14FastAicRunStage(args, lay, s, l1A, l0a, l0bHi, l0bLo, l0c, gTi);
        }
    }
    C14FastAicDrain(gTi);
}

#endif

}

#endif

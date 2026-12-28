/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_CUBE_AIC_H
#define QIJI_KUNIT_CG_C14_CUBE_AIC_H

#include "kunit_cg_c14_shared.h"

namespace qiji_cg_prod {

constexpr int32_t kCubeBinCap = 32;
constexpr int32_t kCubeMTile = 128;

struct C14CubeLayout {
    C14CoreGeom g;
    int64_t globTail;
    bool useGlobEx;
    int64_t bnMain;
    int64_t per;
    int64_t rStart;
    int64_t rEnd;
    int64_t rC1End;
    int64_t rC2End;
    int64_t rC3End;
    int64_t rC4End;
    __gm__ float* gmMSh;
    __gm__ float* gmWl2Sh;
    __gm__ int16_t* gCnt;
    __gm__ uint16_t* gRows;
    __gm__ float* gmM;
    __gm__ float* gmAb[2];
    __gm__ float* gmAbSm;
    __gm__ float* gmAbTi;
};

__aicore__ inline void ComputeC14CubePointers(
    const CgKernelArgs& args, C14CubeLayout& lay) {
    const int64_t rowBytes = static_cast<int64_t>(args.width) * 4LL;
    const int64_t slotAbAl = (static_cast<int64_t>(kCubeMTile * lay.g.kPad * 4) + 511LL) & ~511LL;
    const int64_t halfRows = (SafeCeilDiv64(slotAbAl + 512LL, rowBytes) + 63LL) & ~63LL;
    const int64_t tailRows = 2LL * halfRows;
    const int64_t smBytes = (static_cast<int64_t>(64 * lay.g.kPad * 4) + 511LL) & ~511LL;
    const int64_t smRows = (SafeCeilDiv64(smBytes + 512LL, rowBytes) + 31LL) & ~31LL;
    const int64_t tiBytes = (static_cast<int64_t>(32 * lay.g.kPad * 4) + 511LL) & ~511LL;
    const int64_t tiRows = (SafeCeilDiv64(tiBytes + 512LL, rowBytes) + 31LL) & ~31LL;
    const int64_t myRows = (lay.rEnd > lay.rStart) ? (lay.rEnd - lay.rStart) : 0LL;

    lay.rC1End = (myRows > tailRows) ? (lay.rEnd - tailRows) : lay.rStart;
    lay.rC2End = (myRows > tailRows) ? (lay.rEnd - halfRows) : lay.rStart;
    lay.rC3End = (myRows > tailRows) ? (lay.rEnd - smRows) : lay.rStart;
    lay.rC4End = (myRows > tailRows) ? (lay.rEnd - tiRows) : lay.rStart;

    const uintptr_t sc0 = (reinterpret_cast<uintptr_t>(args.out + lay.rC1End * args.width) + 511ULL) & ~511ULL;
    const uintptr_t sc1 = (reinterpret_cast<uintptr_t>(args.out + lay.rC2End * args.width) + 511ULL) & ~511ULL;
    const uintptr_t sc2 = (reinterpret_cast<uintptr_t>(args.out + lay.rC3End * args.width) + 511ULL) & ~511ULL;
    const uintptr_t sc3 = (reinterpret_cast<uintptr_t>(args.out + lay.rC4End * args.width) + 511ULL) & ~511ULL;
    lay.gmM = lay.useGlobEx ? lay.gmMSh : reinterpret_cast<__gm__ float*>(sc0);
    lay.gmAb[0] = reinterpret_cast<__gm__ float*>(sc0);
    lay.gmAb[1] = reinterpret_cast<__gm__ float*>(sc1);
    lay.gmAbSm = reinterpret_cast<__gm__ float*>(sc2);
    lay.gmAbTi = reinterpret_cast<__gm__ float*>(sc3);
}

__aicore__ inline C14CubeLayout BuildC14CubeLayout(const CgKernelArgs& args) {
    C14CubeLayout lay;
    lay.g = BuildC14CoreGeom(args);
    const int64_t rowBytes = static_cast<int64_t>(args.width) * 4LL;
    const int64_t exBytes = 13312LL + static_cast<int64_t>(args.width) * lay.g.naiv * kCubeBinCap * 2LL + 512LL;
    lay.globTail = (SafeCeilDiv64(exBytes, rowBytes) + 63LL) & ~63LL;
    const bool fitGlob = (args.bn >= lay.globTail + 2048LL && lay.g.naiv <= 48);
    lay.useGlobEx = (fitGlob && args.width <= 31 && args.bn <= lay.g.nb * 65000LL);
    lay.bnMain = lay.useGlobEx ? (args.bn - lay.globTail) : args.bn;

    const uintptr_t exBase = (reinterpret_cast<uintptr_t>(args.out + lay.bnMain * args.width) + 511ULL) & ~511ULL;
    lay.gmMSh = reinterpret_cast<__gm__ float*>(exBase);
    lay.gmWl2Sh = reinterpret_cast<__gm__ float*>(exBase + 8192ULL);
    lay.gCnt = reinterpret_cast<__gm__ int16_t*>(exBase + 9216ULL);
    lay.gRows = reinterpret_cast<__gm__ uint16_t*>(exBase + 13312ULL);

    lay.per = (SafeCeilDiv64(lay.bnMain, lay.g.nb) + 127LL) & ~127LL;
    lay.rStart = lay.g.cid * lay.per;
    lay.rEnd = lay.rStart + lay.per;
    if (lay.rEnd > lay.bnMain) {
        lay.rEnd = lay.bnMain;
    }
    ComputeC14CubePointers(args, lay);
    return lay;
}

#ifdef __DAV_C220_CUBE__

__aicore__ inline void C14CubeAicLoadTileA(
    const C14CubeLayout& lay, __cbuf__ float* l1Cur, __ca__ float* l0a0,
    int32_t cur, int32_t mCur, int32_t mPad, int64_t ti) {
    const int32_t m1Cnt = mPad >> 4;
    CrossWait(static_cast<uint8_t>(cur));
    if (ti >= 2) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, (cur == 0) ? EVENT_ID2 : EVENT_ID3);
    }
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1Cur, lay.gmAb[cur], 0, 1, static_cast<uint16_t>(mCur), static_cast<uint16_t>(lay.g.kPad),
        0, static_cast<uint16_t>(lay.g.kPad), static_cast<uint16_t>(mPad), 1, 0);
    CrossSetMte2(static_cast<uint8_t>(2 + cur));
    const event_t ev23 = (cur == 0) ? EVENT_ID2 : EVENT_ID3;
    set_flag(PIPE_MTE2, PIPE_MTE1, ev23);
    wait_flag(PIPE_MTE2, PIPE_MTE1, ev23);
    if (ti >= 1) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
    for (int32_t m1 = 0; m1 < m1Cnt; ++m1) {
        load_cbuf_to_ca(l0a0 + m1 * lay.g.k1 * 128, l1Cur + m1 * 16 * 8, 0,
                        static_cast<uint8_t>(lay.g.k1), static_cast<uint16_t>(m1Cnt), 0, 0, false, inc);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, ev23);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
}

__aicore__ inline void C14CubeAicMadAndStore(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ca__ float* l0a0, __cb__ float* l0b, __cc__ float* l0cCur,
    int64_t r0, int32_t cur, int32_t mCur, int32_t mPad, int64_t ti) {
    const event_t ev45 = (cur == 0) ? EVENT_ID4 : EVENT_ID5;
    if (ti >= 2) {
        wait_flag(PIPE_FIX, PIPE_M, ev45);
    }
    mad(l0cCur, l0a0, l0b, static_cast<uint16_t>(mPad), static_cast<uint16_t>(lay.g.kPad),
        static_cast<uint16_t>(lay.g.nPad), 0, false, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, ev45);
    wait_flag(PIPE_M, PIPE_FIX, ev45);
    copy_matrix_cc_to_gm(
        args.out + r0 * args.width, l0cCur, 0,
        static_cast<uint16_t>(args.width), static_cast<uint16_t>(mCur),
        static_cast<uint32_t>(args.width), static_cast<uint16_t>(mPad),
        0, NoQuant, 0, false, true);
    CrossSetFix(static_cast<uint8_t>(4 + cur));
    set_flag(PIPE_FIX, PIPE_M, ev45);
}

__aicore__ inline void C14CubeAicDrainMain(int64_t ti) {
    if (ti >= 2) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    } else if (ti == 1) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    }
    if (ti >= 1) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
    pipe_barrier(PIPE_ALL);
    CrossSetFix(6);
}

__aicore__ inline void C14CubeAicRunTailPhase(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __cbuf__ float* l1A0, __ca__ float* l0a0, __cb__ float* l0b, __cc__ float* l0c0, int32_t ph) {
    const int64_t pBeg = (ph == 0) ? lay.rC1End : ((ph == 1) ? lay.rC2End : lay.rC3End);
    const int64_t pEnd = (ph == 0) ? lay.rC2End : ((ph == 1) ? lay.rC3End : lay.rC4End);
    const int64_t pStep = (ph == 0) ? 128LL : ((ph == 1) ? 64LL : 32LL);
    __gm__ float* gmSrc = (ph == 0) ? lay.gmAb[1] : ((ph == 1) ? lay.gmAbSm : lay.gmAbTi);
    const uint8_t fWait = (ph == 1) ? 0 : 1;
    const uint8_t fAck = (ph == 1) ? 2 : 3;
    for (int64_t r0 = pBeg; r0 < pEnd; r0 += pStep) {
        const int32_t mCur = ((pEnd - r0) < pStep)
            ? static_cast<int32_t>(pEnd - r0) : static_cast<int32_t>(pStep);
        const int32_t mPad = (mCur + 15) & ~15;
        const int32_t m1Cnt = mPad >> 4;
        CrossWait(fWait);
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1A0, gmSrc, 0, 1, static_cast<uint16_t>(mCur), static_cast<uint16_t>(lay.g.kPad),
            0, static_cast<uint16_t>(lay.g.kPad), static_cast<uint16_t>(mPad), 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        CrossSetMte2(fAck);
        for (int32_t m1 = 0; m1 < m1Cnt; ++m1) {
            load_cbuf_to_ca(l0a0 + m1 * lay.g.k1 * 128, l1A0 + m1 * 16 * 8, 0,
                            static_cast<uint8_t>(lay.g.k1), static_cast<uint16_t>(m1Cnt), 0, 0, false, inc);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        mad(l0c0, l0a0, l0b, static_cast<uint16_t>(mPad), static_cast<uint16_t>(lay.g.kPad),
            static_cast<uint16_t>(lay.g.nPad), 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
        copy_matrix_cc_to_gm(
            args.out + r0 * args.width, l0c0, 0,
            static_cast<uint16_t>(args.width), static_cast<uint16_t>(mCur),
            static_cast<uint32_t>(args.width), static_cast<uint16_t>(mPad),
            0, NoQuant, 0, false, true);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        CrossSetFix(4);
    }
    pipe_barrier(PIPE_ALL);
    CrossSetFix(6);
}

__aicore__ inline void RunC14CubeAic(const CgKernelArgs& args, const C14CubeLayout& lay) {
    if (lay.rC1End <= lay.rStart) {
        return;
    }
    __cbuf__ float* l1M = reinterpret_cast<__cbuf__ float*>(0ULL);
    __cbuf__ float* l1A[2] = {
        reinterpret_cast<__cbuf__ float*>(16384ULL),
        reinterpret_cast<__cbuf__ float*>(65536ULL)
    };
    __ca__ float* l0a0 = reinterpret_cast<__ca__ float*>(0ULL);
    __cb__ float* l0b = reinterpret_cast<__cb__ float*>(0ULL);
    __cc__ float* l0c[2] = {
        reinterpret_cast<__cc__ float*>(0ULL),
        reinterpret_cast<__cc__ float*>(32768ULL)
    };
    set_padding(0);
    set_atomic_none();
    set_nd_para(1ULL);
    CrossWait(7);
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1M, lay.gmM, 0, 1, static_cast<uint16_t>(lay.g.nPad), static_cast<uint16_t>(lay.g.kPad),
        0, static_cast<uint16_t>(lay.g.kPad), static_cast<uint16_t>(lay.g.nPad), 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    if (!lay.useGlobEx) {
        CrossSetMte2(7);
    }
    load_cbuf_to_cb(l0b, l1M, 0, static_cast<uint8_t>(lay.g.k1 * lay.g.n1), 1, 0, 0, false, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    int64_t ti = 0;
    for (int64_t r0 = lay.rStart; r0 < lay.rC1End; r0 += kCubeMTile, ++ti) {
        const int32_t cur = static_cast<int32_t>(ti & 1LL);
        const int32_t mCur = ((lay.rC1End - r0) < kCubeMTile)
            ? static_cast<int32_t>(lay.rC1End - r0) : kCubeMTile;
        const int32_t mPad = (mCur + 15) & ~15;
        C14CubeAicLoadTileA(lay, l1A[cur], l0a0, cur, mCur, mPad, ti);
        C14CubeAicMadAndStore(args, lay, l0a0, l0b, l0c[cur], r0, cur, mCur, mPad, ti);
    }
    C14CubeAicDrainMain(ti);
    for (int32_t ph = 0; ph < 3; ++ph) {
        C14CubeAicRunTailPhase(args, lay, l1A[0], l0a0, l0b, l0c[0], ph);
    }
}

#endif

}

#endif

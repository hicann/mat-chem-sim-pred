/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_RESCUE_BATCH_B_H
#define QIJI_KUNIT_CG_RESCUE_BATCH_B_H

#include "kunit_cg_rescue_batch_a.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void RescueFastEftFinish(
    __ubuf__ float* f0, __ubuf__ float* pr0, __ubuf__ float* t10,
    __ubuf__ float* t20, __ubuf__ float* t30, __ubuf__ float* dst,
    int32_t pl, uint8_t rep, uint8_t rep3) {
    vsub(t30, t20, t30, rep3, 1, 1, 1, 8, 8, 8);
    vadd(t10, t10, f0, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(pr0, pr0, t30, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t10, t10, pr0, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t20, t20, t10, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t20, t20, t20 + pl, rep, 1, 1, 1, 8, 8, 8);
    vadd(dst, dst, t20 + 2 * pl, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst, dst, t20, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueFastPrepareWRow(
    __ubuf__ uint32_t* uwOff, uint32_t bW, int32_t m1, int32_t pc,
    __ubuf__ float* uwBrc, __ubuf__ float* uwhBrc, __ubuf__ float* uwlBrc) {
    constexpr int32_t kWBrc = 208;
    __ubuf__ float* uwS = reinterpret_cast<__ubuf__ float*>(35328ULL);
    const uint8_t brcR = static_cast<uint8_t>((pc + 7) >> 3);
    const uint32_t wrow = bW + static_cast<uint32_t>(m1 * 28);
    for (int32_t m2 = 0; m2 < 7; ++m2) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(uwS + m2 * 64),
                uwOff, wrow + static_cast<uint32_t>(m2 * 4), 8, 1);
    }
    pipe_barrier(PIPE_V);
    for (int32_t m2 = 0; m2 < 7; ++m2) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uwBrc + m2 * kWBrc),
              reinterpret_cast<__ubuf__ uint32_t*>(uwS + m2 * 64), 1, 8, brcR);
    }
    pipe_barrier(PIPE_V);
    const uint8_t spR = static_cast<uint8_t>((3 * kWBrc + 63) >> 6);
    float sp = 4097.0f;
    vmuls(uwlBrc, uwBrc + 4 * kWBrc, sp, spR, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwhBrc, uwlBrc, uwBrc + 4 * kWBrc, spR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwhBrc, uwlBrc, uwhBrc, spR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwlBrc, uwBrc + 4 * kWBrc, uwhBrc, spR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueFastMulStageM1(
    const RescueAbBufs& ab, __ubuf__ float* uP, __ubuf__ float* uwBrc,
    __ubuf__ float* uwhBrc, __ubuf__ float* uwlBrc, int32_t m1, int32_t pc, int32_t nh) {
    constexpr int32_t kWBrc = 208;
    const uint8_t pc8 = static_cast<uint8_t>(pc);
    const int32_t pl = pc * nh * 64;
    __ubuf__ float* dst = uP + m1 * pl;
    __ubuf__ float* f0 = uP + 7 * pl;
    __ubuf__ float* pr0 = uP + 10 * pl;
    __ubuf__ float* t10 = uP + 13 * pl;
    __ubuf__ float* t20 = uP + 16 * pl;
    __ubuf__ float* t30 = uP + 19 * pl;
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t bo = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(f0 + q * pl + ho, ab.ub128 + q * 128 + bo, uwBrc + q * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
            vmul(pr0 + q * pl + ho, ab.ub128 + (4 + q) * 128 + bo,
                 uwBrc + (4 + q) * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t10 + q * pl + ho, ab.ubH + q * 128 + bo, uwhBrc + q * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t20 + q * pl + ho, ab.ubH + q * 128 + bo, uwlBrc + q * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t30 + q * pl + ho, ab.ubL + q * 128 + bo, uwhBrc + q * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
        }
        vmul(dst + ho, ab.ub128 + 3 * 128 + bo, uwBrc + 3 * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueFastContractM1(
    const RescueAbBufs& ab, __ubuf__ float* uP, __ubuf__ uint32_t* uwOff,
    uint32_t bW, int32_t m1, int32_t pc, int32_t nh) {
    constexpr int32_t kWBrc = 208;
    const uint8_t pc8 = static_cast<uint8_t>(pc);
    const uint8_t rep = static_cast<uint8_t>(pc * nh);
    const uint8_t rep3 = static_cast<uint8_t>(rep * 3);
    const int32_t pl = static_cast<int32_t>(rep) * 64;
    __ubuf__ float* uwBrc = reinterpret_cast<__ubuf__ float*>(37120ULL);
    __ubuf__ float* uwhBrc = reinterpret_cast<__ubuf__ float*>(43008ULL);
    __ubuf__ float* uwlBrc = reinterpret_cast<__ubuf__ float*>(45568ULL);
    __ubuf__ float* f0 = uP + 7 * pl;
    __ubuf__ float* pr0 = uP + 10 * pl;
    __ubuf__ float* t10 = uP + 13 * pl;
    __ubuf__ float* t20 = uP + 16 * pl;
    __ubuf__ float* t30 = uP + 19 * pl;
    RescueFastPrepareWRow(uwOff, bW, m1, pc, uwBrc, uwhBrc, uwlBrc);
    RescueFastMulStageM1(ab, uP, uwBrc, uwhBrc, uwlBrc, m1, pc, nh);
    vsub(t10, t10, pr0, rep3, 1, 1, 1, 8, 8, 8);
    vadd(t20, t20, t30, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t10, t10, t20, rep3, 1, 1, 1, 8, 8, 8);
    vadd(t20, pr0, f0, rep3, 1, 1, 1, 8, 8, 8);
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t bo = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(t30 + q * pl + ho, ab.ubL + q * 128 + bo, uwlBrc + q * kWBrc, pc8, 1, 1, 0, 8, 0, 1);
        }
    }
    pipe_barrier(PIPE_V);
    vadd(t10, t10, t30, rep3, 1, 1, 1, 8, 8, 8);
    vsub(t30, t20, pr0, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(f0, f0, t30, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RescueFastEftFinish(f0, pr0, t10, t20, t30, uP + m1 * pl, pl, rep, rep3);
}

__aicore__ inline void RescueFastContractA(
    const RescueAbBufs& ab, __ubuf__ float* uP, int32_t pc, int32_t nh) {
    const RescueWorkSlices ws = MakeRescueSlices(uP, pc, nh);
    RescueBatchPrepSplitA(ab, uP, pc, nh);
    RescueBatchMulA3(ab, uP, pc, nh);
    pipe_barrier(PIPE_V);
    vsub(ws.t10, ws.t10, ws.pr0, ws.rep3, 1, 1, 1, 8, 8, 8);
    vadd(ws.t20, ws.t20, ws.t30, ws.rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(ws.t10, ws.t10, ws.t20, ws.rep3, 1, 1, 1, 8, 8, 8);
    vadd(ws.t20, ws.pr0, ws.f0, ws.rep3, 1, 1, 1, 8, 8, 8);
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t ao = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(ws.t30 + q * ws.pl + ho, ws.uwb + (4 + q) * ws.pl + ho,
                 ab.uaL + q * 128 + ao, ws.pc8, 1, 1, 1, 8, 8, 0);
        }
    }
    pipe_barrier(PIPE_V);
    vadd(ws.t10, ws.t10, ws.t30, ws.rep3, 1, 1, 1, 8, 8, 8);
    vsub(ws.t30, ws.t20, ws.pr0, ws.rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* dst = ws.uwb + 3 * ws.pl;
    vsub(ws.f0, ws.f0, ws.t30, ws.rep3, 1, 1, 1, 8, 8, 8);
    for (int32_t h = 0; h < nh; ++h) {
        vmul(dst + h * pc * 64, dst + h * pc * 64, ab.ua128 + 3 * 128 + h * 64, ws.pc8, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    RescueFastEftFinish(ws.f0, ws.pr0, ws.t10, ws.t20, ws.t30, dst, ws.pl, ws.rep, ws.rep3);
    RescueBatchAccumVec(ab.uacc128, dst, pc, nh);
}

__aicore__ inline void RescueFastProcessRowBlock(
    const CgKernelArgs& args, const RescueAbBufs& ab, const int16_t* lp, const int8_t* lmo,
    int32_t poCnt, bool wPreloaded, int32_t nh, int32_t pChk) {
    __ubuf__ uint32_t* uwOff = reinterpret_cast<__ubuf__ uint32_t*>(27904ULL);
    __ubuf__ float* uWRaw = reinterpret_cast<__ubuf__ float*>(28672ULL);
    __ubuf__ float* uP = reinterpret_cast<__ubuf__ float*>(48128ULL);
    const uint32_t bW0 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uWRaw));
    for (int32_t p0 = 0; p0 < poCnt; p0 += pChk) {
        const int32_t pc = ((poCnt - p0) < pChk) ? (poCnt - p0) : pChk;
        RescueBatchSetGatherOff(uwOff, pc, 256u);
        uint32_t bW = bW0;
        if (wPreloaded) {
            bW = bW0 + static_cast<uint32_t>(p0 * 256);
        } else {
            RescueBatchLoadWChunk(args, lp, lmo, p0, pc, uWRaw);
        }
        for (int32_t m1 = 0; m1 < 7; ++m1) {
            RescueFastContractM1(ab, uP, uwOff, bW, m1, pc, nh);
        }
        RescueFastContractA(ab, uP, pc, nh);
        if (!wPreloaded) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
    }
}

static __aicore__ __attribute__((noinline)) void RescueSingleOFast22p(
    const CgKernelArgs& args, __ubuf__ const int32_t* up,
    __ubuf__ const int32_t* uRowsIn, int32_t nRows, int32_t o) {
    if (nRows <= 0) {
        return;
    }
    if (nRows <= 3) {
        for (int32_t i = 0; i < nRows; ++i) {
            RescueOneElemExact(args, up, static_cast<int64_t>(uRowsIn[i]), o, 14336ULL);
        }
        return;
    }
    int16_t lp[256];
    int8_t lmo[256];
    const int32_t poCnt = CollectPathListForO(up, args.pCnt, o, lp, lmo);
    if (poCnt <= 0) {
        return;
    }
    __ubuf__ float* uP = reinterpret_cast<__ubuf__ float*>(48128ULL);
    RescueAbBufs ab = {
        uP, uP + 1024,
        reinterpret_cast<__ubuf__ float*>(14336ULL), reinterpret_cast<__ubuf__ float*>(17920ULL),
        reinterpret_cast<__ubuf__ float*>(19456ULL), reinterpret_cast<__ubuf__ float*>(20992ULL),
        reinterpret_cast<__ubuf__ float*>(24576ULL), reinterpret_cast<__ubuf__ float*>(26112ULL),
        reinterpret_cast<__ubuf__ uint32_t*>(27648ULL), reinterpret_cast<__ubuf__ float*>(28160ULL)
    };
    const bool wPreloaded = (poCnt <= 26);
    if (wPreloaded) {
        RescueBatchPreloadW(args, lp, lmo, poCnt, reinterpret_cast<__ubuf__ float*>(28672ULL));
    }
    for (int32_t r0 = 0; r0 < nRows; r0 += 128) {
        const int32_t nr = ((nRows - r0) < 128) ? (nRows - r0) : 128;
        const int32_t nh = (nr > 64) ? 2 : 1;
        int32_t rReg[128];
        RescueBatchLoadAndSplitAb(args, ab, uRowsIn, r0, nr, nh, rReg);
        if (wPreloaded && r0 == 0) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
        RescueFastProcessRowBlock(args, ab, lp, lmo, poCnt, wPreloaded, nh, (nh == 1) ? 26 : 13);
        RescueBatchWriteBack(args, ab.uacc128, uP, rReg, nr, o);
    }
}

#endif

}

#endif

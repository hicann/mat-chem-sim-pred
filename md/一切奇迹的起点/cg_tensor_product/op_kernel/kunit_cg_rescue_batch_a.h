/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_RESCUE_BATCH_A_H
#define QIJI_KUNIT_CG_RESCUE_BATCH_A_H

#include "kunit_cg_rescue_one.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

struct RescueAbBufs {
    __ubuf__ float* uaIn;
    __ubuf__ float* ubIn;
    __ubuf__ float* ua128;
    __ubuf__ float* uaH;
    __ubuf__ float* uaL;
    __ubuf__ float* ub128;
    __ubuf__ float* ubH;
    __ubuf__ float* ubL;
    __ubuf__ uint32_t* urowOff;
    __ubuf__ float* uacc128;
};

__aicore__ inline void RescueBatchSetGatherOff(
    __ubuf__ uint32_t* offBuf, int32_t validCnt, uint32_t strideBytes) {
    for (int32_t i = 0; i < 64; ++i) {
        offBuf[i] = (i < validCnt) ? (static_cast<uint32_t>(i) * strideBytes) : 0u;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
}

__aicore__ inline void RescueBatchGatherHalfAb(
    const RescueAbBufs& ab, int32_t halfIdx, int32_t validCnt) {
    RescueBatchSetGatherOff(ab.urowOff, validCnt, 32u);
    const uint32_t bA = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ab.uaIn + halfIdx * 512));
    const uint32_t bB = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ab.ubIn + halfIdx * 512));
    const int32_t dstOff = halfIdx * 64;
    for (int32_t m = 0; m < 7; ++m) {
        const uint32_t off = static_cast<uint32_t>(m * 4);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ab.ua128 + m * 128 + dstOff), ab.urowOff, bA + off, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(ab.ub128 + m * 128 + dstOff), ab.urowOff, bB + off, 8, 1);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
}

__aicore__ inline void RescueBatchLoadAndSplitAb(
    const CgKernelArgs& args, const RescueAbBufs& ab,
    __ubuf__ const int32_t* uRows, int32_t rBase, int32_t nr, int32_t nh, int32_t* rLoc) {
    for (int32_t i = 0; i < nr; ++i) {
        const int32_t rv = uRows[rBase + i];
        rLoc[i] = rv;
        const int64_t r = static_cast<int64_t>(rv);
        copy_gm_to_ubuf_align_b32(ab.uaIn + i * 8, const_cast<__gm__ float*>(args.a + r * 7),
                                  0, 1, 28u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ab.ubIn + i * 8, const_cast<__gm__ float*>(args.b + r * 7),
                                  0, 1, 28u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    SetNormMask(-1ULL, -1ULL);
    float zeroVal = 0.0f;
    vector_dup(ab.uacc128, zeroVal, static_cast<uint8_t>(nh), 1, 1, 8, 0);
    RescueBatchGatherHalfAb(ab, 0, (nr < 64) ? nr : 64);
    if (nh == 2) {
        RescueBatchGatherHalfAb(ab, 1, nr - 64);
    }
    pipe_barrier(PIPE_V);
    float sp = 4097.0f;
    vmuls(ab.uaL, ab.ua128 + 4 * 128, sp, 6, 1, 1, 8, 8);
    vmuls(ab.ubL, ab.ub128 + 4 * 128, sp, 6, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(ab.uaH, ab.uaL, ab.ua128 + 4 * 128, 6, 1, 1, 1, 8, 8, 8);
    vsub(ab.ubH, ab.ubL, ab.ub128 + 4 * 128, 6, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(ab.uaH, ab.uaL, ab.uaH, 6, 1, 1, 1, 8, 8, 8);
    vsub(ab.ubH, ab.ubL, ab.ubH, 6, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(ab.uaL, ab.ua128 + 4 * 128, ab.uaH, 6, 1, 1, 1, 8, 8, 8);
    vsub(ab.ubL, ab.ub128 + 4 * 128, ab.ubH, 6, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueBatchLoadWChunk(
    const CgKernelArgs& args, const int16_t* lp, const int8_t* lmo,
    int32_t p0, int32_t pc, __ubuf__ float* uWRaw) {
    const int32_t wStride = args.loRows * 49;
    for (int32_t j = 0; j < pc; ++j) {
        const int64_t woff = static_cast<int64_t>(lp[p0 + j]) * wStride
                           + static_cast<int64_t>(lmo[p0 + j]) * 49;
        copy_gm_to_ubuf_align_b32(
            uWRaw + j * 64, const_cast<__gm__ float*>(args.w + woff), 0, 1, 196u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
}

__aicore__ inline void RescueBatchPrepSplitA(
    const RescueAbBufs& ab, __ubuf__ float* uP, int32_t pc, int32_t nh) {
    const uint8_t pc8 = static_cast<uint8_t>(pc);
    const uint8_t rep3 = static_cast<uint8_t>(pc * nh * 3);
    const int32_t pl = pc * nh * 64;
    __ubuf__ float* uwb = uP;
    __ubuf__ float* f0 = uP + 7 * pl;
    __ubuf__ float* pr0 = uP + 10 * pl;
    __ubuf__ float* t10 = uP + 13 * pl;
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t ao = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(f0 + q * pl + ho, uwb + q * pl + ho, ab.ua128 + q * 128 + ao, pc8, 1, 1, 1, 8, 8, 0);
            vmul(pr0 + q * pl + ho, uwb + (4 + q) * pl + ho,
                 ab.ua128 + (4 + q) * 128 + ao, pc8, 1, 1, 1, 8, 8, 0);
        }
    }
    float sp = 4097.0f;
    vmuls(t10, uwb + 4 * pl, sp, rep3, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwb, t10, uwb + 4 * pl, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwb, t10, uwb, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwb + 4 * pl, uwb + 4 * pl, uwb, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueBatchAccumVec(
    __ubuf__ float* uacc128, __ubuf__ float* src, int32_t pc, int32_t nh) {
    for (int32_t j = 0; j < pc; ++j) {
        vadd(uacc128, uacc128, src + j * 64, 1, 1, 1, 1, 8, 8, 8);
        if (nh == 2) {
            vadd(uacc128 + 64, uacc128 + 64, src + (pc + j) * 64, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void RescueBatchWriteBack(
    const CgKernelArgs& args, __ubuf__ float* uacc128, __ubuf__ float* uoWb,
    const int32_t* rLoc, int32_t nr, int32_t o) {
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uoWb), reinterpret_cast<__ubuf__ uint32_t*>(uacc128),
          1, 8, static_cast<uint8_t>((nr + 7) >> 3));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    for (int32_t j = 0; j < nr; ++j) {
        copy_ubuf_to_gm_align_b32(
            args.out + static_cast<int64_t>(rLoc[j]) * args.width + o,
            uoWb + j * 8, 0, 1, 4u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
}

__aicore__ inline void RescueCubeEftReduce(
    __ubuf__ float* f0, __ubuf__ float* pr0, __ubuf__ float* t10,
    __ubuf__ float* t20, __ubuf__ float* t30, __ubuf__ float* t40,
    uint8_t rep3) {
    vsub(t10, t10, pr0, rep3, 1, 1, 1, 8, 8, 8);
    vadd(t20, t20, t30, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t10, t10, t20, rep3, 1, 1, 1, 8, 8, 8);
    vadd(t30, pr0, f0, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t10, t10, t40, rep3, 1, 1, 1, 8, 8, 8);
    vsub(t20, t30, pr0, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(t40, t30, t20, rep3, 1, 1, 1, 8, 8, 8);
    vsub(f0, f0, t20, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(t40, pr0, t40, rep3, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RescueCubeEftSum(
    __ubuf__ float* f0, __ubuf__ float* t10, __ubuf__ float* t20,
    __ubuf__ float* t30, __ubuf__ float* t40, __ubuf__ float* dst,
    int32_t pl, uint8_t rep, uint8_t rep3) {
    pipe_barrier(PIPE_V);
    vadd(t40, t40, f0, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t40, t40, t10, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t30, t30, t40, rep3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t30, t30, t30 + pl, rep, 1, 1, 1, 8, 8, 8);
    vadd(t30 + 2 * pl, t30 + 2 * pl, t20, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst, t30, t30 + 2 * pl, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueCubePrepWRow(
    __ubuf__ uint32_t* uwOff, uint32_t curBaseW, int32_t m1, int32_t pc,
    __ubuf__ float* uwBrc, __ubuf__ float* uwhBrc, __ubuf__ float* uwlBrc) {
    constexpr int32_t kBrcStr = 144;
    __ubuf__ float* uwS = reinterpret_cast<__ubuf__ float*>(45312ULL);
    const uint8_t wbBrcRep = static_cast<uint8_t>((pc + 7) >> 3);
    const uint8_t wspRep = static_cast<uint8_t>((3 * kBrcStr + 63) >> 6);
    const uint32_t wbBase = curBaseW + static_cast<uint32_t>(m1 * 28);
    for (int32_t m2 = 0; m2 < 7; ++m2) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(uwS + m2 * 64),
                uwOff, wbBase + static_cast<uint32_t>(m2 * 4), 8, 1);
    }
    pipe_barrier(PIPE_V);
    for (int32_t m2 = 0; m2 < 7; ++m2) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uwBrc + m2 * kBrcStr),
              reinterpret_cast<__ubuf__ uint32_t*>(uwS + m2 * 64), 1, 8, wbBrcRep);
    }
    pipe_barrier(PIPE_V);
    float sp = 4097.0f;
    vmuls(uwlBrc, uwBrc + 4 * kBrcStr, sp, wspRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwhBrc, uwlBrc, uwBrc + 4 * kBrcStr, wspRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwhBrc, uwlBrc, uwhBrc, wspRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uwlBrc, uwBrc + 4 * kBrcStr, uwhBrc, wspRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueCubeContractM1(
    const RescueAbBufs& ab, __ubuf__ float* uP, __ubuf__ uint32_t* uwOff,
    uint32_t curBaseW, int32_t m1, int32_t pc, int32_t nh) {
    constexpr int32_t kBrcStr = 144;
    const uint8_t pc8 = static_cast<uint8_t>(pc);
    const uint8_t rep = static_cast<uint8_t>(pc * nh);
    const uint8_t rep3 = static_cast<uint8_t>(rep * 3);
    const int32_t pl = static_cast<int32_t>(rep) * 64;
    __ubuf__ float* uwBrc = reinterpret_cast<__ubuf__ float*>(47104ULL);
    __ubuf__ float* uwhBrc = reinterpret_cast<__ubuf__ float*>(51200ULL);
    __ubuf__ float* uwlBrc = reinterpret_cast<__ubuf__ float*>(53248ULL);
    __ubuf__ float* f0 = uP + 7 * pl;
    __ubuf__ float* pr0 = uP + 10 * pl;
    __ubuf__ float* t10 = uP + 13 * pl;
    __ubuf__ float* t20 = uP + 16 * pl;
    __ubuf__ float* t30 = uP + 19 * pl;
    __ubuf__ float* t40 = uP + 22 * pl;
    RescueCubePrepWRow(uwOff, curBaseW, m1, pc, uwBrc, uwhBrc, uwlBrc);
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t bo = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(f0 + q * pl + ho, ab.ub128 + q * 128 + bo, uwBrc + q * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
            vmul(pr0 + q * pl + ho, ab.ub128 + (4 + q) * 128 + bo,
                 uwBrc + (4 + q) * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t10 + q * pl + ho, ab.ubH + q * 128 + bo, uwhBrc + q * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t20 + q * pl + ho, ab.ubH + q * 128 + bo, uwlBrc + q * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t30 + q * pl + ho, ab.ubL + q * 128 + bo, uwhBrc + q * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
            vmul(t40 + q * pl + ho, ab.ubL + q * 128 + bo, uwlBrc + q * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
        }
    }
    pipe_barrier(PIPE_V);
    RescueCubeEftReduce(f0, pr0, t10, t20, t30, t40, rep3);
    for (int32_t h = 0; h < nh; ++h) {
        vmul(t20 + h * pc * 64, ab.ub128 + 3 * 128 + h * 64, uwBrc + 3 * kBrcStr, pc8, 1, 1, 0, 8, 0, 1);
    }
    RescueCubeEftSum(f0, t10, t20, t30, t40, uP + m1 * pl, pl, rep, rep3);
}

__aicore__ inline void RescueBatchMulA3(
    const RescueAbBufs& ab, __ubuf__ float* uP, int32_t pc, int32_t nh) {
    const uint8_t pc8 = static_cast<uint8_t>(pc);
    const int32_t pl = pc * nh * 64;
    __ubuf__ float* uwb = uP;
    __ubuf__ float* t10 = uP + 13 * pl;
    __ubuf__ float* t20 = uP + 16 * pl;
    __ubuf__ float* t30 = uP + 19 * pl;
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t ao = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(t10 + q * pl + ho, uwb + q * pl + ho, ab.uaH + q * 128 + ao, pc8, 1, 1, 1, 8, 8, 0);
            vmul(t20 + q * pl + ho, uwb + q * pl + ho, ab.uaL + q * 128 + ao, pc8, 1, 1, 1, 8, 8, 0);
            vmul(t30 + q * pl + ho, uwb + (4 + q) * pl + ho, ab.uaH + q * 128 + ao, pc8, 1, 1, 1, 8, 8, 0);
        }
    }
}

struct RescueWorkSlices {
    uint8_t pc8;
    uint8_t rep;
    uint8_t rep3;
    int32_t pl;
    __ubuf__ float* uwb;
    __ubuf__ float* f0;
    __ubuf__ float* pr0;
    __ubuf__ float* t10;
    __ubuf__ float* t20;
    __ubuf__ float* t30;
    __ubuf__ float* t40;
};

__aicore__ inline RescueWorkSlices MakeRescueSlices(__ubuf__ float* uP, int32_t pc, int32_t nh) {
    RescueWorkSlices ws;
    ws.pc8 = static_cast<uint8_t>(pc);
    ws.rep = static_cast<uint8_t>(pc * nh);
    ws.rep3 = static_cast<uint8_t>(ws.rep * 3);
    ws.pl = static_cast<int32_t>(ws.rep) * 64;
    ws.uwb = uP;
    ws.f0 = uP + 7 * ws.pl;
    ws.pr0 = uP + 10 * ws.pl;
    ws.t10 = uP + 13 * ws.pl;
    ws.t20 = uP + 16 * ws.pl;
    ws.t30 = uP + 19 * ws.pl;
    ws.t40 = uP + 22 * ws.pl;
    return ws;
}

__aicore__ inline void RescueCubeContractA(
    const RescueAbBufs& ab, __ubuf__ float* uP, int32_t pc, int32_t nh) {
    const RescueWorkSlices ws = MakeRescueSlices(uP, pc, nh);
    RescueBatchPrepSplitA(ab, uP, pc, nh);
    RescueBatchMulA3(ab, uP, pc, nh);
    for (int32_t h = 0; h < nh; ++h) {
        const int32_t ho = h * pc * 64;
        const int32_t ao = h * 64;
        for (int32_t q = 0; q < 3; ++q) {
            vmul(ws.t40 + q * ws.pl + ho, ws.uwb + (4 + q) * ws.pl + ho,
                 ab.uaL + q * 128 + ao, ws.pc8, 1, 1, 1, 8, 8, 0);
        }
    }
    pipe_barrier(PIPE_V);
    RescueCubeEftReduce(ws.f0, ws.pr0, ws.t10, ws.t20, ws.t30, ws.t40, ws.rep3);
    for (int32_t h = 0; h < nh; ++h) {
        vmul(ws.t20 + h * pc * 64, ws.uwb + 3 * ws.pl + h * pc * 64,
             ab.ua128 + 3 * 128 + h * 64, ws.pc8, 1, 1, 1, 8, 8, 0);
    }
    RescueCubeEftSum(ws.f0, ws.t10, ws.t20, ws.t30, ws.t40, ws.t30, ws.pl, ws.rep, ws.rep3);
    RescueBatchAccumVec(ab.uacc128, ws.t30, pc, nh);
}

__aicore__ inline void RescueCubeProcessRowBlock(
    const CgKernelArgs& args, const RescueAbBufs& ab, const int16_t* plistP, const int8_t* plistMo,
    int32_t poCnt, bool wCached, int32_t nh, int32_t pChk) {
    __ubuf__ uint32_t* uwOff = reinterpret_cast<__ubuf__ uint32_t*>(40448ULL);
    __ubuf__ float* uP = reinterpret_cast<__ubuf__ float*>(57088ULL);
    __ubuf__ float* uWAll = reinterpret_cast<__ubuf__ float*>(172288ULL);
    __ubuf__ float* uWRaw = reinterpret_cast<__ubuf__ float*>(188672ULL);
    for (int32_t pi0 = 0; pi0 < poCnt; pi0 += pChk) {
        const int32_t pc = ((poCnt - pi0) < pChk) ? (poCnt - pi0) : pChk;
        RescueBatchSetGatherOff(uwOff, pc, 256u);
        uint32_t curBaseW = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uWRaw));
        if (wCached) {
            curBaseW = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uWAll + pi0 * 64));
        } else {
            RescueBatchLoadWChunk(args, plistP, plistMo, pi0, pc, uWRaw);
        }
        for (int32_t m1 = 0; m1 < 7; ++m1) {
            RescueCubeContractM1(ab, uP, uwOff, curBaseW, m1, pc, nh);
        }
        RescueCubeContractA(ab, uP, pc, nh);
        if (!wCached) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
    }
}

__aicore__ inline void RescueBatchPreloadW(
    const CgKernelArgs& args, const int16_t* plistP, const int8_t* plistMo,
    int32_t poCnt, __ubuf__ float* uDst) {
    const int32_t wStride = args.loRows * 49;
    for (int32_t j = 0; j < poCnt; ++j) {
        const int64_t woff = static_cast<int64_t>(plistP[j]) * wStride + static_cast<int64_t>(plistMo[j]) * 49;
        copy_gm_to_ubuf_align_b32(
            uDst + j * 64, const_cast<__gm__ float*>(args.w + woff), 0, 1, 196u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
}

static __aicore__ __attribute__((noinline)) void RescueSingleOCube(
    const CgKernelArgs& args, __ubuf__ const int32_t* up,
    __ubuf__ const int32_t* uRows, int32_t nRows, int32_t o) {
    if (nRows <= 0) {
        return;
    }
    if (nRows <= 3) {
        for (int32_t i = 0; i < nRows; ++i) {
            RescueOneElemExact(args, up, static_cast<int64_t>(uRows[i]), o, 18688ULL);
        }
        return;
    }
    int16_t plistP[256];
    int8_t plistMo[256];
    const int32_t poCnt = CollectPathListForO(up, args.pCnt, o, plistP, plistMo);
    if (poCnt <= 0) {
        return;
    }
    RescueAbBufs ab = {
        reinterpret_cast<__ubuf__ float*>(18688ULL), reinterpret_cast<__ubuf__ float*>(22784ULL),
        reinterpret_cast<__ubuf__ float*>(26880ULL), reinterpret_cast<__ubuf__ float*>(30464ULL),
        reinterpret_cast<__ubuf__ float*>(32000ULL), reinterpret_cast<__ubuf__ float*>(33536ULL),
        reinterpret_cast<__ubuf__ float*>(37120ULL), reinterpret_cast<__ubuf__ float*>(38656ULL),
        reinterpret_cast<__ubuf__ uint32_t*>(40192ULL), reinterpret_cast<__ubuf__ float*>(40704ULL)
    };
    const bool wCached = (poCnt <= 64);
    if (wCached) {
        RescueBatchPreloadW(args, plistP, plistMo, poCnt, reinterpret_cast<__ubuf__ float*>(172288ULL));
    }
    for (int32_t rB = 0; rB < nRows; rB += 128) {
        const int32_t nr = ((nRows - rB) < 128) ? (nRows - rB) : 128;
        const int32_t nh = (nr > 64) ? 2 : 1;
        int32_t rLoc[128];
        RescueBatchLoadAndSplitAb(args, ab, uRows, rB, nr, nh, rLoc);
        if (wCached && rB == 0) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
        RescueCubeProcessRowBlock(args, ab, plistP, plistMo, poCnt, wCached, nh, (nh == 1) ? 18 : 9);
        RescueBatchWriteBack(args, ab.uacc128, reinterpret_cast<__ubuf__ float*>(41216ULL), rLoc, nr, o);
    }
}

#endif

}

#endif

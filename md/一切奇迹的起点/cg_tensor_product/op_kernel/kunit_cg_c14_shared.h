/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_SHARED_H
#define QIJI_KUNIT_CG_C14_SHARED_H

#include "kunit_cg_general.h"

namespace qiji_cg_prod {

struct C14CoreGeom {
    int32_t kPad;
    int32_t nPad;
    int32_t k1;
    int32_t n1;
    int64_t nb;
    int32_t naiv;
    int64_t cid;
    int64_t vid;
    int32_t sub;
};

__aicore__ inline C14CoreGeom BuildC14CoreGeom(const CgKernelArgs& args) {
    C14CoreGeom g;
    g.kPad = args.w1 * ((args.w2 + 7) & ~7);
    g.nPad = (args.width + 15) & ~15;
    g.k1 = g.kPad >> 3;
    g.n1 = g.nPad >> 4;
    g.nb = static_cast<int64_t>(AscendC::GetBlockNum());
    g.naiv = static_cast<int32_t>(g.nb * 2LL);
    g.cid = 0;
    g.vid = 0;
    g.sub = 0;
#ifdef __DAV_C220_CUBE__
    g.cid = static_cast<int64_t>(AscendC::GetBlockIdx());
#endif
#ifdef __DAV_C220_VEC__
    g.vid = static_cast<int64_t>(AscendC::GetBlockIdx());
    g.cid = g.vid >> 1;
    g.sub = static_cast<int32_t>(g.vid & 1LL);
#endif
    return g;
}

#ifdef __DAV_C220_VEC__

__aicore__ inline bool C14VecInitPathAndPad(
    const CgKernelArgs& args, __ubuf__ int32_t* up, __ubuf__ uint32_t* up8Off,
    __ubuf__ float* uaRaw0, __ubuf__ float* uaRaw1, __ubuf__ float* ubRaw0, __ubuf__ float* ubRaw1) {
    copy_gm_to_ubuf(up, const_cast<__gm__ int32_t*>(args.path),
                    0, 1, CeilBlocks32(static_cast<uint32_t>(args.pCnt * 16)), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    InitPad8GatherOffsets(up8Off);
    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uaRaw0 + 448, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(uaRaw1 + 448, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(ubRaw0 + 448, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(ubRaw1 + 448, zeroVal, 1, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    return CheckAllPathsBad(up, args.pCnt, args.width, args.loRows);
}

__aicore__ inline void C14LoadWeightChunk49(
    const CgKernelArgs& args, const int16_t* lp, const int8_t* lmo,
    int32_t j0, int32_t jc, __ubuf__ float* uWO, __ubuf__ float* uWSq) {
    const int32_t wStrideP = args.loRows * 49;
    for (int32_t j = 0; j < jc; ++j) {
        const int64_t woff = static_cast<int64_t>(lp[j0 + j]) * wStrideP
                           + static_cast<int64_t>(lmo[j0 + j]) * 49;
        copy_gm_to_ubuf_align_b32(
            uWO + j * 64, const_cast<__gm__ float*>(args.w + woff), 0, 1, 196u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    SetNormMask(0ULL, 0x0001FFFFFFFFFFFFULL);
    vmul(uWSq, uWO, uWO, static_cast<uint8_t>(jc), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void C14BuildOuter7x7(
    __ubuf__ float* uaRaw, __ubuf__ float* ubRaw, __ubuf__ float* uaPad8, __ubuf__ float* ubPad8,
    __ubuf__ float* uaBrc, __ubuf__ float* uabNd, __ubuf__ uint32_t* up8Off, int32_t rows) {
    SetNormMask(-1ULL, -1ULL);
    const uint8_t rep8 = static_cast<uint8_t>((rows + 7) >> 3);
    const uint32_t baseA = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uaRaw));
    const uint32_t baseB = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ubRaw));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(uaPad8), up8Off, baseA, 8, rep8);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ubPad8), up8Off, baseB, 8, rep8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uaBrc), reinterpret_cast<__ubuf__ uint32_t*>(uaRaw),
          1, 8, static_cast<uint8_t>((rows * 7 + 7) >> 3));
    pipe_barrier(PIPE_V);
    for (int32_t m1 = 0; m1 < 7; ++m1) {
        vmul(uabNd + m1 * 8, uaBrc + m1 * 8, ubPad8, rep8, 7, 7, 1, 56, 56, 8);
    }
}

__aicore__ inline float C14ComputeSabAndMax(
    __ubuf__ float* uaPad8, __ubuf__ float* ubPad8, __ubuf__ float* usTmp0, __ubuf__ float* usTmp1,
    __ubuf__ float* saV, __ubuf__ float* sbV, int32_t rows) {
    const uint8_t rep8 = static_cast<uint8_t>((rows + 7) >> 3);
    vmul(usTmp0, uaPad8, uaPad8, rep8, 1, 1, 1, 8, 8, 8);
    vmul(usTmp1, ubPad8, ubPad8, rep8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcgadd(saV, usTmp0, rep8, 1, 1, 8);
    vcgadd(sbV, usTmp1, rep8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vmul(saV, saV, sbV, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (rows < 64) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
        for (int32_t lr = rows; lr < 64; ++lr) {
            saV[lr] = 0.0f;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    }
    vcmax(sbV, saV, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    return sbV[0];
}

__aicore__ inline void C14VecDotRows(
    __ubuf__ float* uMNd, __ubuf__ float* uabNd, __ubuf__ float* udot, __ubuf__ float* ud8,
    __ubuf__ float* uoRow, int32_t rows, int32_t width, int32_t outRowS) {
    const uint8_t wU8 = static_cast<uint8_t>(width);
    const uint8_t w8U8 = static_cast<uint8_t>((width + 7) >> 3);
    for (int32_t i = 0; i < rows; i += 4) {
        const int32_t cnt4 = ((rows - i) < 4) ? (rows - i) : 4;
        SetNormMask(0ULL, 0x00FFFFFFFFFFFFFFULL);
        for (int32_t u = 0; u < cnt4; ++u) {
            vmul(udot + u * 2048, uMNd, uabNd + (i + u) * 56, wU8, 1, 1, 1, 7, 7, 0);
        }
        pipe_barrier(PIPE_V);
        for (int32_t u = 0; u < cnt4; ++u) {
            vcgadd(ud8 + u * 256, udot + u * 2048, wU8, 1, 1, 7);
        }
        pipe_barrier(PIPE_V);
        SetNormMask(-1ULL, -1ULL);
        for (int32_t u = 0; u < cnt4; ++u) {
            vcgadd(uoRow + (i + u) * outRowS, ud8 + u * 256, w8U8, 1, 1, 8);
        }
        pipe_barrier(PIPE_V);
    }
}

struct C14TailEvalBufs {
    __ubuf__ float* uMNd;
    __ubuf__ uint32_t* up8Off;
    __ubuf__ float* uaRaw0;
    __ubuf__ float* ubRaw0;
    __ubuf__ float* uaPad8;
    __ubuf__ float* ubPad8;
    __ubuf__ float* uaBrc;
    __ubuf__ float* uabNd0;
    __ubuf__ float* udot;
    __ubuf__ float* ud8;
    __ubuf__ float* uoutSc;
    __ubuf__ float* usab0;
    __ubuf__ float* usTmp0;
    __ubuf__ float* usTmp1;
    __ubuf__ uint64_t* ucmpM;
};

__aicore__ inline uint8_t C14TailDotAndCmp(
    const CgKernelArgs& args, const C14TailEvalBufs& tb,
    int64_t r, int32_t rows, __ubuf__ float* uoDst, int32_t outRowS,
    bool storeGm, float maxWl2Sq) {
    copy_gm_to_ubuf_align_b32(tb.uaRaw0, const_cast<__gm__ float*>(args.a + r * 7),
                              0, 1, static_cast<uint32_t>(rows * 28), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(tb.ubRaw0, const_cast<__gm__ float*>(args.b + r * 7),
                              0, 1, static_cast<uint32_t>(rows * 28), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    C14BuildOuter7x7(tb.uaRaw0, tb.ubRaw0, tb.uaPad8, tb.ubPad8, tb.uaBrc, tb.uabNd0, tb.up8Off, rows);
    pipe_barrier(PIPE_V);
    C14VecDotRows(tb.uMNd, tb.uabNd0, tb.udot, tb.ud8, uoDst, rows, args.width, outRowS);
    if (storeGm) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(
            args.out + r * args.width, uoDst, 0,
            static_cast<uint16_t>(rows), static_cast<uint32_t>(args.width * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    SetNormMask(-1ULL, -1ULL);
    const uint8_t nw2 = static_cast<uint8_t>((rows * outRowS + 63) >> 6);
    vmul(tb.uoutSc, uoDst, uoDst, nw2, 1, 1, 1, 8, 8, 8);
    const float maxSab = C14ComputeSabAndMax(
        tb.uaPad8, tb.ubPad8, tb.usTmp0, tb.usTmp1, tb.usab0, tb.usab0 + 64, rows);
    float thrVal = maxSab * maxWl2Sq;
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(tb.ucmpM), tb.uoutSc, thrVal, nw2, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    return nw2;
}

__aicore__ inline void C14BuildInvWl2Table(
    __ubuf__ const float* uWl2Sq, __ubuf__ float* uInv, int32_t width, float& maxWl2Sq, float* invW) {
    maxWl2Sq = 0.0f;
    for (int32_t o = 0; o < width; ++o) {
        const float v = uWl2Sq[o];
        if (v > maxWl2Sq) {
            maxWl2Sq = v;
        }
        invW[o] = (v > 1e-30f) ? (1.0f / v) : 0.0f;
    }
    for (int32_t r = 0; r < 8; ++r) {
        for (int32_t o = 0; o < width; ++o) {
            uInv[r * width + o] = invW[o];
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    float oneVal = 1.0f;
    SetNormMask(-1ULL, -1ULL);
    for (int32_t dr = 8; dr < 64; dr <<= 1) {
        const uint8_t nrep = static_cast<uint8_t>((dr * width + 63) >> 6);
        vmuls(uInv + dr * width, uInv, oneVal, nrep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void C14ComputeChBounds(
    int64_t vid, int32_t totCh, int32_t naiv, int32_t& cBeg, int32_t& cEnd) {
    cBeg = static_cast<int32_t>(vid);
    cEnd = cBeg + 1;
    if (totCh > naiv) {
        cBeg = SafeDiv32(static_cast<int32_t>(vid) * totCh, naiv);
        cEnd = SafeDiv32((static_cast<int32_t>(vid) + 1) * totCh, naiv);
    }
}

__aicore__ inline void C14FallbackGeneralAll(
    const CgKernelArgs& args, int64_t vid, int32_t naiv) {
    const int64_t gPer = SafeCeilDiv64(args.bn, static_cast<int64_t>(naiv));
    const int64_t gr0 = vid * gPer;
    int64_t gr1 = gr0 + gPer;
    if (gr1 > args.bn) {
        gr1 = args.bn;
    }
    if (gr0 < gr1) {
        RunGeneralRows(args, gr0, gr1);
    }
}

__aicore__ inline int32_t C14IdxToLocalRow(int32_t idx, int32_t width) {
    if (width == 25) {
        return (idx * 10486) >> 18;
    }
    return SafeDiv32(idx, width);
}

#endif

}

#endif

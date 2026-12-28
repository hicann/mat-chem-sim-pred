/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_CUBE_MBUILD_H
#define QIJI_KUNIT_CG_C14_CUBE_MBUILD_H

#include "kunit_cg_c14_cube_aic.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void C14CubeAccumWeightChunk(
    const CgKernelArgs& args, const int16_t* lp, const int8_t* lmo, int32_t j0, int32_t jc,
    __ubuf__ float* uWO, __ubuf__ float* uWSq, __ubuf__ float* uMAcc, __ubuf__ float* uSAcc) {
    C14LoadWeightChunk49(args, lp, lmo, j0, jc, uWO, uWSq);
    for (int32_t j = 0; j < jc; j += 4) {
        const int32_t c4 = ((jc - j) < 4) ? (jc - j) : 4;
        for (int32_t q = 0; q < c4; ++q) {
            vadd(uMAcc + q * 64, uMAcc + q * 64, uWO + (j + q) * 64, 1, 1, 1, 1, 8, 8, 8);
            vadd(uSAcc + q * 64, uSAcc + q * 64, uWSq + (j + q) * 64, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

__aicore__ inline void C14CubeWriteZeroBadO(
    const C14CubeLayout& lay, int32_t o, __ubuf__ float* uMExp, __ubuf__ float* uSqOut) {
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uMExp, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(uSqOut, zeroVal, 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(lay.gmMSh + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
    copy_ubuf_to_gm(lay.gmWl2Sh + o * 8, uSqOut, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

__aicore__ inline void C14CubeFinalizeGlobalO(
    const C14CubeLayout& lay, __ubuf__ uint32_t* uexp56, int32_t o, float alphaSq) {
    __ubuf__ float* uMAcc = reinterpret_cast<__ubuf__ float*>(141312ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(142336ULL);
    __ubuf__ float* uMExp = reinterpret_cast<__ubuf__ float*>(143360ULL);
    __ubuf__ float* uSqOut = reinterpret_cast<__ubuf__ float*>(143616ULL);
    SetNormMask(0ULL, 0x0001FFFFFFFFFFFFULL);
    vadd(uMAcc, uMAcc, uMAcc + 128, 2, 1, 1, 1, 8, 8, 8);
    vadd(uSAcc, uSAcc, uSAcc + 128, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(uMAcc, uMAcc, uMAcc + 64, 1, 1, 1, 1, 8, 8, 8);
    vadd(uSAcc, uSAcc, uSAcc + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    SetNormMask(-1ULL, -1ULL);
    const uint32_t baseMacc = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uMAcc));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(uMExp), uexp56, baseMacc, 8, 1);
    vcgadd(uSqOut, uSAcc, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(uSqOut, uSqOut, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vmuls(uSqOut, uSqOut, alphaSq, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(lay.gmMSh + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
    copy_ubuf_to_gm(lay.gmWl2Sh + o * 8, uSqOut, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

__aicore__ inline void C14CubeBuildMGlobalO(
    const CgKernelArgs& args, const C14CubeLayout& lay, __ubuf__ const int32_t* up,
    __ubuf__ uint32_t* uexp56, int32_t o, bool badPath, float alphaSq) {
    __ubuf__ float* uWO = reinterpret_cast<__ubuf__ float*>(108544ULL);
    __ubuf__ float* uWSq = reinterpret_cast<__ubuf__ float*>(124928ULL);
    __ubuf__ float* uMAcc = reinterpret_cast<__ubuf__ float*>(141312ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(142336ULL);
    __ubuf__ float* uMExp = reinterpret_cast<__ubuf__ float*>(143360ULL);
    __ubuf__ float* uSqOut = reinterpret_cast<__ubuf__ float*>(143616ULL);
    if (badPath) {
        C14CubeWriteZeroBadO(lay, o, uMExp, uSqOut);
        return;
    }
    int16_t lp[256];
    int8_t lmo[256];
    const int32_t poCnt = CollectPathListForO(up, args.pCnt, o, lp, lmo);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uMAcc, zeroVal, 4, 1, 1, 8, 0);
    vector_dup(uSAcc, zeroVal, 4, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (int32_t j0 = 0; j0 < poCnt; j0 += 64) {
        const int32_t jc = ((poCnt - j0) < 64) ? (poCnt - j0) : 64;
        C14CubeAccumWeightChunk(args, lp, lmo, j0, jc, uWO, uWSq, uMAcc, uSAcc);
    }
    C14CubeFinalizeGlobalO(lay, uexp56, o, alphaSq);
}

__aicore__ inline void C14CubeBuildMGlobal(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ubuf__ const int32_t* up, bool badPath, float alphaSq) {
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uMNd = reinterpret_cast<__ubuf__ float*>(4352ULL);
    __ubuf__ float* uWO = reinterpret_cast<__ubuf__ float*>(108544ULL);
    __ubuf__ float* uMExp = reinterpret_cast<__ubuf__ float*>(143360ULL);
    __ubuf__ uint32_t* uexp56 = reinterpret_cast<__ubuf__ uint32_t*>(143872ULL);

    InitExp56GatherOffsets(uexp56);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    for (int32_t o = static_cast<int32_t>(lay.g.vid); o < args.width; o += lay.g.naiv) {
        C14CubeBuildMGlobalO(args, lay, up, uexp56, o, badPath, alphaSq);
    }
    if (lay.g.vid == 0 && args.width < lay.g.nPad) {
        float zeroVal = 0.0f;
        SetNormMask(-1ULL, -1ULL);
        vector_dup(uMExp, zeroVal, 1, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        for (int32_t o = args.width; o < lay.g.nPad; ++o) {
            copy_ubuf_to_gm(lay.gmMSh + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
        }
    }
    if (lay.g.naiv > 1) {
        AivSyncAll(8);
    } else {
        pipe_barrier(PIPE_ALL);
    }
    if (lay.rC1End > lay.rStart) {
        CrossSetMte3(7);
    }
    copy_gm_to_ubuf(uMNd, lay.gmMSh, 0, 1, static_cast<uint16_t>((lay.g.nPad * lay.g.kPad) >> 3), 0, 0);
    copy_gm_to_ubuf(uWO, lay.gmWl2Sh, 0, 1, static_cast<uint16_t>(args.width), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    for (int32_t o = 0; o < args.width; ++o) {
        uWl2Sq[o] = uWO[o * 8];
    }
}

__aicore__ inline void C14CubeBuildMLocalO(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ubuf__ const int32_t* up, __ubuf__ uint32_t* uexp56, int32_t o, float alphaSq) {
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uMNd = reinterpret_cast<__ubuf__ float*>(4352ULL);
    __ubuf__ float* uWO = reinterpret_cast<__ubuf__ float*>(108544ULL);
    __ubuf__ float* uWSq = reinterpret_cast<__ubuf__ float*>(124928ULL);
    __ubuf__ float* uMAcc = reinterpret_cast<__ubuf__ float*>(141312ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(142336ULL);
    __ubuf__ float* uSqOut = reinterpret_cast<__ubuf__ float*>(143616ULL);
    int16_t lp[256];
    int8_t lmo[256];
    const int32_t poCnt = CollectPathListForO(up, args.pCnt, o, lp, lmo);
    const int32_t wStrideP = args.loRows * 49;
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uMAcc, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(uSAcc, zeroVal, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (int32_t j = 0; j < poCnt; ++j) {
        const int64_t woff = static_cast<int64_t>(lp[j]) * wStrideP + static_cast<int64_t>(lmo[j]) * 49;
        copy_gm_to_ubuf_align_b32(uWO, const_cast<__gm__ float*>(args.w + woff), 0, 1, 196u, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        SetNormMask(0ULL, 0x0001FFFFFFFFFFFFULL);
        vmul(uWSq, uWO, uWO, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(uMAcc, uMAcc, uWO, 1, 1, 1, 1, 8, 8, 8);
        vadd(uSAcc, uSAcc, uWSq, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    SetNormMask(-1ULL, -1ULL);
    const uint32_t baseMacc = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uMAcc));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(uMNd + o * lay.g.kPad), uexp56, baseMacc, 8, 1);
    vcgadd(uSqOut, uSAcc, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(uSqOut, uSqOut, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vmuls(uSqOut, uSqOut, alphaSq, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    uWl2Sq[o] = uSqOut[0];
}

__aicore__ inline void C14CubeBuildMLocal(
    const CgKernelArgs& args, const C14CubeLayout& lay,
    __ubuf__ const int32_t* up, bool badPath, float alphaSq) {
    __ubuf__ float* uMNd = reinterpret_cast<__ubuf__ float*>(4352ULL);
    __ubuf__ uint32_t* uexp56 = reinterpret_cast<__ubuf__ uint32_t*>(143872ULL);
    InitExp56GatherOffsets(uexp56);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uMNd, zeroVal, static_cast<uint8_t>((lay.g.nPad * lay.g.kPad + 63) >> 6), 1, 1, 8, 0);
    for (int32_t o = 0; o < args.width && !badPath; ++o) {
        C14CubeBuildMLocalO(args, lay, up, uexp56, o, alphaSq);
    }
    if (lay.rC1End > lay.rStart) {
        if (lay.g.sub == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(
                lay.gmM, uMNd, 0, 1, CeilBlocks32(static_cast<uint32_t>(lay.g.nPad * lay.g.kPad * 4)), 0, 0);
        }
        CrossSetMte3(7);
        CrossWait(7);
    }
}

#endif

}

#endif

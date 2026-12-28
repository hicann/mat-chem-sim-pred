/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_C14_FAST_MBUILD_H
#define QIJI_KUNIT_CG_C14_FAST_MBUILD_H

#include "kunit_cg_c14_fast_aic.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline void C14FastTwoSumStep(
    __ubuf__ float* uMHi, __ubuf__ float* uMLo, __ubuf__ float* rhs,
    __ubuf__ float* uTs, __ubuf__ float* uTv, __ubuf__ float* uTe1, __ubuf__ float* uTe2,
    uint8_t cnt) {
    float oneF = 1.0f;
    vsub(uTv, uTs, uMHi, cnt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uTe1, uTs, uTv, cnt, 1, 1, 1, 8, 8, 8);
    vsub(uTe2, rhs, uTv, cnt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uTe1, uMHi, uTe1, cnt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(uTe1, uTe1, uTe2, cnt, 1, 1, 1, 8, 8, 8);
    vmuls(uMHi, uTs, oneF, cnt, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(uMLo, uMLo, uTe1, cnt, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void C14FastAccumDualChunk(
    const CgKernelArgs& args, const int16_t* lp, const int8_t* lmo, int32_t j0, int32_t jc) {
    __ubuf__ float* uWO = reinterpret_cast<__ubuf__ float*>(118784ULL);
    __ubuf__ float* uWSq = reinterpret_cast<__ubuf__ float*>(135168ULL);
    __ubuf__ float* uMHi = reinterpret_cast<__ubuf__ float*>(151552ULL);
    __ubuf__ float* uMLo = reinterpret_cast<__ubuf__ float*>(152576ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(153600ULL);
    __ubuf__ float* uTs = reinterpret_cast<__ubuf__ float*>(154624ULL);
    __ubuf__ float* uTv = reinterpret_cast<__ubuf__ float*>(155648ULL);
    __ubuf__ float* uTe1 = reinterpret_cast<__ubuf__ float*>(156672ULL);
    __ubuf__ float* uTe2 = reinterpret_cast<__ubuf__ float*>(157696ULL);
    C14LoadWeightChunk49(args, lp, lmo, j0, jc, uWO, uWSq);
    for (int32_t j = 0; j < jc; j += 4) {
        const uint8_t c4 = static_cast<uint8_t>(((jc - j) < 4) ? (jc - j) : 4);
        __ubuf__ float* wj = uWO + j * 64;
        vadd(uTs, uMHi, wj, c4, 1, 1, 1, 8, 8, 8);
        vadd(uSAcc, uSAcc, uWSq + j * 64, c4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        C14FastTwoSumStep(uMHi, uMLo, wj, uTs, uTv, uTe1, uTe2, c4);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

__aicore__ inline void C14FastWriteZeroDualO(
    const C14FastLayout& lay, int32_t o, __ubuf__ float* uMExp, __ubuf__ float* uSqOut) {
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uMExp, zeroVal, 1, 1, 1, 8, 0);
    vector_dup(uSqOut, zeroVal, 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(lay.gmMHi + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
    copy_ubuf_to_gm(lay.gmMLo + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
    copy_ubuf_to_gm(lay.gmWl2Sh + o * 8, uSqOut, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

__aicore__ inline void C14FastStoreDualO(
    const C14FastLayout& lay, __ubuf__ uint32_t* uexp56, int32_t o, float alphaSq) {
    __ubuf__ float* uMHi = reinterpret_cast<__ubuf__ float*>(151552ULL);
    __ubuf__ float* uMLo = reinterpret_cast<__ubuf__ float*>(152576ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(153600ULL);
    __ubuf__ float* uMExp = reinterpret_cast<__ubuf__ float*>(158720ULL);
    __ubuf__ float* uLExp = reinterpret_cast<__ubuf__ float*>(158976ULL);
    __ubuf__ float* uSqOut = reinterpret_cast<__ubuf__ float*>(159232ULL);
    SetNormMask(-1ULL, -1ULL);
    const uint32_t baseMhi = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uMHi));
    const uint32_t baseMlo = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uMLo));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(uMExp), uexp56, baseMhi, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(uLExp), uexp56, baseMlo, 8, 1);
    vcgadd(uSqOut, uSAcc, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(uSqOut, uSqOut, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vmuls(uSqOut, uSqOut, alphaSq, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(lay.gmMHi + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
    copy_ubuf_to_gm(lay.gmMLo + o * lay.g.kPad, uLExp, 0, 1, 7, 0, 0);
    copy_ubuf_to_gm(lay.gmWl2Sh + o * 8, uSqOut, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

__aicore__ inline void C14FastFinalizeDualO(
    const C14FastLayout& lay, __ubuf__ uint32_t* uexp56, int32_t o, float alphaSq) {
    __ubuf__ float* uMHi = reinterpret_cast<__ubuf__ float*>(151552ULL);
    __ubuf__ float* uMLo = reinterpret_cast<__ubuf__ float*>(152576ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(153600ULL);
    __ubuf__ float* uTs = reinterpret_cast<__ubuf__ float*>(154624ULL);
    __ubuf__ float* uTv = reinterpret_cast<__ubuf__ float*>(155648ULL);
    __ubuf__ float* uTe1 = reinterpret_cast<__ubuf__ float*>(156672ULL);
    __ubuf__ float* uTe2 = reinterpret_cast<__ubuf__ float*>(157696ULL);
    SetNormMask(0ULL, 0x0001FFFFFFFFFFFFULL);
    for (int32_t s = 2; s >= 1; s >>= 1) {
        const uint8_t su = static_cast<uint8_t>(s);
        vadd(uTs, uMHi, uMHi + s * 64, su, 1, 1, 1, 8, 8, 8);
        vadd(uMLo, uMLo, uMLo + s * 64, su, 1, 1, 1, 8, 8, 8);
        vadd(uSAcc, uSAcc, uSAcc + s * 64, su, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        C14FastTwoSumStep(uMHi, uMLo, uMHi + s * 64, uTs, uTv, uTe1, uTe2, su);
    }
    float oneF = 1.0f;
    vadd(uTs, uMHi, uMLo, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(uTv, uMHi, uTs, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(uMLo, uTv, uMLo, 1, 1, 1, 1, 8, 8, 8);
    vmuls(uMHi, uTs, oneF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    C14FastStoreDualO(lay, uexp56, o, alphaSq);
}

__aicore__ inline void C14FastBuildMDualO(
    const CgKernelArgs& args, const C14FastLayout& lay, __ubuf__ const int32_t* up,
    __ubuf__ uint32_t* uexp56, int32_t o, bool badPath, float alphaSq) {
    __ubuf__ float* uMHi = reinterpret_cast<__ubuf__ float*>(151552ULL);
    __ubuf__ float* uMLo = reinterpret_cast<__ubuf__ float*>(152576ULL);
    __ubuf__ float* uSAcc = reinterpret_cast<__ubuf__ float*>(153600ULL);
    __ubuf__ float* uMExp = reinterpret_cast<__ubuf__ float*>(158720ULL);
    __ubuf__ float* uSqOut = reinterpret_cast<__ubuf__ float*>(159232ULL);
    if (badPath) {
        C14FastWriteZeroDualO(lay, o, uMExp, uSqOut);
        return;
    }
    int16_t lp[256];
    int8_t lmo[256];
    const int32_t poCnt = CollectPathListForO(up, args.pCnt, o, lp, lmo);
    float zeroVal = 0.0f;
    SetNormMask(-1ULL, -1ULL);
    vector_dup(uMHi, zeroVal, 4, 1, 1, 8, 0);
    vector_dup(uMLo, zeroVal, 4, 1, 1, 8, 0);
    vector_dup(uSAcc, zeroVal, 4, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (int32_t j0 = 0; j0 < poCnt; j0 += 64) {
        const int32_t jc = ((poCnt - j0) < 64) ? (poCnt - j0) : 64;
        C14FastAccumDualChunk(args, lp, lmo, j0, jc);
    }
    C14FastFinalizeDualO(lay, uexp56, o, alphaSq);
}

__aicore__ inline void C14FastBuildMDual(
    const CgKernelArgs& args, const C14FastLayout& lay,
    __ubuf__ const int32_t* up, bool badPath) {
    __ubuf__ float* uWl2Sq = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uMNd = reinterpret_cast<__ubuf__ float*>(4352ULL);
    __ubuf__ float* uWO = reinterpret_cast<__ubuf__ float*>(118784ULL);
    __ubuf__ float* uMExp = reinterpret_cast<__ubuf__ float*>(158720ULL);
    __ubuf__ uint32_t* uexp56 = reinterpret_cast<__ubuf__ uint32_t*>(159488ULL);

    InitExp56GatherOffsets(uexp56);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    const float alphaSq = 2.40e-4f * 2.40e-4f;
    for (int32_t o = static_cast<int32_t>(lay.g.vid); o < args.width; o += lay.g.naiv) {
        C14FastBuildMDualO(args, lay, up, uexp56, o, badPath, alphaSq);
    }
    if (lay.g.vid == 0 && args.width < lay.g.nPad) {
        float zeroVal = 0.0f;
        SetNormMask(-1ULL, -1ULL);
        vector_dup(uMExp, zeroVal, 1, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        for (int32_t o = args.width; o < lay.g.nPad; ++o) {
            copy_ubuf_to_gm(lay.gmMHi + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
            copy_ubuf_to_gm(lay.gmMLo + o * lay.g.kPad, uMExp, 0, 1, 7, 0, 0);
        }
    }
    if (lay.g.naiv > 1) {
        AivSyncAll(8);
    } else {
        pipe_barrier(PIPE_ALL);
    }
    if (lay.rCubeEnd > lay.rStart) {
        CrossSetMte3(7);
    }
    copy_gm_to_ubuf(uMNd, lay.gmMHi, 0, 1, static_cast<uint16_t>((lay.g.nPad * lay.g.kPad) >> 3), 0, 0);
    copy_gm_to_ubuf(uWO, lay.gmWl2Sh, 0, 1, static_cast<uint16_t>(args.width), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    for (int32_t o = 0; o < args.width; ++o) {
        uWl2Sq[o] = uWO[o * 8];
    }
}

#endif

}

#endif

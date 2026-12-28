/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_GENERAL_H
#define QIJI_KUNIT_CG_GENERAL_H

#include "kunit_cg_common.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

__aicore__ inline float ContractModeScalar(
    __ubuf__ const float* ua, __ubuf__ const float* ub, __ubuf__ const float* uw,
    int32_t oa, int32_t ob, int32_t w1, int32_t w2, float initVal) {
    float acc = initVal;
    for (int32_t m1 = 0; m1 < w1; ++m1) {
        float sub = 0.0f;
        for (int32_t m2 = 0; m2 < w2; ++m2) {
            sub += uw[m1 * w2 + m2] * ub[ob + m2];
        }
        acc += sub * ua[oa + m1];
    }
    return acc;
}

__aicore__ inline void ProcessGeneralPathP(
    const CgKernelArgs& args, int32_t p, int32_t kDim, int32_t wStrideP,
    __ubuf__ float* ua, __ubuf__ float* ub, __ubuf__ float* uo,
    __ubuf__ int32_t* up, __ubuf__ float* uw) {
    copy_gm_to_ubuf_align_b32(
        up, const_cast<__gm__ int32_t*>(args.path + static_cast<int64_t>(p) * 4),
        0, 1, 16u, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const int32_t wo = 2 * up[0] + 1;
    const int32_t oa = up[1];
    const int32_t ob = up[2];
    const int32_t oo = up[3];
    const int64_t wpOff = static_cast<int64_t>(p) * wStrideP;
    for (int32_t mo = 0; mo < wo; ++mo) {
        copy_gm_to_ubuf_align_b32(
            uw, const_cast<__gm__ float*>(args.w + wpOff + static_cast<int64_t>(mo) * kDim),
            0, 1, static_cast<uint32_t>(kDim * 4), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        uo[oo + mo] = ContractModeScalar(ua, ub, uw, oa, ob, args.w1, args.w2, uo[oo + mo]);
    }
}

__aicore__ inline void ProcessGeneralSingleRow(
    const CgKernelArgs& args, int64_t rowIdx, int32_t kDim, int32_t wStrideP) {
    __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* ub = reinterpret_cast<__ubuf__ float*>(4096ULL);
    __ubuf__ float* uo = reinterpret_cast<__ubuf__ float*>(8192ULL);
    __ubuf__ int32_t* up = reinterpret_cast<__ubuf__ int32_t*>(16384ULL);
    __ubuf__ float* uw = reinterpret_cast<__ubuf__ float*>(16640ULL);

    copy_gm_to_ubuf_align_b32(
        ua, const_cast<__gm__ float*>(args.a + rowIdx * args.w1),
        0, 1, static_cast<uint32_t>(args.w1 * 4), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(
        ub, const_cast<__gm__ float*>(args.b + rowIdx * args.w2),
        0, 1, static_cast<uint32_t>(args.w2 * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    for (int32_t o = 0; o < args.width; ++o) {
        uo[o] = 0.0f;
    }
    for (int32_t p = 0; p < args.pCnt; ++p) {
        ProcessGeneralPathP(args, p, kDim, wStrideP, ua, ub, uo, up, uw);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm_align_b32(
        args.out + rowIdx * args.width, uo, 0, 1,
        static_cast<uint32_t>(args.width * 4), 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
}

static __aicore__ __attribute__((noinline)) void RunGeneralRows(
    const CgKernelArgs& args, int64_t r0, int64_t r1) {
    const int32_t kDim = args.w1 * args.w2;
    const int32_t wStrideP = args.loRows * kDim;
    for (int64_t n = r0; n < r1; ++n) {
        ProcessGeneralSingleRow(args, n, kDim, wStrideP);
    }
}

__aicore__ inline void RunCgGeneral(const CgKernelArgs& args) {
    const int64_t vid = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t naiv = static_cast<int64_t>(AscendC::GetBlockNum()) * 2LL;
    const int64_t per = SafeCeilDiv64(args.bn, naiv);
    const int64_t r0 = vid * per;
    int64_t r1 = r0 + per;
    if (r1 > args.bn) {
        r1 = args.bn;
    }
    if (r0 < r1) {
        RunGeneralRows(args, r0, r1);
    }
}

#endif

}

#endif

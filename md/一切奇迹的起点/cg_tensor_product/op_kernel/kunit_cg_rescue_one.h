/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_KUNIT_CG_RESCUE_ONE_H
#define QIJI_KUNIT_CG_RESCUE_ONE_H

#include "kunit_cg_common.h"

namespace qiji_cg_prod {

#ifdef __DAV_C220_VEC__

struct RescueOneBufs {
    __ubuf__ float* uab;
    __ubuf__ uint32_t* uwOff;
    __ubuf__ float* uWRaw;
    __ubuf__ float* uw;
    __ubuf__ float* uhi;
    __ubuf__ float* ulo;
    __ubuf__ float* uwb;
    __ubuf__ float* uf0;
    __ubuf__ float* up0;
    __ubuf__ float* ue0;
    __ubuf__ float* ut1;
    __ubuf__ float* ut2;
    __ubuf__ float* ut3;
    __ubuf__ float* ures;
};

__aicore__ inline RescueOneBufs MakeRescueOneBufs(uint64_t ubBase) {
    RescueOneBufs b;
    b.uab = reinterpret_cast<__ubuf__ float*>(ubBase);
    b.uwOff = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + 256ULL);
    b.uWRaw = reinterpret_cast<__ubuf__ float*>(ubBase + 512ULL);
    __ubuf__ float* uP = reinterpret_cast<__ubuf__ float*>(ubBase + 16896ULL);
    b.uw = uP;
    b.uhi = uP + 7 * 64;
    b.ulo = uP + 10 * 64;
    b.uwb = uP + 13 * 64;
    b.uf0 = uP + 20 * 64;
    b.up0 = uP + 23 * 64;
    b.ue0 = uP + 26 * 64;
    b.ut1 = uP + 29 * 64;
    b.ut2 = uP + 32 * 64;
    b.ut3 = uP + 35 * 64;
    b.ures = uP + 38 * 64;
    return b;
}

__aicore__ inline void RescueOneSplitVec7(
    __ubuf__ const float* uab, float* av, float* bv, float* ah, float* al, float* bh, float* bl) {
    for (int32_t i = 0; i < 7; ++i) {
        av[i] = uab[i];
        bv[i] = uab[8 + i];
    }
    for (int32_t q = 0; q < 3; ++q) {
        const float ta = av[4 + q] * 4097.0f;
        ah[q] = ta - (ta - av[4 + q]);
        al[q] = av[4 + q] - ah[q];
        const float tb = bv[4 + q] * 4097.0f;
        bh[q] = tb - (tb - bv[4 + q]);
        bl[q] = bv[4 + q] - bh[q];
    }
}

__aicore__ inline void RescueOneEftMulSplit(
    const RescueOneBufs& b, __ubuf__ float* src7, float* sv, float* sh, float* sl) {
    float sp = 4097.0f;
    vmuls(b.ulo, src7 + 4 * 64, sp, 3, 1, 1, 8, 8);
    for (int32_t q = 0; q < 3; ++q) {
        vmuls(b.uf0 + q * 64, src7 + q * 64, sv[q], 1, 1, 1, 8, 8);
        vmuls(b.up0 + q * 64, src7 + (4 + q) * 64, sv[4 + q], 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vsub(b.uhi, b.ulo, src7 + 4 * 64, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(b.uhi, b.ulo, b.uhi, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(b.ulo, src7 + 4 * 64, b.uhi, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t q = 0; q < 3; ++q) {
        vmuls(b.ue0 + q * 64, b.uhi + q * 64, sh[q], 1, 1, 1, 8, 8);
        vmuls(b.ut1 + q * 64, b.ulo + q * 64, sh[q], 1, 1, 1, 8, 8);
        vmuls(b.ut2 + q * 64, b.uhi + q * 64, sl[q], 1, 1, 1, 8, 8);
        vmuls(b.ut3 + q * 64, b.ulo + q * 64, sl[q], 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RescueOneEftDot7(
    const RescueOneBufs& b, __ubuf__ float* src7, __ubuf__ float* dst,
    float* sv, float* sh, float* sl) {
    RescueOneEftMulSplit(b, src7, sv, sh, sl);
    vsub(b.ue0, b.ue0, b.up0, 3, 1, 1, 1, 8, 8, 8);
    vadd(b.ut1, b.ut1, b.ut2, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.ue0, b.ue0, b.ut1, 3, 1, 1, 1, 8, 8, 8);
    vadd(b.ut2, b.up0, b.uf0, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.ue0, b.ue0, b.ut3, 3, 1, 1, 1, 8, 8, 8);
    vsub(b.ut1, b.ut2, b.up0, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(b.ut3, b.ut2, b.ut1, 3, 1, 1, 1, 8, 8, 8);
    vsub(b.uf0, b.uf0, b.ut1, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(b.ut3, b.up0, b.ut3, 3, 1, 1, 1, 8, 8, 8);
    vmuls(b.ut1, src7 + 3 * 64, sv[3], 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.ut3, b.ut3, b.uf0, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.ut3, b.ut3, b.ue0, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.ut2, b.ut2, b.ut3, 3, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.ut2, b.ut2, b.ut2 + 64, 1, 1, 1, 1, 8, 8, 8);
    vadd(b.ut2 + 128, b.ut2 + 128, b.ut1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst, b.ut2, b.ut2 + 128, 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RescueOneProcessChunk(
    const CgKernelArgs& args, const RescueOneBufs& b,
    const int16_t* plistP, const int8_t* plistMo, int32_t p0, int32_t pc,
    float* av, float* bv, float* ah, float* al, float* bh, float* bl, float& total) {
    const int32_t wStride = args.loRows * 49;
    const uint32_t baseW = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b.uWRaw));
    for (int32_t i = 0; i < 64; ++i) {
        b.uwOff[i] = (i < pc) ? static_cast<uint32_t>(i * 256) : 0u;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    for (int32_t j = 0; j < pc; ++j) {
        const int64_t woff = static_cast<int64_t>(plistP[p0 + j]) * wStride
                           + static_cast<int64_t>(plistMo[p0 + j]) * 49;
        copy_gm_to_ubuf_align_b32(
            b.uWRaw + j * 64, const_cast<__gm__ float*>(args.w + woff), 0, 1, 196u, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    SetNormMask(-1ULL, -1ULL);
    for (int32_t m1 = 0; m1 < 7; ++m1) {
        const uint32_t m1Base = baseW + static_cast<uint32_t>(m1 * 28);
        for (int32_t m2 = 0; m2 < 7; ++m2) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(b.uw + m2 * 64),
                    b.uwOff, m1Base + static_cast<uint32_t>(m2 * 4), 8, 1);
        }
        pipe_barrier(PIPE_V);
        RescueOneEftDot7(b, b.uw, b.uwb + m1 * 64, bv, bh, bl);
        pipe_barrier(PIPE_V);
    }
    RescueOneEftDot7(b, b.uwb, b.ures, av, ah, al);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    for (int32_t j = 0; j < pc; ++j) {
        total += b.ures[j];
    }
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
}

static __aicore__ __attribute__((noinline)) void RescueOneElemExact(
    const CgKernelArgs& args, __ubuf__ const int32_t* up,
    int64_t r, int32_t o, uint64_t ubBase) {
    int16_t plistP[256];
    int8_t plistMo[256];
    const int32_t poCnt = CollectPathListForO(up, args.pCnt, o, plistP, plistMo);
    if (poCnt <= 0) {
        return;
    }
    const RescueOneBufs b = MakeRescueOneBufs(ubBase);
    copy_gm_to_ubuf_align_b32(b.uab, const_cast<__gm__ float*>(args.a + r * 7), 0, 1, 28u, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(b.uab + 8, const_cast<__gm__ float*>(args.b + r * 7), 0, 1, 28u, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
    float av[7];
    float bv[7];
    float ah[3];
    float al[3];
    float bh[3];
    float bl[3];
    RescueOneSplitVec7(b.uab, av, bv, ah, al, bh, bl);
    float total = 0.0f;
    for (int32_t p0 = 0; p0 < poCnt; p0 += 64) {
        const int32_t pc = ((poCnt - p0) < 64) ? (poCnt - p0) : 64;
        RescueOneProcessChunk(args, b, plistP, plistMo, p0, pc, av, bv, ah, al, bh, bl, total);
    }
    b.uab[0] = total;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm_align_b32(args.out + r * args.width + o, b.uab, 0, 1, 4u, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
}

#endif

}

#endif

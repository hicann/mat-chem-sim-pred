/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_BATCH_C4_H
#define QIJI_RN_BATCH_C4_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((cold, noinline)) static void RnBatchC4NanSlow(
    uint32_t seqLen, float epsVal, uint32_t aff)
{
    __ubuf__ RnBatchC4Ub* const ub = reinterpret_cast<__ubuf__ RnBatchC4Ub*>(0u);
    uint32_t bEl = seqLen * 4u;
    #pragma nounroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        __ubuf__ float* xk = &ub->xIn[k * bEl];
        __ubuf__ float* yk = &ub->yBuf[k * bEl];
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t mc = k * 4u + c;
            float g = (aff != 0u) ? ub->gammaIn[c] : 1.0f;
            float bt = (aff != 0u) ? ub->betaIn[c] : 0.0f;
            RnScalarNormalizeSeries(
                &xk[c], &yk[c], seqLen, 4u, epsVal, g, bt,
                &ub->mVec[mc], &ub->stdVec[mc]);
        }
    }
}

__aicore__ static inline void RnBatchC4InitIdx(__ubuf__ RnBatchC4Ub* ub)
{
    __ubuf__ uint64_t* l64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->loIdx[0]);
    __ubuf__ uint64_t* h64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->hiIdx[0]);
    __ubuf__ uint64_t* d0 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->d0Idx[0]);
    __ubuf__ uint64_t* d1 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->d1Idx[0]);
    for (uint32_t k = 4u; k < 32u; ++k) {
        l64[k] = 0ULL;
        h64[k] = 0ULL;
        d0[k] = 0ULL;
        d1[k] = 0ULL;
    }
    l64[0] = RnPackU32Pair(0u, 4u);
    l64[1] = RnPackU32Pair(8u, 12u);
    l64[2] = RnPackU32Pair(256u, 260u);
    l64[3] = RnPackU32Pair(264u, 268u);
    h64[0] = RnPackU32Pair(16u, 20u);
    h64[1] = RnPackU32Pair(24u, 28u);
    h64[2] = RnPackU32Pair(272u, 276u);
    h64[3] = RnPackU32Pair(280u, 284u);
    d0[0] = RnPackU32Pair(0u, 4u);
    d0[1] = RnPackU32Pair(8u, 12u);
    d0[2] = RnPackU32Pair(0u, 4u);
    d0[3] = RnPackU32Pair(8u, 12u);
    d1[0] = RnPackU32Pair(16u, 20u);
    d1[1] = RnPackU32Pair(24u, 28u);
    d1[2] = RnPackU32Pair(16u, 20u);
    d1[3] = RnPackU32Pair(24u, 28u);
}

__aicore__ static inline void RnBatchC4FoldTail(__ubuf__ RnBatchC4Ub* ub, uint32_t rows, uint32_t fOff)
{
    if (rows == 2u) {
        vadd(&ub->xFold[0], &ub->xFold[0], &ub->xFold[64], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->xFold[64], &ub->xFold[fOff], &ub->xFold[fOff + 64], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[64], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[64], &ub->sqBuf[fOff], &ub->sqBuf[fOff + 64], 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (fOff != 64u) {
        vadd(&ub->xFold[64], &ub->xFold[fOff], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[64], &ub->sqBuf[fOff], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vadd(&ub->xFold[0], &ub->xFold[0], &ub->xFold[32], 2, 1, 1, 1, 8, 8, 8);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[32], 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->xFold[0], &ub->xFold[0], &ub->xFold[16], 2, 1, 1, 1, 8, 8, 8);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[16], 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->xFold[0], &ub->xFold[0], &ub->xFold[8], 2, 1, 1, 1, 8, 8, 8);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[8], 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnBatchC4Fold(
    __ubuf__ RnBatchC4Ub* ub, uint32_t bEl, uint32_t rep)
{
    uint32_t h0 = rep >> 1;
    uint8_t h08 = static_cast<uint8_t>(h0);
    uint32_t fOff = h0 * 64u;
    vmul(&ub->sqBuf[0], &ub->xIn[0], &ub->xIn[0], static_cast<uint8_t>(2u * rep), 1, 1, 1, 8, 8, 8);
    vadd(&ub->xFold[0], &ub->xIn[0], &ub->xIn[fOff], h08, 1, 1, 1, 8, 8, 8);
    vadd(&ub->xFold[fOff], &ub->xIn[bEl], &ub->xIn[bEl + fOff], h08, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[fOff], h08, 1, 1, 1, 8, 8, 8);
    vadd(&ub->sqBuf[fOff], &ub->sqBuf[bEl], &ub->sqBuf[bEl + fOff], h08, 1, 1, 1, 8, 8, 8);
    if ((rep & 1u) != 0u) {
        pipe_barrier(PIPE_V);
        vadd(&ub->xFold[0], &ub->xFold[0], &ub->xIn[(rep - 1u) * 64u], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->xFold[fOff], &ub->xFold[fOff], &ub->xIn[bEl + (rep - 1u) * 64u], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[(rep - 1u) * 64u], 1, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[fOff], &ub->sqBuf[fOff], &ub->sqBuf[bEl + (rep - 1u) * 64u], 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    uint32_t rows = h0;
    while (rows > 2u) {
        uint32_t half = rows >> 1;
        uint32_t rem = rows - half;
        uint8_t h8 = static_cast<uint8_t>(half);
        vadd(&ub->xFold[0], &ub->xFold[0], &ub->xFold[rem * 64u], h8, 1, 1, 1, 8, 8, 8);
        vadd(&ub->xFold[fOff], &ub->xFold[fOff], &ub->xFold[fOff + rem * 64u], h8, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqBuf[rem * 64u], h8, 1, 1, 1, 8, 8, 8);
        vadd(&ub->sqBuf[fOff], &ub->sqBuf[fOff], &ub->sqBuf[fOff + rem * 64u], h8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        rows = rem;
    }
    RnBatchC4FoldTail(ub, rows, fOff);
}

__aicore__ static inline void RnBatchC4StatsMean(
    __ubuf__ RnBatchC4Ub* ub, __gm__ float* gm, float invL)
{
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_vector_mask(0ULL, 0xFFULL);
    uint32_t xfB = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->xFold[0]));
    uint32_t sqB = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->sqBuf[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->loA[0]), &ub->loIdx[0], xfB, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->hiA[0]), &ub->hiIdx[0], xfB, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->loB[0]), &ub->loIdx[0], sqB, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->hiB[0]), &ub->hiIdx[0], sqB, 8, 1);
    pipe_barrier(PIPE_V);
    vadd(&ub->sumVec[0], &ub->loA[0], &ub->hiA[0], 1, 1, 1, 1, 8, 8, 8);
    vadd(&ub->sqVec[0], &ub->loB[0], &ub->hiB[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(&ub->mVec[0], &ub->sumVec[0], invL, 1, 1, 1, 8, 8);
    vmuls(&ub->varVec[0], &ub->sqVec[0], invL, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vmul(&ub->mSqVec[0], &ub->mVec[0], &ub->mVec[0], 1, 1, 1, 1, 8, 8, 8);
    vcmpv_eq(&ub->mFinite[0], &ub->mVec[0], &ub->mVec[0], 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gm, &ub->mVec[0], 0, 1, 1, 0, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnBatchC4StatsStd(
    __ubuf__ RnBatchC4Ub* ub, __gm__ float* gs, float epsVal, uint32_t aff)
{
    float scale1024 = 1024.0f;
    vsub(&ub->varVec[0], &ub->varVec[0], &ub->mSqVec[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(&ub->varVec[0], &ub->varVec[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(&ub->tmpVec[0], &ub->varVec[0], scale1024, 1, 1, 1, 8, 8);
    vsqrt(&ub->stdVec[0], &ub->varVec[0], 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    pipe_barrier(PIPE_V);
    vcmpv_ge(&ub->mStable[0], &ub->tmpVec[0], &ub->mSqVec[0], 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    uint32_t mBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->mVec[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->m0Dup[0]), &ub->d0Idx[0], mBase, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->m1Dup[0]), &ub->d1Idx[0], mBase, 8, 1);
    vadds(&ub->tmpVec[0], &ub->stdVec[0], epsVal, 1, 1, 1, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gs, &ub->stdVec[0], 0, 1, 1, 0, 0);
    pipe_barrier(PIPE_V);
    vdiv(&ub->invVec[0], &ub->cOne[0], &ub->tmpVec[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (aff != 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        uint32_t gBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->gammaIn[0]));
        uint32_t bBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->betaIn[0]));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->loA[0]), &ub->d0Idx[0], gBase, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bVec[0]), &ub->d0Idx[0], bBase, 8, 1);
        pipe_barrier(PIPE_V);
        vmul(&ub->invVec[0], &ub->invVec[0], &ub->loA[0], 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ static inline void RnBatchC4NormAndCheck(
    __ubuf__ RnBatchC4Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t seqLen, uint32_t bEl, uint32_t rep, uint32_t aff, float epsVal)
{
    uint8_t rep8 = static_cast<uint8_t>(rep);
    uint32_t iBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->invVec[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->i0Dup[0]), &ub->d0Idx[0], iBase, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->i1Dup[0]), &ub->d1Idx[0], iBase, 8, 1);
    set_vector_mask(~0ULL, ~0ULL);
    vsub(&ub->yBuf[0], &ub->xIn[0], &ub->m0Dup[0], rep8, 1, 1, 0, 8, 8, 0);
    vsub(&ub->yBuf[bEl], &ub->xIn[bEl], &ub->m1Dup[0], rep8, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmul(&ub->yBuf[0], &ub->yBuf[0], &ub->i0Dup[0], rep8, 1, 1, 0, 8, 8, 0);
    vmul(&ub->yBuf[bEl], &ub->yBuf[bEl], &ub->i1Dup[0], rep8, 1, 1, 0, 8, 8, 0);
    if (aff != 0u) {
        pipe_barrier(PIPE_V);
        vadd(&ub->yBuf[0], &ub->yBuf[0], &ub->bVec[0], static_cast<uint8_t>(2u * rep), 1, 1, 0, 8, 8, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(gy, &ub->yBuf[0], 0, 1, static_cast<uint16_t>((2u * bEl) >> 3), 0, 0);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    uint32_t okMask = static_cast<uint32_t>(ub->mFinite[0]) & static_cast<uint32_t>(ub->mStable[0]);
    if (__builtin_expect((okMask & 0xFFu) != 0xFFu, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        RnBatchC4NanSlow(seqLen, epsVal, aff);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        copy_ubuf_to_gm(gm, &ub->mVec[0], 0, 1, 1, 0, 0);
        copy_ubuf_to_gm(gs, &ub->stdVec[0], 0, 1, 1, 0, 0);
        copy_ubuf_to_gm(gy, &ub->yBuf[0], 0, 1, static_cast<uint16_t>((2u * bEl) >> 3), 0, 0);
    }
}

__aicore__ static inline void RnRunBatchC4Fused(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint64_t dimAffPack, float epsVal)
{
    uint32_t batchVal = static_cast<uint32_t>(dimAffPack & 0xFFFFULL);
    uint32_t seqLen = static_cast<uint32_t>((dimAffPack >> 16) & 0xFFFFULL);
    uint32_t aff = static_cast<uint32_t>(dimAffPack >> 48);
    uint32_t w = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (seqLen == 0u || w * 2u >= batchVal) {
        return;
    }
    uint32_t bEl = seqLen * 4u;
    uint32_t rep = bEl >> 6;
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(seqLen));

    __ubuf__ RnBatchC4Ub* const ub = reinterpret_cast<__ubuf__ RnBatchC4Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm) + static_cast<uint64_t>(w) * (2u * bEl);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm) + static_cast<uint64_t>(w) * (2u * bEl);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm) + static_cast<uint64_t>(w) * 8u;
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm) + static_cast<uint64_t>(w) * 8u;

    copy_gm_to_ubuf(&ub->xIn[0], gx, 0, 1, static_cast<uint16_t>((2u * bEl) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (aff != 0u) {
        copy_gm_to_ubuf(&ub->gammaIn[0], reinterpret_cast<__gm__ float*>(gammaGm), 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(&ub->betaIn[0], reinterpret_cast<__gm__ float*>(betaGm), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    RnBatchC4InitIdx(ub);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RnBatchC4Fold(ub, bEl, rep);
    RnBatchC4StatsMean(ub, gm, invL);
    RnBatchC4StatsStd(ub, gs, epsVal, aff);
    RnBatchC4NormAndCheck(ub, gy, gm, gs, seqLen, bEl, rep, aff, epsVal);
}

#endif

}

#endif

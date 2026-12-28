/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_TINY_S23_H
#define QIJI_RN_TINY_S23_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ static inline void RnTinyS23PairScalar(
    __ubuf__ RnTinyS23Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs, float epsVal)
{
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float x0 = ub->xIn[0];
    float x1 = ub->xIn[1];
    float qnan = RnQuietNanF32();
    bool v0 = (x0 == x0);
    bool v1 = (x1 == x1);
    if (v0 && v1) {
        float m = (x0 + x1) * 0.5f;
        float d0 = x0 - m;
        float d1 = x1 - m;
        float sd = (d0 >= 0.0f) ? d0 : -d0;
        float denom = sd + epsVal;
        float inv = (denom == 0.0f) ? 0.0f : (1.0f / denom);
        ub->meanOut[0] = m;
        ub->stdOut[0] = sd;
        ub->yOut[0] = d0 * inv;
        ub->yOut[1] = d1 * inv;
    } else if (v0) {
        ub->meanOut[0] = x0;
        ub->stdOut[0] = 0.0f;
        ub->yOut[0] = 0.0f;
        ub->yOut[1] = qnan;
    } else if (v1) {
        ub->meanOut[0] = x1;
        ub->stdOut[0] = 0.0f;
        ub->yOut[0] = qnan;
        ub->yOut[1] = 0.0f;
    } else {
        ub->meanOut[0] = qnan;
        ub->stdOut[0] = qnan;
        ub->yOut[0] = qnan;
        ub->yOut[1] = qnan;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(gy, &ub->yOut[0], 0, 1, 8, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(gm, &ub->meanOut[0], 0, 1, 4, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(gs, &ub->stdOut[0], 0, 1, 4, 0, 0, 0, 0);
}

__aicore__ static inline void RnTinyS23BuildIdxC2Fixed(
    __ubuf__ uint64_t* t64, __ubuf__ uint64_t* o64, uint32_t seqLen)
{
    if (seqLen == 3u) {
        t64[0] = RnPackU32Pair(0u, 4u);
        t64[1] = RnPackU32Pair(24u, 28u);
        t64[4] = RnPackU32Pair(8u, 12u);
        t64[5] = RnPackU32Pair(32u, 36u);
        t64[8] = RnPackU32Pair(16u, 20u);
        t64[9] = RnPackU32Pair(40u, 44u);
        o64[0] = RnPackU32Pair(0u, 4u);
        o64[1] = RnPackU32Pair(32u, 36u);
        o64[2] = RnPackU32Pair(64u, 68u);
        o64[3] = RnPackU32Pair(8u, 12u);
        o64[4] = RnPackU32Pair(40u, 44u);
        o64[5] = RnPackU32Pair(72u, 76u);
        return;
    }
    t64[0] = RnPackU32Pair(0u, 4u);
    t64[1] = RnPackU32Pair(16u, 20u);
    t64[2] = RnPackU32Pair(32u, 36u);
    t64[3] = RnPackU32Pair(48u, 52u);
    t64[4] = RnPackU32Pair(8u, 12u);
    t64[5] = RnPackU32Pair(24u, 28u);
    t64[6] = RnPackU32Pair(40u, 44u);
    t64[7] = RnPackU32Pair(56u, 60u);
    o64[0] = RnPackU32Pair(0u, 4u);
    o64[1] = RnPackU32Pair(32u, 36u);
    o64[2] = RnPackU32Pair(8u, 12u);
    o64[3] = RnPackU32Pair(40u, 44u);
    o64[4] = RnPackU32Pair(16u, 20u);
    o64[5] = RnPackU32Pair(48u, 52u);
    o64[6] = RnPackU32Pair(24u, 28u);
    o64[7] = RnPackU32Pair(56u, 60u);
}

__aicore__ static inline void RnTinyS23BuildIdxC2(
    __ubuf__ RnTinyS23Ub* ub, uint32_t batchVal, uint32_t seqLen)
{
    __ubuf__ uint64_t* t64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->tIdx[0]);
    __ubuf__ uint64_t* o64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->invIdx[0]);
    if ((seqLen == 3u && batchVal == 2u) || (seqLen == 2u && batchVal == 4u)) {
        RnTinyS23BuildIdxC2Fixed(t64, o64, seqLen);
        return;
    }
    uint32_t bStep = seqLen * 8u;
    for (uint32_t t = 0u; t < seqLen; ++t) {
        uint32_t tBase = t * 4u;
        for (uint32_t b = 0u; b < batchVal; ++b) {
            uint32_t srcB = b * bStep + t * 8u;
            t64[tBase + b] = RnPackU32Pair(srcB, srcB + 4u);
            uint32_t dstB = t * 32u + b * 8u;
            o64[b * seqLen + t] = RnPackU32Pair(dstB, dstB + 4u);
        }
    }
}

__aicore__ static inline void RnTinyS23BuildIdx(
    __ubuf__ RnTinyS23Ub* ub, uint32_t batchVal, uint32_t seqLen, uint32_t chVal)
{
    __ubuf__ uint64_t* t64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->tIdx[0]);
    __ubuf__ uint64_t* o64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->invIdx[0]);
    for (uint32_t k = 0u; k < 32u; ++k) {
        t64[k] = 0ULL;
        o64[k] = 0ULL;
    }
    if (chVal == 2u) {
        RnTinyS23BuildIdxC2(ub, batchVal, seqLen);
        return;
    }
    for (uint32_t t = 0u; t < seqLen; ++t) {
        for (uint32_t b = 0u; b < batchVal; ++b) {
            for (uint32_t c = 0u; c < chVal; ++c) {
                ub->tIdx[t * 8u + b * chVal + c] = (b * seqLen * chVal + t * chVal + c) * 4u;
                ub->invIdx[b * seqLen * chVal + t * chVal + c] = (t * 8u + b * chVal + c) * 4u;
            }
        }
    }
}

__aicore__ static inline void RnTinyS23StoreStdAndScale(
    __ubuf__ RnTinyS23Ub* ub, __gm__ float* gs, uint32_t mcTotal,
    uint64_t chMask, uint64_t allMask, float epsVal)
{
    set_vector_mask(0ULL, chMask);
    vadds(&ub->tmp[0], &ub->stdOut[0], epsVal, 1, 1, 1, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    vdiv(&ub->inv[0], &ub->cOne[0], &ub->tmp[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, allMask);
    vmul(&ub->yPack[0], &ub->dAll[0], &ub->inv[0], 1, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnTinyS23SolveL2(
    __ubuf__ RnTinyS23Ub* ub, __gm__ float* gm, __gm__ float* gs,
    uint32_t mcTotal, uint64_t chMask, uint64_t allMask, float epsVal)
{
    float negHalf = -0.5f;
    float posHalf = 0.5f;
    float oneHalf = 1.5f;
    uint8_t selSpr = static_cast<uint8_t>(AscendC::SELMODE::VSEL_CMPMASK_SPR);
    vsub(&ub->sq[0], &ub->zAll[0], &ub->zAll[8], 1, 1, 1, 1, 8, 8, 8);
    vmuls(&ub->invCnt[0], &ub->cnt[0], negHalf, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(&ub->sq[0], &ub->sq[0], 1, 1, 1, 8, 8);
    vadds(&ub->invCnt[0], &ub->invCnt[0], oneHalf, 1, 1, 1, 8, 8);
    vcmp_gt(&ub->cnt[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(&ub->invCnt[0], &ub->invCnt[0], &ub->cNan[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    vmuls(&ub->sq[0], &ub->sq[0], posHalf, 1, 1, 1, 8, 8);
    vcmp_eq(&ub->cnt[0], &ub->cTwo[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->meanOut[0], &ub->sum[0], &ub->invCnt[0], 1, 1, 1, 1, 8, 8, 8);
    vsel(&ub->stdOut[0], &ub->sq[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    vsub(&ub->tmp[0], &ub->invCnt[0], &ub->invCnt[0], 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vadd(&ub->stdOut[0], &ub->stdOut[0], &ub->tmp[0], 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, allMask);
    vsub(&ub->dAll[0], &ub->tAll[0], &ub->meanOut[0], 1, 1, 1, 0, 8, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    RnTinyS23StoreStdAndScale(ub, gs, mcTotal, chMask, allMask, epsVal);
}

__aicore__ static inline void RnTinyS23SolveL3(
    __ubuf__ RnTinyS23Ub* ub, __gm__ float* gm, __gm__ float* gs,
    uint32_t mcTotal, uint64_t chMask, uint64_t allMask, float epsVal)
{
    uint8_t selSpr = static_cast<uint8_t>(AscendC::SELMODE::VSEL_CMPMASK_SPR);
    vadd(&ub->sum[0], &ub->sum[0], &ub->zAll[16], 1, 1, 1, 1, 8, 8, 8);
    vadd(&ub->cnt[0], &ub->cnt[0], &ub->wAll[16], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(&ub->invCnt[0], &ub->cOne[0], &ub->cnt[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->meanOut[0], &ub->sum[0], &ub->invCnt[0], 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, allMask);
    vsub(&ub->dAll[0], &ub->tAll[0], &ub->meanOut[0], 1, 1, 1, 0, 8, 8, 0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    vmul(&ub->sqAll[0], &ub->dAll[0], &ub->dAll[0], 1, 1, 1, 1, 8, 8, 8);
    vcmp_gt(&ub->wAll[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(&ub->sqAll[0], &ub->sqAll[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, chMask);
    vadd(&ub->sq[0], &ub->sqAll[0], &ub->sqAll[8], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->sq[0], &ub->sq[0], &ub->sqAll[16], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->stdOut[0], &ub->sq[0], &ub->invCnt[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(&ub->stdOut[0], &ub->stdOut[0], 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    pipe_barrier(PIPE_V);
    RnTinyS23StoreStdAndScale(ub, gs, mcTotal, chMask, allMask, epsVal);
}

__aicore__ static inline void RnTinyS23VecPrep(
    __ubuf__ RnTinyS23Ub* ub, uint32_t seqLen, uint64_t chMask, uint64_t allMask)
{
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    float twoVal = 2.0f;
    float qnan = RnQuietNanF32();
    uint8_t selSpr = static_cast<uint8_t>(AscendC::SELMODE::VSEL_CMPMASK_SPR);
    set_mask_norm();
    set_vector_mask(0ULL, allMask);
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cNan[0], qnan, 1, 1, 1, 8, 8);
    if (seqLen == 2u) {
        vector_dup(&ub->cTwo[0], twoVal, 1, 1, 1, 8, 8);
    }
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint32_t xBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->xIn[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->tAll[0]), &ub->tIdx[0], xBase, 8, 1);
    pipe_barrier(PIPE_V);
    vcmp_eq(&ub->tAll[0], &ub->tAll[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(&ub->zAll[0], &ub->tAll[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    vsel(&ub->wAll[0], &ub->cOne[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, chMask);
    vadd(&ub->sum[0], &ub->zAll[0], &ub->zAll[8], 1, 1, 1, 1, 8, 8, 8);
    vadd(&ub->cnt[0], &ub->wAll[0], &ub->wAll[8], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnRunTinyS23(
    GM_ADDR xGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm, uint64_t bLcPack, float epsVal)
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t batchVal = static_cast<uint32_t>(bLcPack & 0xFFFFULL);
    uint32_t seqLen = static_cast<uint32_t>((bLcPack >> 16) & 0xFFFFULL);
    uint32_t chVal = static_cast<uint32_t>((bLcPack >> 32) & 0xFFFFULL);
    uint32_t total = batchVal * seqLen * chVal;
    uint32_t mcTotal = batchVal * chVal;
    __ubuf__ RnTinyS23Ub* const ub = reinterpret_cast<__ubuf__ RnTinyS23Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);

    copy_gm_to_ubuf(&ub->xIn[0], gx, 0, 1, static_cast<uint16_t>((total + 7u) >> 3), 0, 0);
    if (total == 2u && chVal == 1u) {
        RnTinyS23PairScalar(ub, gy, gm, gs, epsVal);
        return;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RnTinyS23BuildIdx(ub, batchVal, seqLen, chVal);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);

    uint64_t chMask = (1ULL << mcTotal) - 1ULL;
    uint64_t allMask = (seqLen == 2u) ? (chMask | (chMask << 8)) : (chMask | (chMask << 8) | (chMask << 16));
    uint64_t totMask = (total == 64u) ? ~0ULL : ((1ULL << total) - 1ULL);
    RnTinyS23VecPrep(ub, seqLen, chMask, allMask);
    if (seqLen == 2u) {
        RnTinyS23SolveL2(ub, gm, gs, mcTotal, chMask, allMask, epsVal);
    } else {
        RnTinyS23SolveL3(ub, gm, gs, mcTotal, chMask, allMask, epsVal);
    }
    set_vector_mask(0ULL, totMask);
    uint32_t ypBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->yPack[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->yOut[0]), &ub->invIdx[0], ypBase, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
}

#endif

}

#endif

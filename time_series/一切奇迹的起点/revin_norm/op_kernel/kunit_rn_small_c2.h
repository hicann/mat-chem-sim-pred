/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_SMALL_C2_H
#define QIJI_RN_SMALL_C2_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((cold, noinline)) static void RnSmallC2NanSlow(
    uint32_t batchVal, uint32_t seqLen, float epsVal)
{
    __ubuf__ RnSmallC2Ub* const ub = reinterpret_cast<__ubuf__ RnSmallC2Ub*>(0u);
    #pragma nounroll
    for (uint32_t b = 0u; b < batchVal; ++b) {
        for (uint32_t c = 0u; c < 2u; ++c) {
            uint32_t off = b * seqLen * 2u + c;
            uint32_t mc = b * 2u + c;
            RnScalarNormalizeSeries(
                &ub->xIn[off], &ub->yOut[off], seqLen, 2u, epsVal, 1.0f, 0.0f,
                &ub->meanOut[mc], &ub->stdOut[mc]);
        }
    }
}

__aicore__ static inline void RnSmallC2InitIdx(
    __ubuf__ RnSmallC2Ub* ub, uint32_t batchVal, uint32_t seqLen)
{
    __ubuf__ uint64_t* i64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->interIdx[0]);
    __ubuf__ uint64_t* b64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->bcastIdx[0]);
    for (uint32_t k = 0u; k < 32u; ++k) {
        i64[k] = 0ULL;
        b64[k] = 0ULL;
    }
    for (uint32_t b = 0u; b < batchVal; ++b) {
        ub->interIdx[b * 2u] = b * 4u;
        ub->interIdx[b * 2u + 1u] = ((seqLen == 8u) ? (batchVal * 4u) : 32u) + b * 4u;
    }
    if (seqLen == 8u) {
        uint32_t ch1Byte = batchVal * 32u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t off = k * 4u;
            b64[k] = RnPackU32Pair(off, ch1Byte + off);
        }
    } else {
        uint64_t p = RnPackU32Pair(0u, 32u);
        b64[0] = p;
        b64[1] = p;
        b64[2] = p;
        b64[3] = p;
    }
}

__aicore__ static inline void RnSmallC2PathL8Stats(
    __ubuf__ RnSmallC2Ub* ub, uint32_t batchVal, uint32_t total, uint64_t mcMask)
{
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    if (batchVal > 1u) {
        __ubuf__ int32_t* bI = reinterpret_cast<__ubuf__ int32_t*>(&ub->bcastIdx[0]);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(bI + 16, bI, 32, 1, 1, 1, 8, 8);
        if (batchVal > 2u) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(bI + 32, bI, 64, 1, 1, 1, 8, 8);
        }
    }
    uint64_t totMask = (total == 64u) ? ~0ULL : ((1ULL << total) - 1ULL);
    uint8_t selSpr = static_cast<uint8_t>(AscendC::SELMODE::VSEL_CMPMASK_SPR);
    set_vector_mask(~0ULL, ~0ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    __ubuf__ uint32_t* xU = reinterpret_cast<__ubuf__ uint32_t*>(&ub->xIn[0]);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(&ub->ch01[0]), xU, xU, 1, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(&ub->ch01[batchVal * 8u]), xU, xU, 1, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, totMask);
    vcmp_eq(&ub->ch01[0], &ub->ch01[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(&ub->z01[0], &ub->ch01[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    vsel(&ub->w01[0], &ub->cOne[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8, selSpr);
    pipe_barrier(PIPE_V);
    vmul(&ub->q01[0], &ub->z01[0], &ub->z01[0], 1, 1, 1, 1, 8, 8, 8);
    vcgadd(&ub->sumPair[0], &ub->z01[0], 1, 1, 1, 8);
    vcgadd(&ub->cntPair[0], &ub->w01[0], 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(&ub->sqPair[0], &ub->q01[0], 1, 1, 1, 8);
    set_vector_mask(0ULL, mcMask);
    vdiv(&ub->invPair[0], &ub->cOne[0], &ub->cntPair[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->mPair[0], &ub->sumPair[0], &ub->invPair[0], 1, 1, 1, 1, 8, 8, 8);
    vmul(&ub->varPair[0], &ub->sqPair[0], &ub->invPair[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallC2VarAndInv(
    __ubuf__ RnSmallC2Ub* ub, __gm__ float* gs, uint32_t mcTotal,
    uint64_t statMask, uint64_t mcMask, float epsVal)
{
    float scale1024 = 1024.0f;
    set_vector_mask(0ULL, statMask);
    vsub(&ub->varPair[0], &ub->varPair[0], &ub->mSqPair[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(&ub->varPair[0], &ub->varPair[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(&ub->tmpPair[0], &ub->varPair[0], scale1024, 1, 1, 1, 8, 8);
    vsqrt(&ub->sdPair[0], &ub->varPair[0], 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpv_ge(&ub->mStable[0], &ub->tmpPair[0], &ub->mSqPair[0], 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    uint32_t sdBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->sdPair[0]));
    set_vector_mask(0ULL, mcMask);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->stdOut[0]), &ub->interIdx[0], sdBase, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    set_vector_mask(0ULL, statMask);
    vadds(&ub->tmpPair[0], &ub->sdPair[0], epsVal, 1, 1, 1, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    vdiv(&ub->invPair[0], &ub->cOne[0], &ub->tmpPair[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallC2FallbackWrite(
    __ubuf__ RnSmallC2Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t batchVal, uint32_t seqLen, uint32_t total, uint32_t mcTotal, float epsVal)
{
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    RnSmallC2NanSlow(batchVal, seqLen, epsVal);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], mcTotal);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
}

__aicore__ static inline void RnSmallC2PathL8Emit(
    __ubuf__ RnSmallC2Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t batchVal, uint32_t total, uint32_t mcTotal, float epsVal)
{
    uint64_t mcMask = (1ULL << mcTotal) - 1ULL;
    uint64_t totMask = (total == 64u) ? ~0ULL : ((1ULL << total) - 1ULL);
    uint32_t mBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->mPair[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->meanOut[0]), &ub->interIdx[0], mBase, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    vmul(&ub->mSqPair[0], &ub->mPair[0], &ub->mPair[0], 1, 1, 1, 1, 8, 8, 8);
    vcmpv_eq(&ub->mFinite[0], &ub->mPair[0], &ub->mPair[0], 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    RnSmallC2VarAndInv(ub, gs, mcTotal, mcMask, mcMask, epsVal);
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastM[0]),
          reinterpret_cast<__ubuf__ uint32_t*>(&ub->mPair[0]), 1, 8, 1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastI[0]),
          reinterpret_cast<__ubuf__ uint32_t*>(&ub->invPair[0]), 1, 8, 1);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, totMask);
    vsub(&ub->dPack[0], &ub->ch01[0], &ub->bcastM[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->dPack[0], &ub->dPack[0], &ub->bcastI[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t dBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->dPack[0]));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->yOut[0]), &ub->bcastIdx[0], dBase, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    uint32_t need = (1u << mcTotal) - 1u;
    uint32_t fin = static_cast<uint32_t>(ub->mFinite[0]);
    uint32_t stb = static_cast<uint32_t>(ub->mStable[0]);
    if (__builtin_expect(((fin & ~stb) & need) != 0u, 0)) {
        RnSmallC2FallbackWrite(ub, gy, gm, gs, batchVal, 8u, total, mcTotal, epsVal);
    }
}

__aicore__ static inline void RnSmallC2ReduceLong(
    __ubuf__ RnSmallC2Ub* ub, uint32_t seqLen, uint8_t chRep)
{
    vcgadd(&ub->dPack[0], &ub->ch0[0], chRep, 1, 1, 8);
    vcgadd(&ub->dPack[64], &ub->ch1[0], chRep, 1, 1, 8);
    pipe_barrier(PIPE_V);
    if (seqLen == 16u) {
        vcpadd(&ub->sumPair[0], &ub->dPack[0], 1, 1, 1, 8);
        vcpadd(&ub->sumPair[8], &ub->dPack[64], 1, 1, 1, 8);
        vcgadd(&ub->dPack[128], &ub->sqCh0[0], chRep, 1, 1, 8);
        vcgadd(&ub->dPack[192], &ub->sqCh1[0], chRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcpadd(&ub->sqPair[0], &ub->dPack[128], 1, 1, 1, 8);
        vcpadd(&ub->sqPair[8], &ub->dPack[192], 1, 1, 1, 8);
    } else if (seqLen == 32u) {
        vcpadd(&ub->dPack[0], &ub->dPack[0], 1, 1, 1, 8);
        vcpadd(&ub->dPack[64], &ub->dPack[64], 1, 1, 1, 8);
        vcgadd(&ub->dPack[128], &ub->sqCh0[0], chRep, 1, 1, 8);
        vcgadd(&ub->dPack[192], &ub->sqCh1[0], chRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcpadd(&ub->sumPair[0], &ub->dPack[0], 1, 1, 1, 8);
        vcpadd(&ub->sumPair[8], &ub->dPack[64], 1, 1, 1, 8);
        vcpadd(&ub->dPack[128], &ub->dPack[128], 1, 1, 1, 8);
        vcpadd(&ub->dPack[192], &ub->dPack[192], 1, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcpadd(&ub->sqPair[0], &ub->dPack[128], 1, 1, 1, 8);
        vcpadd(&ub->sqPair[8], &ub->dPack[192], 1, 1, 1, 8);
    } else {
        vcgadd(&ub->sumPair[0], &ub->dPack[0], 1, 1, 1, 8);
        vcgadd(&ub->sumPair[8], &ub->dPack[64], 1, 1, 1, 8);
        vcgadd(&ub->dPack[128], &ub->sqCh0[0], chRep, 1, 1, 8);
        vcgadd(&ub->dPack[192], &ub->sqCh1[0], chRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgadd(&ub->sqPair[0], &ub->dPack[128], 1, 1, 1, 8);
        vcgadd(&ub->sqPair[8], &ub->dPack[192], 1, 1, 1, 8);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallC2PathLongPrep(
    __ubuf__ RnSmallC2Ub* ub, uint32_t batchVal, uint32_t seqLen, uint8_t repTot)
{
    if (seqLen == 0u) {
        return;
    }
    uint8_t chRep = static_cast<uint8_t>((batchVal * seqLen + 63u) >> 6);
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(seqLen));
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    __ubuf__ int32_t* bI = reinterpret_cast<__ubuf__ int32_t*>(&ub->bcastIdx[0]);
    set_vector_mask(0ULL, 0xFFULL);
    vadds(bI + 8, bI, 4, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (batchVal > 2u) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(bI + 16, bI, 8, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (batchVal > 4u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(bI + 32, bI, 16, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(~0ULL, ~0ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    __ubuf__ uint32_t* xU = reinterpret_cast<__ubuf__ uint32_t*>(&ub->xIn[0]);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(&ub->ch0[0]), xU, xU, repTot, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(&ub->ch1[0]), xU, xU, repTot, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    vmul(&ub->sqCh0[0], &ub->ch0[0], &ub->ch0[0], chRep, 1, 1, 1, 8, 8, 8);
    vmul(&ub->sqCh1[0], &ub->ch1[0], &ub->ch1[0], chRep, 1, 1, 1, 8, 8, 8);
    RnSmallC2ReduceLong(ub, seqLen, chRep);
    set_vector_mask(0ULL, 0xFFFFULL);
    vmuls(&ub->mPair[0], &ub->sumPair[0], invL, 1, 1, 1, 8, 8);
    vmuls(&ub->varPair[0], &ub->sqPair[0], invL, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallC2PathLongSub(
    __ubuf__ RnSmallC2Ub* ub, uint32_t seqLen, uint8_t bRep)
{
    if (seqLen == 16u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vsub(&ub->dPack[0], &ub->xIn[0], &ub->bcastM[0], bRep, 1, 1, 0, 4, 4, 1);
    } else if (seqLen == 32u) {
        set_vector_mask(~0ULL, ~0ULL);
        vsub(&ub->dPack[0], &ub->xIn[0], &ub->bcastM[0], bRep, 1, 1, 0, 8, 8, 1);
    } else {
        set_vector_mask(~0ULL, ~0ULL);
        vsub(&ub->dPack[0], &ub->xIn[0], &ub->bcastM[0], bRep, 1, 1, 0, 16, 16, 1);
        vsub(&ub->dPack[64], &ub->xIn[64], &ub->bcastM[0], bRep, 1, 1, 0, 16, 16, 1);
    }
}

__aicore__ static inline void RnSmallC2PathLongScale(
    __ubuf__ RnSmallC2Ub* ub, uint32_t seqLen, uint8_t bRep)
{
    set_vector_mask(~0ULL, ~0ULL);
    if (seqLen == 16u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmul(&ub->yOut[0], &ub->dPack[0], &ub->bcastI[0], bRep, 1, 1, 0, 4, 4, 1);
    } else if (seqLen == 32u) {
        vmul(&ub->yOut[0], &ub->dPack[0], &ub->bcastI[0], bRep, 1, 1, 0, 8, 8, 1);
    } else {
        vmul(&ub->yOut[0], &ub->dPack[0], &ub->bcastI[0], bRep, 1, 1, 0, 16, 16, 1);
        vmul(&ub->yOut[64], &ub->dPack[64], &ub->bcastI[0], bRep, 1, 1, 0, 16, 16, 1);
    }
}

__aicore__ static inline void RnSmallC2PathLongEmit(
    __ubuf__ RnSmallC2Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t batchVal, uint32_t seqLen, float epsVal)
{
    uint32_t total = batchVal * seqLen * 2u;
    uint32_t mcTotal = batchVal * 2u;
    uint8_t bRep = static_cast<uint8_t>(batchVal);
    uint64_t mcMask = (1ULL << mcTotal) - 1ULL;
    uint64_t bcastMask = (batchVal >= 8u) ? ~0ULL : ((1ULL << (batchVal * 8u)) - 1ULL);
    uint32_t mBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->mPair[0]));
    set_vector_mask(0ULL, mcMask);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->meanOut[0]), &ub->interIdx[0], mBase, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    set_vector_mask(0ULL, bcastMask);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastM[0]), &ub->bcastIdx[0], mBase, 8, 1);
    set_vector_mask(0ULL, 0xFFFFULL);
    vmul(&ub->mSqPair[0], &ub->mPair[0], &ub->mPair[0], 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    RnSmallC2PathLongSub(ub, seqLen, bRep);
    set_vector_mask(0ULL, mcMask);
    vcmpv_eq(&ub->mFinite[0], &ub->meanOut[0], &ub->meanOut[0], 1, 1, 1, 1, 8, 8, 8);
    RnSmallC2VarAndInv(ub, gs, mcTotal, 0xFFFFULL, mcMask, epsVal);
    uint32_t invBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->invPair[0]));
    set_vector_mask(0ULL, bcastMask);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastI[0]), &ub->bcastIdx[0], invBase, 8, 1);
    pipe_barrier(PIPE_V);
    RnSmallC2PathLongScale(ub, seqLen, bRep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
}

__aicore__ static inline void RnSmallC2CheckLongFallback(
    __ubuf__ RnSmallC2Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t batchVal, uint32_t seqLen, uint32_t total, uint32_t mcTotal, float epsVal)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    uint32_t needMC = (1u << mcTotal) - 1u;
    uint32_t finMC = static_cast<uint32_t>(ub->mFinite[0]) | (static_cast<uint32_t>(ub->mFinite[1]) << 8);
    uint32_t needB = (1u << batchVal) - 1u;
    uint32_t stb0 = static_cast<uint32_t>(ub->mStable[0]);
    uint32_t stb1 = static_cast<uint32_t>(ub->mStable[1]);
    bool bad = ((finMC & needMC) != needMC) || ((stb0 & needB) != needB) || ((stb1 & needB) != needB);
    if (__builtin_expect(bad, 0)) {
        RnSmallC2FallbackWrite(ub, gy, gm, gs, batchVal, seqLen, total, mcTotal, epsVal);
    }
}

__aicore__ static inline void RnRunSmallC2(
    GM_ADDR xGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm, uint64_t bLPack, float epsVal)
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t batchVal = static_cast<uint32_t>(bLPack & 0xFFFFULL);
    uint32_t seqLen = static_cast<uint32_t>((bLPack >> 16) & 0xFFFFULL);
    if (seqLen == 0u) {
        return;
    }
    uint32_t total = batchVal * seqLen * 2u;
    uint32_t mcTotal = batchVal * 2u;
    __ubuf__ RnSmallC2Ub* const ub = reinterpret_cast<__ubuf__ RnSmallC2Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);

    copy_gm_to_ubuf(&ub->xIn[0], gx, 0, 1, static_cast<uint16_t>((total + 7u) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RnSmallC2InitIdx(ub, batchVal, seqLen);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);
    if (seqLen == 8u && batchVal <= 4u) {
        uint64_t mcMask = (1ULL << mcTotal) - 1ULL;
        RnSmallC2PathL8Stats(ub, batchVal, total, mcMask);
        RnSmallC2PathL8Emit(ub, gy, gm, gs, batchVal, total, mcTotal, epsVal);
        return;
    }
    uint8_t repTot = static_cast<uint8_t>((total + 63u) >> 6);
    RnSmallC2PathLongPrep(ub, batchVal, seqLen, repTot);
    RnSmallC2PathLongEmit(ub, gy, gm, gs, batchVal, seqLen, epsVal);
    RnSmallC2CheckLongFallback(ub, gy, gm, gs, batchVal, seqLen, total, mcTotal, epsVal);
}

#endif

}

#endif

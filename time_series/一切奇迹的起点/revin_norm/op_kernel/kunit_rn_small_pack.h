/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_SMALL_PACK_H
#define QIJI_RN_SMALL_PACK_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((cold, noinline)) static void RnSmallPackScalarFallback(
    uint32_t batchVal, uint32_t seqLen, uint32_t chVal, float epsVal, uint32_t aff)
{
    __ubuf__ RnSmallPackUb* const ub = reinterpret_cast<__ubuf__ RnSmallPackUb*>(0u);
    #pragma nounroll
    for (uint32_t b = 0u; b < batchVal; ++b) {
        for (uint32_t c = 0u; c < chVal; ++c) {
            uint32_t off = b * seqLen * chVal + c;
            uint32_t mc = b * chVal + c;
            float g = (aff != 0u) ? ub->gammaIn[c] : 1.0f;
            float bt = (aff != 0u) ? ub->betaIn[c] : 0.0f;
            RnScalarNormalizeSeries(
                &ub->xIn[off], &ub->yOut[off], seqLen, chVal, epsVal, g, bt,
                &ub->meanOut[mc], &ub->stdOut[mc]);
        }
    }
}

__aicore__ static inline void RnSmallPackInitGather(
    __ubuf__ RnSmallPackUb* ub, uint32_t seqLen, uint32_t chVal, uint32_t rowLen)
{
    __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->gatherIdx[0]);
    if (chVal == 3u && rowLen == 8u) {
        g64[0] = RnPackU32Pair(0u, 12u);
        g64[1] = RnPackU32Pair(24u, 36u);
        g64[2] = RnPackU32Pair(48u, (seqLen > 5u) ? 60u : 0u);
        g64[3] = RnPackU32Pair((seqLen > 6u) ? 72u : 0u, (seqLen > 7u) ? 84u : 0u);
        return;
    }
    if (chVal == 3u && rowLen == 16u) {
        g64[0] = RnPackU32Pair(0u, 12u);
        g64[1] = RnPackU32Pair(24u, 36u);
        g64[2] = RnPackU32Pair(48u, 60u);
        g64[3] = RnPackU32Pair(72u, 84u);
        for (uint32_t t = 8u; t < 16u; ++t) {
            ub->gatherIdx[t] = (t < seqLen) ? (t * 12u) : 0u;
        }
        return;
    }
    for (uint32_t t = 0u; t < rowLen; ++t) {
        ub->gatherIdx[t] = (t < seqLen) ? (t * chVal * 4u) : 0u;
    }
}

__aicore__ static inline void RnSmallPackInitInvC3Fixed(
    __ubuf__ uint64_t* o64, uint32_t seqLen)
{
    if (seqLen == 16u) {
        o64[0] = RnPackU32Pair(0u, 64u);
        o64[1] = RnPackU32Pair(128u, 4u);
        o64[2] = RnPackU32Pair(68u, 132u);
        o64[3] = RnPackU32Pair(8u, 72u);
        o64[4] = RnPackU32Pair(136u, 12u);
        o64[5] = RnPackU32Pair(76u, 140u);
        o64[6] = RnPackU32Pair(16u, 80u);
        o64[7] = RnPackU32Pair(144u, 20u);
        o64[8] = RnPackU32Pair(84u, 148u);
        o64[9] = RnPackU32Pair(24u, 88u);
        o64[10] = RnPackU32Pair(152u, 28u);
        o64[11] = RnPackU32Pair(92u, 156u);
        return;
    }
    o64[0] = RnPackU32Pair(0u, 32u);
    o64[1] = RnPackU32Pair(64u, 4u);
    o64[2] = RnPackU32Pair(36u, 68u);
    o64[3] = RnPackU32Pair(8u, 40u);
    o64[4] = RnPackU32Pair(72u, 12u);
    o64[5] = RnPackU32Pair(44u, 76u);
    o64[6] = RnPackU32Pair(16u, 48u);
    o64[7] = RnPackU32Pair(80u, 20u);
    o64[8] = RnPackU32Pair(52u, 84u);
    o64[9] = RnPackU32Pair(24u, 56u);
    o64[10] = RnPackU32Pair(88u, 0u);
    o64[11] = 0ULL;
}

__aicore__ static inline void RnSmallPackInitInv(
    __ubuf__ RnSmallPackUb* ub, uint32_t seqLen, uint32_t chVal, uint32_t rowLen, uint32_t bPad)
{
    __ubuf__ uint64_t* o64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->invIdx[0]);
    if (chVal == 3u && (seqLen == 16u || seqLen == 7u)) {
        RnSmallPackInitInvC3Fixed(o64, seqLen);
        return;
    }
    uint32_t rByte = rowLen * 4u;
    uint32_t pos = 0u;
    for (uint32_t t = 0u; t < seqLen; ++t) {
        uint32_t tOff = t * 4u;
        for (uint32_t c = 0u; c < chVal; ++c) {
            ub->invIdx[pos++] = c * rByte + tOff;
        }
    }
    while (pos < bPad) {
        ub->invIdx[pos++] = 0u;
    }
}

__aicore__ static inline void RnSmallPackBuildPatMask(
    __ubuf__ RnSmallPackUb* ub, uint32_t batchVal, uint32_t bElems, uint32_t bPad)
{
    uint64_t p0 = 0ULL;
    uint64_t p1 = 0ULL;
    uint64_t p2 = 0ULL;
    uint64_t p3 = 0ULL;
    uint64_t bMask = (bElems >= 64u) ? ~0ULL : ((1ULL << bElems) - 1ULL);
    for (uint32_t b = 0u; b < batchVal; ++b) {
        uint32_t bit = b * bPad;
        uint32_t w = bit >> 6;
        uint32_t sh = bit & 63u;
        uint64_t lo = bMask << sh;
        uint64_t hi = (sh == 0u) ? 0ULL : (bMask >> (64u - sh));
        if (w == 0u) {
            p0 |= lo;
            p1 |= hi;
        } else if (w == 1u) {
            p1 |= lo;
            p2 |= hi;
        } else if (w == 2u) {
            p2 |= lo;
            p3 |= hi;
        } else {
            p3 |= lo;
        }
    }
    ub->patMask[0] = p0;
    ub->patMask[4] = p1;
    ub->patMask[8] = p2;
    ub->patMask[12] = p3;
}

__aicore__ static inline void RnSmallPackBuildMeta(
    __ubuf__ RnSmallPackUb* ub, uint32_t batchVal, uint32_t seqLen, uint32_t chVal,
    uint32_t rowLen, uint32_t bElems, uint32_t bPad, uint32_t aff)
{
    __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->gatherIdx[0]);
    __ubuf__ uint64_t* o64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->invIdx[0]);
    for (uint32_t k = 0u; k < 128u; ++k) {
        g64[k] = 0ULL;
        o64[k] = 0ULL;
    }
    RnSmallPackInitGather(ub, seqLen, chVal, rowLen);
    RnSmallPackInitInv(ub, seqLen, chVal, rowLen, bPad);
    if ((bElems & 7u) != 0u) {
        RnSmallPackBuildPatMask(ub, batchVal, bElems, bPad);
    }
    if (aff != 0u) {
        for (uint32_t k = 0u; k < 64u; ++k) {
            ub->gIdx[k] = 0u;
        }
        for (uint32_t b = 0u; b < batchVal; ++b) {
            for (uint32_t c = 0u; c < chVal; ++c) {
                ub->gIdx[b * chVal + c] = c * 4u;
            }
        }
    }
}

__aicore__ static inline void RnSmallPackExpandIdx(
    __ubuf__ RnSmallPackUb* ub, uint32_t batchVal, uint32_t seqLen, uint32_t chVal,
    uint32_t rowLen, uint32_t bElems, uint32_t bPad)
{
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    __ubuf__ int32_t* gI = reinterpret_cast<__ubuf__ int32_t*>(&ub->gatherIdx[0]);
    __ubuf__ int32_t* oI = reinterpret_cast<__ubuf__ int32_t*>(&ub->invIdx[0]);
    set_vector_mask(0ULL, (1ULL << rowLen) - 1ULL);
    for (uint32_t c = 1u; c < chVal; ++c) {
        vadds(gI + c * rowLen, gI, static_cast<int32_t>(c * 4u), 1, 1, 1, 8, 8);
    }
    if (chVal == 3u && seqLen == 16u) {
        set_vector_mask(0ULL, 0xFFFFFFULL);
        vadds(oI + 24, oI, 32, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    uint32_t bRowElems = chVal * rowLen;
    set_vector_mask(0ULL, (1ULL << bRowElems) - 1ULL);
    for (uint32_t b = 1u; b < batchVal; ++b) {
        vadds(gI + b * bRowElems, gI, static_cast<int32_t>(b * bElems * 4u), 1, 1, 1, 8, 8);
    }
    if (batchVal > 1u) {
        uint64_t bpMask = (bPad >= 64u) ? ~0ULL : ((1ULL << bPad) - 1ULL);
        set_vector_mask(0ULL, bpMask);
        for (uint32_t b = 1u; b < batchVal; ++b) {
            vadds(oI + b * bPad, oI, static_cast<int32_t>(b * chVal * rowLen * 4u), 1, 1, 1, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallPackExpandAndGather(
    __ubuf__ RnSmallPackUb* ub, uint32_t batchVal, uint32_t seqLen, uint32_t chVal,
    uint32_t rowLen, uint32_t bElems, uint32_t bPad, uint32_t aff)
{
    uint32_t mcTotal = batchVal * chVal;
    uint32_t packTot = mcTotal * rowLen;
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);
    if (rowLen == 8u && seqLen < 8u) {
        vector_dup(&ub->laneMask[0], zeroVal, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        uint64_t rep8Mask = ((1ULL << seqLen) - 1ULL) * 0x0101010101010101ULL;
        set_vector_mask(0ULL, rep8Mask);
        vector_dup(&ub->laneMask[0], oneVal, 1, 1, 1, 8, 8);
    }
    RnSmallPackExpandIdx(ub, batchVal, seqLen, chVal, rowLen, bElems, bPad);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint32_t xBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->xIn[0]));
    RnVgatherChunked(&ub->xPack[0], &ub->gatherIdx[0], xBase, packTot);
    if (aff != 0u) {
        set_vector_mask(0ULL, (1ULL << mcTotal) - 1ULL);
        uint32_t gBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->gammaIn[0]));
        uint32_t bBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->betaIn[0]));
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->gammaRep[0]), &ub->gIdx[0], gBase, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(&ub->betaRep[0]), &ub->gIdx[0], bBase, 8, 1);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallPackReduce(
    __ubuf__ RnSmallPackUb* ub, uint32_t seqLen, uint32_t rowLen, uint8_t packRep, uint8_t chRep)
{
    set_vector_mask(~0ULL, ~0ULL);
    if (rowLen == 8u) {
        if (seqLen < 8u) {
            vmul(&ub->dPack[0], &ub->xPack[0], &ub->laneMask[0], packRep, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vmul(&ub->sqPack[0], &ub->dPack[0], &ub->dPack[0], packRep, 1, 1, 1, 8, 8, 8);
            vcgadd(&ub->sum0[0], &ub->dPack[0], packRep, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcgadd(&ub->sq0[0], &ub->sqPack[0], packRep, 1, 1, 8);
        } else {
            vmul(&ub->sqPack[0], &ub->xPack[0], &ub->xPack[0], packRep, 1, 1, 1, 8, 8, 8);
            vcgadd(&ub->sum0[0], &ub->xPack[0], packRep, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcgadd(&ub->sq0[0], &ub->sqPack[0], packRep, 1, 1, 8);
        }
    } else if (seqLen == 16u) {
        vmul(&ub->sqPack[0], &ub->xPack[0], &ub->xPack[0], packRep, 1, 1, 1, 8, 8, 8);
        vcgadd(&ub->tmp0[0], &ub->xPack[0], packRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcpadd(&ub->sum0[0], &ub->tmp0[0], 1, 1, 1, 8);
        vcgadd(&ub->tmpQ[0], &ub->sqPack[0], packRep, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcpadd(&ub->sq0[0], &ub->tmpQ[0], 1, 1, 1, 8);
    } else {
        vmul(&ub->sqPack[0], &ub->xPack[0], &ub->xPack[0], packRep, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, (1ULL << seqLen) - 1ULL);
        vcadd(&ub->sum0[0], &ub->xPack[0], chRep, 1, 1, 2, 0);
        pipe_barrier(PIPE_V);
        vcadd(&ub->sq0[0], &ub->sqPack[0], chRep, 1, 1, 2, 0);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallPackComputeStats(
    __ubuf__ RnSmallPackUb* ub, __gm__ float* gm, __gm__ float* gs,
    uint32_t seqLen, uint32_t mcTotal, uint32_t aff, float epsVal)
{
    if (seqLen == 0u) {
        return;
    }
    float invL = 1.0f / static_cast<float>(static_cast<int32_t>(seqLen));
    float scale1024 = 1024.0f;
    uint64_t mcMask = (1ULL << mcTotal) - 1ULL;
    set_vector_mask(0ULL, mcMask);
    vmuls(&ub->meanOut[0], &ub->sum0[0], invL, 1, 1, 1, 8, 8);
    vmuls(&ub->var0[0], &ub->sq0[0], invL, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vmul(&ub->mSq0[0], &ub->meanOut[0], &ub->meanOut[0], 1, 1, 1, 1, 8, 8, 8);
    vcmpv_eq(&ub->mFinite[0], &ub->meanOut[0], &ub->meanOut[0], 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    vsub(&ub->var0[0], &ub->var0[0], &ub->mSq0[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(&ub->var0[0], &ub->var0[0], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(&ub->tmp0[0], &ub->var0[0], scale1024, 1, 1, 1, 8, 8);
    vsqrt(&ub->stdOut[0], &ub->var0[0], 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    pipe_barrier(PIPE_V);
    vcmpv_ge(&ub->mStable[0], &ub->tmp0[0], &ub->mSq0[0], 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    vadds(&ub->sum0[0], &ub->stdOut[0], epsVal, 1, 1, 1, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], mcTotal);
    pipe_barrier(PIPE_V);
    vdiv(&ub->inv0[0], &ub->cOne[0], &ub->sum0[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (aff != 0u) {
        vmul(&ub->inv0[0], &ub->inv0[0], &ub->gammaRep[0], 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ static inline void RnSmallPackNormPacked(
    __ubuf__ RnSmallPackUb* ub, uint32_t rowLen, uint8_t packRep, uint8_t chRep, uint8_t brcbRep, uint32_t aff)
{
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastM[0]),
          reinterpret_cast<__ubuf__ uint32_t*>(&ub->meanOut[0]), 1, 8, brcbRep);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastA[0]),
          reinterpret_cast<__ubuf__ uint32_t*>(&ub->inv0[0]), 1, 8, brcbRep);
    if (aff != 0u) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(&ub->bcastB[0]),
              reinterpret_cast<__ubuf__ uint32_t*>(&ub->betaRep[0]), 1, 8, brcbRep);
    }
    pipe_barrier(PIPE_V);
    if (rowLen == 8u) {
        vsub(&ub->dPack[0], &ub->xPack[0], &ub->bcastM[0], packRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(&ub->dPack[0], &ub->dPack[0], &ub->bcastA[0], packRep, 1, 1, 1, 8, 8, 8);
        if (aff != 0u) {
            pipe_barrier(PIPE_V);
            vadd(&ub->dPack[0], &ub->dPack[0], &ub->bcastB[0], packRep, 1, 1, 1, 8, 8, 8);
        }
    } else {
        set_vector_mask(0ULL, (1ULL << rowLen) - 1ULL);
        vsub(&ub->dPack[0], &ub->xPack[0], &ub->bcastM[0], chRep, 1, 1, 0, 2, 2, 1);
        pipe_barrier(PIPE_V);
        vmul(&ub->dPack[0], &ub->dPack[0], &ub->bcastA[0], chRep, 1, 1, 0, 2, 2, 1);
        if (aff != 0u) {
            pipe_barrier(PIPE_V);
            vadd(&ub->dPack[0], &ub->dPack[0], &ub->bcastB[0], chRep, 1, 1, 0, 2, 2, 1);
        }
    }
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnSmallPackEmitY(
    __ubuf__ RnSmallPackUb* ub, __gm__ float* gy, uint32_t batchVal, uint32_t seqLen,
    uint32_t chVal, uint32_t rowLen, uint32_t bPad, uint32_t aff)
{
    uint32_t total = batchVal * seqLen * chVal;
    uint32_t mcTotal = batchVal * chVal;
    uint8_t packRep = static_cast<uint8_t>((mcTotal * rowLen + 63u) >> 6);
    uint8_t brcbRep = static_cast<uint8_t>((mcTotal + 7u) >> 3);
    bool needComp = (((seqLen * chVal) & 7u) != 0u);
    uint32_t padTot = batchVal * bPad;

    RnSmallPackNormPacked(ub, rowLen, packRep, static_cast<uint8_t>(mcTotal), brcbRep, aff);
    uint32_t dBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&ub->dPack[0]));
    __ubuf__ float* gDst = needComp ? &ub->yPad[0] : &ub->yOut[0];
    RnVgatherChunked(gDst, &ub->invIdx[0], dBase, needComp ? padTot : total);
    if (needComp) {
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(&ub->yOut[0]),
                  reinterpret_cast<__ubuf__ uint32_t*>(&ub->yPad[0]),
                  reinterpret_cast<__ubuf__ uint32_t*>(&ub->patMask[0]),
                  static_cast<uint8_t>((padTot + 63u) >> 6), 1, 0, 8, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
}

__aicore__ static inline void RnSmallPackFastExec(
    __ubuf__ RnSmallPackUb* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t batchVal, uint32_t seqLen, uint32_t chVal, uint32_t bElems, uint32_t bPad,
    uint32_t aff, float epsVal)
{
    uint32_t total = batchVal * seqLen * chVal;
    uint32_t mcTotal = batchVal * chVal;
    uint32_t rowLen = (seqLen <= 8u) ? 8u : 16u;
    uint8_t packRep = static_cast<uint8_t>((mcTotal * rowLen + 63u) >> 6);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RnSmallPackBuildMeta(ub, batchVal, seqLen, chVal, rowLen, bElems, bPad, aff);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    RnSmallPackExpandAndGather(ub, batchVal, seqLen, chVal, rowLen, bElems, bPad, aff);
    RnSmallPackReduce(ub, seqLen, rowLen, packRep, static_cast<uint8_t>(mcTotal));
    RnSmallPackComputeStats(ub, gm, gs, seqLen, mcTotal, aff, epsVal);
    RnSmallPackEmitY(ub, gy, batchVal, seqLen, chVal, rowLen, bPad, aff);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    uint32_t need = (1u << mcTotal) - 1u;
    uint32_t fin = static_cast<uint32_t>(ub->mFinite[0]) | (static_cast<uint32_t>(ub->mFinite[1]) << 8);
    uint32_t stb = static_cast<uint32_t>(ub->mStable[0]) | (static_cast<uint32_t>(ub->mStable[1]) << 8);
    if (__builtin_expect(((fin & stb) & need) != need, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        RnSmallPackScalarFallback(batchVal, seqLen, chVal, epsVal, aff);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
        RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], mcTotal);
        RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
    }
}

__aicore__ static inline void RnRunSmallPack(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint64_t dimAffPack, float epsVal)
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t batchVal = static_cast<uint32_t>(dimAffPack & 0xFFFFULL);
    uint32_t seqLen = static_cast<uint32_t>((dimAffPack >> 16) & 0xFFFFULL);
    uint32_t chVal = static_cast<uint32_t>((dimAffPack >> 32) & 0xFFFFULL);
    uint32_t aff = static_cast<uint32_t>(dimAffPack >> 48);
    if (seqLen == 0u) {
        return;
    }
    uint32_t total = batchVal * seqLen * chVal;
    uint32_t mcTotal = batchVal * chVal;
    __ubuf__ RnSmallPackUb* const ub = reinterpret_cast<__ubuf__ RnSmallPackUb*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);

    copy_gm_to_ubuf(&ub->xIn[0], gx, 0, 1, static_cast<uint16_t>((total + 7u) >> 3), 0, 0);
    if (aff != 0u) {
        uint16_t cBlk = static_cast<uint16_t>((chVal + 7u) >> 3);
        copy_gm_to_ubuf(&ub->gammaIn[0], reinterpret_cast<__gm__ float*>(gammaGm), 0, 1, cBlk, 0, 0);
        copy_gm_to_ubuf(&ub->betaIn[0], reinterpret_cast<__gm__ float*>(betaGm), 0, 1, cBlk, 0, 0);
    }
    uint32_t bElems = seqLen * chVal;
    uint32_t bPad = (bElems + 7u) & ~7u;
    bool fastShape = (mcTotal <= 16u) && (seqLen >= 2u) && (seqLen <= 16u) && (total <= 192u);
    bool fastCaps = (chVal <= 4u) && ((batchVal * bPad) <= 256u);
    if (fastShape && fastCaps) {
        RnSmallPackFastExec(ub, gy, gm, gs, batchVal, seqLen, chVal, bElems, bPad, aff, epsVal);
        return;
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    RnSmallPackScalarFallback(batchVal, seqLen, chVal, epsVal, aff);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    RnStoreAlignedOrPadF32(gm, &ub->meanOut[0], mcTotal);
    RnStoreAlignedOrPadF32(gs, &ub->stdOut[0], mcTotal);
    RnStoreAlignedOrPadF32(gy, &ub->yOut[0], total);
}

#endif

}

#endif

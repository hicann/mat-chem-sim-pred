/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_LONG_C64_H
#define QIJI_RN_LONG_C64_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ static inline void RnLongLC64LocalReduce(
    __ubuf__ RnLongLC64Ub* ub, const uint32_t* cLen, const uint32_t* cOff, uint32_t rCnt)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmul(&ub->sqBuf[0], &ub->xIn[0], &ub->xIn[0], static_cast<uint8_t>(cLen[0]), 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    __ubuf__ float* p1 = &ub->xIn[cOff[1] * 64u];
    vadd(&ub->foldBuf[0], &ub->xIn[0], p1, static_cast<uint8_t>(cLen[1]), 1, 1, 1, 8, 8, 8);
    if (cLen[0] > cLen[1]) {
        vadd(&ub->foldBuf[cLen[1] * 64u], &ub->xIn[cLen[1] * 64u], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
    }
    vmul(&ub->sqTmp[0], p1, p1, static_cast<uint8_t>(cLen[1]), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqTmp[0], static_cast<uint8_t>(cLen[1]), 1, 1, 1, 8, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    __ubuf__ float* p2 = &ub->xIn[cOff[2] * 64u];
    vadd(&ub->foldBuf[0], &ub->foldBuf[0], p2, static_cast<uint8_t>(cLen[2]), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->sqTmp[0], p2, p2, static_cast<uint8_t>(cLen[2]), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqTmp[0], static_cast<uint8_t>(cLen[2]), 1, 1, 1, 8, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    __ubuf__ float* p3 = &ub->xIn[cOff[3] * 64u];
    vadd(&ub->foldBuf[0], &ub->foldBuf[0], p3, static_cast<uint8_t>(cLen[3]), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->sqTmp[0], p3, p3, static_cast<uint8_t>(cLen[3]), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(&ub->sqBuf[0], &ub->sqBuf[0], &ub->sqTmp[0], static_cast<uint8_t>(cLen[3]), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RnFoldSum64Dual(&ub->foldBuf[0], &ub->sqBuf[0], cLen[0]);
    if (rCnt == 0u) {
        return;
    }
    float invRCnt = 1.0f / static_cast<float>(static_cast<int32_t>(rCnt));
    vmuls(&ub->localPair[0], &ub->foldBuf[0], invRCnt, 1, 1, 1, 8, 8);
    vmuls(&ub->tmpVec2[0], &ub->sqBuf[0], invRCnt, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->tmpVec[0], &ub->localPair[0], &ub->localPair[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(&ub->localPair[64], &ub->tmpVec2[0], &ub->tmpVec[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(&ub->localPair[64], &ub->localPair[64], &ub->cZero[0], 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ static inline void RnLongLC64FinalizeInv(
    __ubuf__ RnLongLC64Ub* ub, __gm__ float* gm, __gm__ float* gs,
    uint32_t b, uint32_t s, uint32_t aff, float epsVal)
{
    vsqrt(&ub->stdVec[0], &ub->tmpVec[0], 1, 1, 1, 8, 8);
    if (s == 0u) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    }
    pipe_barrier(PIPE_V);
    vadds(&ub->tmpVec[0], &ub->stdVec[0], epsVal, 1, 1, 1, 8, 8);
    if (s == 0u) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        copy_ubuf_to_gm(gm + static_cast<uint64_t>(b) * 64u, &ub->meanVec[0], 0, 1, 8, 0, 0);
        copy_ubuf_to_gm(gs + static_cast<uint64_t>(b) * 64u, &ub->stdVec[0], 0, 1, 8, 0, 0);
    }
    pipe_barrier(PIPE_V);
    vdiv(&ub->invVec[0], &ub->cOne[0], &ub->tmpVec[0], 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (aff != 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        vmul(&ub->invVec[0], &ub->invVec[0], &ub->gammaIn[0], 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ static inline void RnLongLC64GlobalStats(
    __ubuf__ RnLongLC64Ub* ub, __gm__ float* gm, __gm__ float* gs,
    uint32_t b, uint32_t s, uint32_t seqLen, uint32_t strips, uint32_t baseR,
    uint32_t remR, uint32_t aff, float epsVal)
{
    if (seqLen == 0u) {
        return;
    }
    __ubuf__ float* partBuf = &ub->foldBuf[0];
    __ubuf__ float* mWork = &ub->sqBuf[0];
    float lenF = static_cast<float>(static_cast<int32_t>(seqLen));
    float wHi = static_cast<float>(static_cast<int32_t>(baseR + 1u)) / lenF;
    float wLo = static_cast<float>(static_cast<int32_t>(baseR)) / lenF;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    vadd(mWork, partBuf, &ub->cZero[0], static_cast<uint8_t>(strips), 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);
    RnWeightedFold128(&ub->meanVec[0], mWork, &ub->tmpVec[0], &ub->tmpVec2[0], strips, remR, wHi, wLo);
    pipe_barrier(PIPE_V);
    vsub(mWork, partBuf, &ub->meanVec[0], static_cast<uint8_t>(strips), 1, 1, 1, 16, 16, 0);
    pipe_barrier(PIPE_V);
    vmul(mWork, mWork, mWork, static_cast<uint8_t>(strips), 1, 1, 1, 16, 16, 16);
    pipe_barrier(PIPE_V);
    vadd(mWork, mWork, partBuf + 64u, static_cast<uint8_t>(strips), 1, 1, 1, 16, 16, 16);
    pipe_barrier(PIPE_V);
    RnWeightedFold128(&ub->tmpVec[0], mWork, &ub->tmpVec[0], &ub->tmpVec2[0], strips, remR, wHi, wLo);
    pipe_barrier(PIPE_V);
    RnLongLC64FinalizeInv(ub, gm, gs, b, s, aff, epsVal);
}

__aicore__ static inline void RnLongLC64WriteOut(
    __ubuf__ RnLongLC64Ub* ub, __gm__ float* gy, uint64_t sOff,
    const uint32_t* cLen, const uint32_t* cOff, uint32_t b, uint32_t s, uint32_t aff)
{
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        __ubuf__ float* ck = &ub->xIn[cOff[k] * 64u];
        uint8_t kRep = static_cast<uint8_t>(cLen[k]);
        vsub(ck, ck, &ub->meanVec[0], kRep, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(ck, ck, &ub->invVec[0], kRep, 1, 1, 1, 8, 8, 0);
        if (aff != 0u) {
            pipe_barrier(PIPE_V);
            vadd(ck, ck, &ub->betaIn[0], kRep, 1, 1, 1, 8, 8, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(k));
        if (k == 0u && b == 0u && s == 0u) {
            AscendC::CrossCoreWaitFlag(9);
        }
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(k));
        copy_ubuf_to_gm(
            gy + sOff + static_cast<uint64_t>(cOff[k]) * 64u, ck,
            0, 1, static_cast<uint16_t>(cLen[k] * 8u), 0, 0);
    }
    if (!(b == 0u && s == 0u)) {
        AscendC::CrossCoreWaitFlag(9);
    }
}

__aicore__ static inline void RnLongLC64LoadAndSync(
    __ubuf__ RnLongLC64Ub* ub, __gm__ float* gx, GM_ADDR gammaGm, GM_ADDR betaGm,
    __gm__ float* gPart, uint64_t sOff, const uint32_t* cLen, const uint32_t* cOff,
    uint32_t rCnt, uint32_t s, uint32_t strips, uint32_t aff)
{
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        copy_gm_to_ubuf(
            &ub->xIn[cOff[k] * 64u], gx + sOff + static_cast<uint64_t>(cOff[k]) * 64u,
            0, 1, static_cast<uint16_t>(cLen[k] * 8u), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(k));
    }
    if (aff != 0u) {
        copy_gm_to_ubuf(&ub->gammaIn[0], reinterpret_cast<__gm__ float*>(gammaGm), 0, 1, 8, 0, 0);
        copy_gm_to_ubuf(&ub->betaIn[0], reinterpret_cast<__gm__ float*>(betaGm), 0, 1, 8, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(&ub->cZero[0], zeroVal, 1, 1, 1, 8, 8);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);
    RnLongLC64LocalReduce(ub, cLen, cOff, rCnt);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gPart + static_cast<uint64_t>(s) * 128u, &ub->localPair[0], 0, 1, 16, 0, 0);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(8);
    AscendC::CrossCoreWaitFlag(8);
    copy_gm_to_ubuf(&ub->foldBuf[0], gPart, 0, 1, static_cast<uint16_t>(strips * 16u), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(9);
}

__aicore__ static inline void RnLongLC64SplitChunks(
    uint32_t rCnt, uint32_t* cLen, uint32_t* cOff)
{
    uint32_t cBase = rCnt >> 2;
    uint32_t cRem = rCnt & 3u;
    uint32_t acc = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        cLen[k] = cBase + ((k < cRem) ? 1u : 0u);
        cOff[k] = acc;
        acc += cLen[k];
    }
}

__aicore__ static inline void RnRunLongLC64(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint64_t bLStripsAff, float epsVal)
{
    uint32_t batchVal = static_cast<uint32_t>(bLStripsAff & 0xFFFFULL);
    uint32_t seqLen = static_cast<uint32_t>((bLStripsAff >> 16) & 0xFFFFULL);
    uint32_t strips = static_cast<uint32_t>((bLStripsAff >> 32) & 0xFFULL);
    uint32_t aff = static_cast<uint32_t>((bLStripsAff >> 40) & 1ULL);
    if (strips == 0u || seqLen == 0u) {
        return;
    }
    uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t b = bid / strips;
    uint32_t s = bid % strips;
    if (b >= batchVal) {
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(8);
        AscendC::CrossCoreWaitFlag(8);
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(9);
        AscendC::CrossCoreWaitFlag(9);
        return;
    }
    uint32_t baseR = seqLen / strips;
    uint32_t remR = seqLen % strips;
    uint32_t r0 = s * baseR + ((s < remR) ? s : remR);
    uint32_t rCnt = baseR + ((s < remR) ? 1u : 0u);
    uint64_t sOff = static_cast<uint64_t>(b) * seqLen * 64u + static_cast<uint64_t>(r0) * 64u;
    uint32_t cLen[4];
    uint32_t cOff[4];
    RnLongLC64SplitChunks(rCnt, cLen, cOff);
    __ubuf__ RnLongLC64Ub* const ub = reinterpret_cast<__ubuf__ RnLongLC64Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm);
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm);
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm);
    __gm__ float* const gPart = gy + static_cast<uint64_t>(b) * strips * 128u;
    RnLongLC64LoadAndSync(ub, gx, gammaGm, betaGm, gPart, sOff, cLen, cOff, rCnt, s, strips, aff);
    RnLongLC64GlobalStats(ub, gm, gs, b, s, seqLen, strips, baseR, remR, aff, epsVal);
    RnLongLC64WriteOut(ub, gy, sOff, cLen, cOff, b, s, aff);
}

#endif

}

#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_PREFIX_H
#define KUNIT_EC_PREFIX_H

#include "kunit_ec_pairs.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void EcApplyM12QuadStep(
    __ubuf__ float* grpF, __ubuf__ float* idxF, __ubuf__ float* onesF,
    __ubuf__ float* s0, __ubuf__ float* s1, __ubuf__ float* s2, __ubuf__ float* s3,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* m3,
    __ubuf__ const uint32_t* dupPos, int32_t j, uint8_t rep, bool use4Way, bool& firstSub)
{
    float d0 = static_cast<float>(static_cast<int32_t>(dupPos[j + 0])) - 0.5f;
    float d1 = static_cast<float>(static_cast<int32_t>(dupPos[j + 1])) - 0.5f;
    float d2 = static_cast<float>(static_cast<int32_t>(dupPos[j + 2])) - 0.5f;
    float d3 = static_cast<float>(static_cast<int32_t>(dupPos[j + 3])) - 0.5f;
    vcmpvs_gt(m0, idxF, d0, rep, 1, 1, 8, 8);
    vcmpvs_gt(m1, idxF, d1, rep, 1, 1, 8, 8);
    vcmpvs_gt(m2, idxF, d2, rep, 1, 1, 8, 8);
    vcmpvs_gt(m3, idxF, d3, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(s0, onesF, m0, rep, 1, 1, 1, 8, 8, 8, 1);
    vsel(s1, onesF, m1, rep, 1, 1, 1, 8, 8, 8, 1);
    if (use4Way) {
        vsel(s2, onesF, m2, rep, 1, 1, 1, 8, 8, 8, 1);
        vsel(s3, onesF, m3, rep, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vadd(s0, s0, s1, rep, 1, 1, 1, 8, 8, 8);
        vadd(s2, s2, s3, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(s0, s0, s2, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(grpF, firstSub ? idxF : grpF, s0, rep, 1, 1, 1, 8, 8, 8);
        firstSub = false;
        pipe_barrier(PIPE_V);
        return;
    }
    pipe_barrier(PIPE_V);
    vadd(s0, s0, s1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(grpF, firstSub ? idxF : grpF, s0, rep, 1, 1, 1, 8, 8, 8);
    firstSub = false;
    vsel(s0, onesF, m2, rep, 1, 1, 1, 8, 8, 8, 1);
    vsel(s1, onesF, m3, rep, 1, 1, 1, 8, 8, 8, 1);
    pipe_barrier(PIPE_V);
    vadd(s0, s0, s1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(grpF, grpF, s0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void EcApplyM12SubLoop(
    __ubuf__ float* grpF, __ubuf__ float* idxF, __ubuf__ float* onesF,
    __ubuf__ float* s0, __ubuf__ float* s1, __ubuf__ float* s2, __ubuf__ float* s3,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, __ubuf__ uint8_t* m3,
    __ubuf__ const uint32_t* dupPos, int32_t mCnt, uint8_t rep, bool use4Way)
{
    int32_t j = 0;
    bool firstSub = true;
    for (; j + 3 < mCnt; j += 4) {
        EcApplyM12QuadStep(grpF, idxF, onesF, s0, s1, s2, s3, m0, m1, m2, m3, dupPos, j, rep, use4Way, firstSub);
    }
    for (; j + 1 < mCnt; j += 2) {
        float d0 = static_cast<float>(static_cast<int32_t>(dupPos[j + 0])) - 0.5f;
        float d1 = static_cast<float>(static_cast<int32_t>(dupPos[j + 1])) - 0.5f;
        vcmpvs_gt(m0, idxF, d0, rep, 1, 1, 8, 8);
        vcmpvs_gt(m1, idxF, d1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(s0, onesF, m0, rep, 1, 1, 1, 8, 8, 8, 1);
        vsel(s1, onesF, m1, rep, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vadd(s0, s0, s1, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(grpF, firstSub ? idxF : grpF, s0, rep, 1, 1, 1, 8, 8, 8);
        firstSub = false;
        pipe_barrier(PIPE_V);
    }
    if (j < mCnt) {
        float dj = static_cast<float>(static_cast<int32_t>(dupPos[j])) - 0.5f;
        vcmpvs_gt(m0, idxF, dj, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(s0, onesF, m0, rep, 1, 1, 1, 8, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vsub(grpF, firstSub ? idxF : grpF, s0, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

template <int32_t N>
__aicore__ inline void EcHillisSteeleSteps(
    __ubuf__ uint32_t* grpU32, __ubuf__ float* gAFull, __ubuf__ float* gBFull, __ubuf__ uint32_t* idx4)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    __ubuf__ float* gA = gAFull + N;
    __ubuf__ float* gB = gBFull + N;
    uint32_t baseM8 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(gAFull + (N - 8)));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(gB), idx4, baseM8 + 28u, 8, kRep);
    pipe_barrier(PIPE_V);
    vadd(gA, gA, gB, kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(gB), idx4, baseM8 + 24u, 8, kRep);
    pipe_barrier(PIPE_V);
    vadd(gA, gA, gB, kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(gB), idx4, baseM8 + 16u, 8, kRep);
    pipe_barrier(PIPE_V);
    vadd(gA, gA, gB, kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gB, gA, gAFull + (N - 8), kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gA, gB, gBFull + (N - 16), kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gB, gA, gAFull + (N - 32), kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gA, gB, gBFull + (N - 64), kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gB, gA, gAFull + (N - 128), kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(gA, gB, gBFull + (N - 256), kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* res = gA;
    if constexpr (N >= 1024) {
        vadd(gB, gA, gAFull + (N - 512), kRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        res = gB;
    }
    if constexpr (N >= 2048) {
        vadd(gA, gB, gBFull + (N - 1024), kRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        res = gA;
    }
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(grpU32), res, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline void EcPrefixSumM12Path(
    __ubuf__ uint32_t* grpU32, __ubuf__ uint8_t* maskFirst, __ubuf__ uint32_t* idx0,
    __ubuf__ float* gAFull, __ubuf__ float* gBFull, __ubuf__ float* onesF,
    __ubuf__ uint8_t* maskTmp, int32_t k, int32_t mCnt)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    __ubuf__ float* idxF = gAFull;
    __ubuf__ float* grpF = gAFull + N;
    __ubuf__ float* zeroF = reinterpret_cast<__ubuf__ float*>(maskTmp + 768);
    __ubuf__ uint32_t* dupPos = reinterpret_cast<__ubuf__ uint32_t*>(maskTmp + 832);
    float oneVal = 1.0f;
    float zeroVal = 0.0f;
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(maskTmp),
         reinterpret_cast<__ubuf__ uint16_t*>(maskFirst), 1, 1, 1, 8, 8);
    vconv_s322f32(idxF, reinterpret_cast<__ubuf__ int32_t*>(idx0), kRep, 1, 1, 8, 8);
    vector_dup(onesF, oneVal, kRep, 1, 1, 8, 0);
    EcMaskCount(8);
    vector_dup(zeroF, zeroVal, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    pipe_barrier(PIPE_V);
    EcCompactU32(dupPos, idx0, reinterpret_cast<__ubuf__ uint32_t*>(maskTmp), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    set_cmpmask(zeroF);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    EcApplyM12SubLoop(grpF, idxF, onesF, gBFull, gBFull + N, nullptr, nullptr,
                      maskTmp, maskTmp + 256, maskTmp + 512, maskTmp + 640, dupPos, mCnt, kRep, false);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(grpU32), grpF, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline void EcPrefixSumSmart(
    __ubuf__ uint32_t* grpU32, __ubuf__ uint8_t* maskFirst, __ubuf__ uint8_t* maskNew,
    __ubuf__ uint32_t* idx0, __ubuf__ uint32_t* idx4, __ubuf__ float* gAFull,
    __ubuf__ float* gBFull, __ubuf__ float* onesF, __ubuf__ uint8_t* maskTmp,
    int32_t k, int32_t kp, bool isAllPairs)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    int32_t mCnt = k - kp;
    if (mCnt == 0) {
        vadds(reinterpret_cast<__ubuf__ int32_t*>(grpU32),
              reinterpret_cast<__ubuf__ int32_t*>(idx0), 0, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    if (isAllPairs) {
        EcInitHalfFromIdx0<N>(grpU32, idx0);
        return;
    }
    if (mCnt <= 12) {
        EcPrefixSumM12Path<N>(grpU32, maskFirst, idx0, gAFull, gBFull, onesF, maskTmp, k, mCnt);
        return;
    }
    float zeroVal = 0.0f;
    float oneVal = 1.0f;
    vector_dup(gAFull, zeroVal, kRep, 1, 1, 8, 0);
    vector_dup(gBFull, zeroVal, kRep, 1, 1, 8, 0);
    vector_dup(onesF, oneVal, kRep, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(gAFull);
    pipe_barrier(PIPE_V);
    vsel(gAFull + N, onesF, maskNew, kRep, 1, 1, 1, 8, 8, 8, 1);
    pipe_barrier(PIPE_V);
    EcHillisSteeleSteps<N>(grpU32, gAFull, gBFull, idx4);
}

template <int32_t N>
__aicore__ inline __ubuf__ uint32_t* EcSelectBucketMaskPos(
    __ubuf__ float* ordF, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi, __ubuf__ uint8_t* mBkt,
    int32_t k, int32_t lo, int32_t hi)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    if (lo == 0) {
        float hiF = static_cast<float>(hi) - 0.5f;
        vcmpvs_lt(mBkt, ordF, hiF, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return reinterpret_cast<__ubuf__ uint32_t*>(mBkt);
    }
    if (hi == k) {
        float loF = static_cast<float>(lo) - 0.5f;
        vcmpvs_gt(mBkt, ordF, loF, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return reinterpret_cast<__ubuf__ uint32_t*>(mBkt);
    }
    float loF = static_cast<float>(lo) - 0.5f;
    float hiF = static_cast<float>(hi) - 0.5f;
    vcmpvs_gt(mLo, ordF, loF, kRep, 1, 1, 8, 8);
    vcmpvs_lt(mHi, ordF, hiF, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(mBkt),
         reinterpret_cast<__ubuf__ uint16_t*>(mLo),
         reinterpret_cast<__ubuf__ uint16_t*>(mHi), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return reinterpret_cast<__ubuf__ uint32_t*>(mBkt);
}

template <int32_t N>
__aicore__ inline __ubuf__ uint32_t* EcSelectBucketMaskNeg(
    __ubuf__ float* negOrdF, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi, __ubuf__ uint8_t* mBkt,
    int32_t k, int32_t lo, int32_t hi, bool openHiAtK)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    if (lo == 0) {
        float hf = -static_cast<float>(hi) + 0.5f;
        vcmpvs_gt(mBkt, negOrdF, hf, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return reinterpret_cast<__ubuf__ uint32_t*>(mBkt);
    }
    if (openHiAtK && hi == k) {
        float lf = -static_cast<float>(lo) + 0.5f;
        vcmpvs_lt(mBkt, negOrdF, lf, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return reinterpret_cast<__ubuf__ uint32_t*>(mBkt);
    }
    float lf = -static_cast<float>(lo) + 0.5f;
    float hf = -static_cast<float>(hi) + 0.5f;
    vcmpvs_lt(mLo, negOrdF, lf, kRep, 1, 1, 8, 8);
    vcmpvs_gt(mHi, negOrdF, hf, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(mBkt),
         reinterpret_cast<__ubuf__ uint16_t*>(mLo),
         reinterpret_cast<__ubuf__ uint16_t*>(mHi), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return reinterpret_cast<__ubuf__ uint32_t*>(mBkt);
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcBucketInvCompute(
    __ubuf__ uint32_t* ord, __ubuf__ uint32_t* grpU32,
    __ubuf__ float* ordF, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi, __ubuf__ uint8_t* mBkt,
    __ubuf__ float* subOrdF, __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc,
    __ubuf__ float* sbufA, __ubuf__ float* sbufB, __ubuf__ uint32_t* invLoc,
    int32_t k, int32_t lo, int32_t hi)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((B_SIZE + 63) >> 6);
    int32_t cnt = hi - lo;
    if (cnt < B_SIZE) {
        float negBig = -3.4e38f;
        vector_dup(subSc, negBig, kBrep, 1, 1, 8, 0);
    }
    vconv_s322f32(ordF, reinterpret_cast<__ubuf__ int32_t*>(ord), kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ uint32_t* mb32 = EcSelectBucketMaskPos<N>(ordF, mLo, mHi, mBkt, k, lo, hi);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subOrdF),
                 reinterpret_cast<__ubuf__ uint32_t*>(ordF), mb32, k);
    EcCompactU32(subGrp, grpU32, mb32, k);
    pipe_barrier(PIPE_V);
    float negOne = -1.0f;
    if ((cnt & 63) == 0) {
        vmuls(subSc, subOrdF, negOne, static_cast<uint8_t>(cnt >> 6), 1, 1, 8, 8);
    } else {
        EcMaskCount(cnt);
        vmuls(subSc, subOrdF, negOne, 1, 1, 1, 8, 8);
        EcMaskNormAll();
    }
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = EcSort<B_SIZE>(sbufA, sbufB, subSc, subGrp);
    EcExtractIdx<B_SIZE>(invLoc, p2);
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcBucketInvEmit(
    __gm__ int32_t* inverse, __ubuf__ uint32_t* ord, __ubuf__ uint32_t* grpU32,
    __ubuf__ float* ordF, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi, __ubuf__ uint8_t* mBkt,
    __ubuf__ float* subOrdF, __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc,
    __ubuf__ float* sbufA, __ubuf__ float* sbufB, __ubuf__ uint32_t* invLoc,
    int32_t k, int32_t lo, int32_t hi)
{
    EcBucketInvCompute<N, B_SIZE>(ord, grpU32, ordF, mLo, mHi, mBkt, subOrdF, subGrp, subSc,
                                  sbufA, sbufB, invLoc, k, lo, hi);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    EcStoreInvSlice(inverse, lo, invLoc, hi - lo);
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcPrepBucketM12Sub(
    __ubuf__ uint32_t* ord, __ubuf__ uint32_t* idx0, __ubuf__ uint8_t* maskFirst,
    __ubuf__ float* ordF, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi, __ubuf__ uint8_t* mBkt,
    __ubuf__ float* subOrdF, __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc,
    __ubuf__ float* onesSub, __ubuf__ float* zeroF, __ubuf__ uint32_t* dupPos, int32_t k, int32_t lo, int32_t hi)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((B_SIZE + 63) >> 6);
    int32_t cnt = hi - lo;
    float negBig = -3.4e38f;
    float oneVal = 1.0f;
    float zeroVal = 0.0f;
    float negOne = -1.0f;
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(mLo + 256),
         reinterpret_cast<__ubuf__ uint16_t*>(maskFirst), 1, 1, 1, 8, 8);
    if (cnt < B_SIZE) {
        vector_dup(subSc, negBig, kBrep, 1, 1, 8, 0);
    }
    vconv_s322f32(ordF, reinterpret_cast<__ubuf__ int32_t*>(ord), kRep, 1, 1, 8, 8);
    vector_dup(onesSub, oneVal, kBrep, 1, 1, 8, 0);
    EcMaskCount(8);
    vector_dup(zeroF, zeroVal, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    pipe_barrier(PIPE_V);
    EcCompactU32(dupPos, idx0, reinterpret_cast<__ubuf__ uint32_t*>(mLo + 256), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ uint32_t* mb32 = EcSelectBucketMaskPos<N>(ordF, mLo, mHi, mBkt, k, lo, hi);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subOrdF),
                 reinterpret_cast<__ubuf__ uint32_t*>(ordF), mb32, k);
    EcCompactU32(subGrp, idx0, mb32, k);
    pipe_barrier(PIPE_V);
    if ((cnt & 63) == 0) {
        vmuls(subSc, subOrdF, negOne, static_cast<uint8_t>(cnt >> 6), 1, 1, 8, 8);
    } else {
        EcMaskCount(cnt);
        vmuls(subSc, subOrdF, negOne, 1, 1, 1, 8, 8);
        EcMaskNormAll();
    }
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcBucketInvM12Compute(
    __ubuf__ uint32_t* ord, __ubuf__ uint32_t* idx0, __ubuf__ uint8_t* maskFirst,
    __ubuf__ float* ordF, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi, __ubuf__ uint8_t* mBkt,
    __ubuf__ float* subOrdF, __ubuf__ uint32_t* subGrp, __ubuf__ float* subSc,
    __ubuf__ float* scratch, __ubuf__ uint32_t* invLoc,
    int32_t k, int32_t mCnt, int32_t lo, int32_t hi)
{
    static constexpr uint8_t kBrep = static_cast<uint8_t>((B_SIZE + 63) >> 6);
    __ubuf__ float* subIdxF = scratch;
    __ubuf__ float* subGrpF = scratch + B_SIZE;
    __ubuf__ float* onesSub = scratch + 2 * B_SIZE;
    __ubuf__ float* zeroF = reinterpret_cast<__ubuf__ float*>(mLo + 768);
    __ubuf__ uint32_t* dupPos = reinterpret_cast<__ubuf__ uint32_t*>(mLo + 832);
    EcPrepBucketM12Sub<N, B_SIZE>(ord, idx0, maskFirst, ordF, mLo, mHi, mBkt,
                                  subOrdF, subGrp, subSc, onesSub, zeroF, dupPos, k, lo, hi);
    vconv_s322f32(subIdxF, reinterpret_cast<__ubuf__ int32_t*>(subGrp), kBrep, 1, 1, 8, 8);
    set_cmpmask(zeroF);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    EcApplyM12SubLoop(subGrpF, subIdxF, onesSub,
                      scratch + 3 * B_SIZE, scratch + 4 * B_SIZE, scratch + 5 * B_SIZE, scratch + 6 * B_SIZE,
                      mLo + 256, mLo + 320, mLo + 384, mLo + 448, dupPos, mCnt, kBrep, true);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(subGrp), subGrpF, kBrep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = EcSort<B_SIZE>(scratch + 7 * B_SIZE, scratch + 9 * B_SIZE, subSc, subGrp);
    EcExtractIdx<B_SIZE>(invLoc, p2);
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcPrepFastM12NegBufs(
    __ubuf__ uint32_t* idx0, __ubuf__ float* subSc, __ubuf__ float* onesSub,
    __ubuf__ uint8_t* maskS, __ubuf__ float* idxF, __ubuf__ float* negIdxF)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((B_SIZE + 63) >> 6);
    float negBig = -3.4e38f;
    float oneVal = 1.0f;
    float zeroVal = 0.0f;
    float negOne = -1.0f;
    vector_dup(subSc, negBig, kBrep, 1, 1, 8, 0);
    vector_dup(onesSub, oneVal, kBrep, 1, 1, 8, 0);
    EcMaskCount(8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(maskS + 768), zeroVal, 1, 1, 1, 8, 0);
    EcMaskNormAll();
    vconv_s322f32(idxF, reinterpret_cast<__ubuf__ int32_t*>(idx0), kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(negIdxF, idxF, negOne, kRep, 1, 1, 8, 8);
}

template <int32_t N, int32_t B_SIZE>
__aicore__ inline void EcFastM12NegInvPath(
    const EcBaseLayout& l, __gm__ int32_t* inverse,
    __ubuf__ float* idxF, __ubuf__ float* negIdxF, __ubuf__ float* scratchBkt,
    __ubuf__ uint8_t* maskS, __ubuf__ uint8_t* maskD, __ubuf__ uint8_t* maskNew,
    __ubuf__ float* subSc, __ubuf__ uint32_t* subGrp, __ubuf__ uint32_t* invLoc,
    __ubuf__ uint32_t* dupPos, int32_t k, int32_t mCnt, int32_t lo, int32_t hi)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    static constexpr uint8_t kBrep = static_cast<uint8_t>((B_SIZE + 63) >> 6);
    __ubuf__ float* props = EcSort<N>(l.bufA, l.bufB, l.scores, reinterpret_cast<__ubuf__ uint32_t*>(negIdxF));
    __ubuf__ float* negOrdF = reinterpret_cast<__ubuf__ float*>(l.ord);
    EcExtractIdx<N>(l.ord, props);
    EcExtractVal<N>(l.scores, props);
    pipe_barrier(PIPE_V);
    uint32_t spAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.scoresPad)) + 28u;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(l.bufA), l.idx4, spAddr, 8, kRep);
    __ubuf__ uint32_t* mb32 = EcSelectBucketMaskNeg<N>(negOrdF, maskS, maskD, maskNew, k, lo, hi, true);
    vcmpv_eq(maskS, l.scores, l.bufA, kRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    EcCompactU32(dupPos, l.idx0, reinterpret_cast<__ubuf__ uint32_t*>(maskS), k);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ float* subIdxF = scratchBkt;
    __ubuf__ float* subGrpF = scratchBkt + B_SIZE;
    __ubuf__ float* onesSub = scratchBkt + 2 * B_SIZE;
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subSc), l.ord, mb32, k);
    EcCompactU32(reinterpret_cast<__ubuf__ uint32_t*>(subIdxF),
                 reinterpret_cast<__ubuf__ uint32_t*>(idxF), mb32, k);
    set_cmpmask(reinterpret_cast<__ubuf__ float*>(maskS + 768));
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    EcApplyM12SubLoop(subGrpF, subIdxF, onesSub,
                      scratchBkt + 3 * B_SIZE, scratchBkt + 4 * B_SIZE,
                      scratchBkt + 5 * B_SIZE, scratchBkt + 6 * B_SIZE,
                      maskS + 256, maskS + 320, maskS + 384, maskS + 448, dupPos, mCnt, kBrep, true);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(subGrp), subGrpF, kBrep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* p2 = EcSort<B_SIZE>(l.bufA, l.bufB, subSc, subGrp);
    EcExtractIdx<B_SIZE>(invLoc, p2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    EcStoreInvSlice(inverse, lo, invLoc, hi - lo);
}

#endif

}

#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_PAIRS_H
#define KUNIT_EC_PAIRS_H

#include "kunit_ec_vec_base.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline bool EcCheckAllPairs(__ubuf__ const uint8_t* maskFirst, int32_t k, int32_t kp)
{
    if (k != 2 * kp) {
        return false;
    }
    __ubuf__ const uint64_t* m64 = reinterpret_cast<__ubuf__ const uint64_t*>(maskFirst);
    int32_t fullWords = k >> 6;
    uint64_t diff = 0ULL;
    for (int32_t w = 0; w < fullWords; ++w) {
        diff |= (m64[w] ^ 0x5555555555555555ULL);
    }
    int32_t rem = k & 63;
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        diff |= (m64[fullWords] ^ 0x5555555555555555ULL) & mask;
    }
    return diff == 0ULL;
}

__aicore__ inline void EcPairsVecXorReduce(
    __ubuf__ const uint8_t* maskFirst, __ubuf__ uint8_t* tmpA, __ubuf__ uint8_t* tmpB)
{
    __ubuf__ uint16_t* m16 = reinterpret_cast<__ubuf__ uint16_t*>(const_cast<__ubuf__ uint8_t*>(maskFirst));
    __ubuf__ uint16_t* p16 = reinterpret_cast<__ubuf__ uint16_t*>(tmpA);
    __ubuf__ uint16_t* d16 = reinterpret_cast<__ubuf__ uint16_t*>(tmpB);
    __ubuf__ uint16_t* a16 = d16 + 128;
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(p16), 0x55555555u, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vor(d16, m16, p16, 1, 1, 1, 1, 8, 8, 8);
    vand(a16, m16, p16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vnot(a16, a16, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(d16, d16, a16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    EcMaskCount(32);
    vor(d16, d16, d16 + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 32);
    vor(d16, d16, d16 + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 16);
    vor(d16, d16, d16 + 16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 16);
    vor(d16, d16, d16 + 96, 1, 1, 1, 1, 8, 8, 8);
    EcMaskNormAll();
}

__aicore__ inline bool EcPairsReadReduced(__ubuf__ const uint8_t* tmpB, int32_t k)
{
    __ubuf__ const uint64_t* d64 = reinterpret_cast<__ubuf__ const uint64_t*>(tmpB);
    uint64_t diff = d64[0] | d64[1] | d64[2] | d64[3];
    int32_t fullWords = k >> 6;
    for (int32_t w = 28; w < fullWords; ++w) {
        diff |= d64[w];
    }
    int32_t rem = k & 63;
    if (rem > 0) {
        diff |= d64[fullWords] & ((1ULL << rem) - 1ULL);
    }
    return diff == 0ULL;
}

template <int32_t N>
__aicore__ inline bool EcCheckAllPairsFast(
    __ubuf__ const uint8_t* maskFirst, __ubuf__ uint8_t* tmpA, __ubuf__ uint8_t* tmpB, int32_t k, int32_t kp)
{
    if (k != 2 * kp) {
        return false;
    }
    if constexpr (N == 2048) {
        if (k >= 1792) {
            EcPairsVecXorReduce(maskFirst, tmpA, tmpB);
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            return EcPairsReadReduced(tmpB, k);
        }
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    return EcCheckAllPairs(maskFirst, k, kp);
}

template <int32_t N>
__aicore__ inline void EcCheckAllPairsVecPrep(
    __ubuf__ const uint8_t* maskFirst, __ubuf__ uint8_t* tmpA, __ubuf__ uint8_t* tmpB, int32_t k)
{
    if constexpr (N == 2048) {
        if (k >= 1792) {
            EcPairsVecXorReduce(maskFirst, tmpA, tmpB);
        }
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
}

template <int32_t N>
__aicore__ inline bool EcCheckAllPairsScalarRead(
    __ubuf__ const uint8_t* maskFirst, __ubuf__ const uint8_t* tmpB, int32_t k, int32_t kp)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    if (k != 2 * kp) {
        return false;
    }
    if constexpr (N == 2048) {
        if (k >= 1792) {
            return EcPairsReadReduced(tmpB, k);
        }
    }
    return EcCheckAllPairs(maskFirst, k, kp);
}

__aicore__ inline void EcBuildMaskNewFromBit0(
    __ubuf__ uint16_t* bit0, __ubuf__ uint8_t* maskFirst, __ubuf__ uint8_t* maskTmp,
    __ubuf__ uint8_t* maskNew, bool initBit0)
{
    if (initBit0) {
        vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(bit0), 0u, 1, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        reinterpret_cast<__ubuf__ uint64_t*>(bit0)[0] = 1ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(maskTmp), bit0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(maskNew),
         reinterpret_cast<__ubuf__ uint16_t*>(maskFirst),
         reinterpret_cast<__ubuf__ uint16_t*>(maskTmp), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void EcCopyPairRange(
    __ubuf__ float* aa, __ubuf__ float* oo, __gm__ const float* attr,
    const __ubuf__ uint64_t* ord64, int32_t baseG, int32_t iStart, int32_t iEnd, int32_t d, uint16_t dBlk)
{
    int32_t i = iStart;
    for (; i + 3 < iEnd; i += 4) {
        uint64_t p0 = ord64[baseG + i + 0];
        uint64_t p1 = ord64[baseG + i + 1];
        uint64_t p2 = ord64[baseG + i + 2];
        uint64_t p3 = ord64[baseG + i + 3];
        copy_gm_to_ubuf(aa + (i + 0) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p0 & 0xFFFFFFFFULL) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(oo + (i + 0) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p0 >> 32) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(aa + (i + 1) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p1 & 0xFFFFFFFFULL) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(oo + (i + 1) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p1 >> 32) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(aa + (i + 2) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p2 & 0xFFFFFFFFULL) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(oo + (i + 2) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p2 >> 32) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(aa + (i + 3) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p3 & 0xFFFFFFFFULL) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(oo + (i + 3) * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p3 >> 32) * d),
                        0, 1, dBlk, 0, 0);
    }
    for (; i < iEnd; ++i) {
        uint64_t p0 = ord64[baseG + i];
        copy_gm_to_ubuf(aa + i * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p0 & 0xFFFFFFFFULL) * d),
                        0, 1, dBlk, 0, 0);
        copy_gm_to_ubuf(oo + i * d,
                        const_cast<__gm__ float*>(attr + static_cast<int32_t>(p0 >> 32) * d),
                        0, 1, dBlk, 0, 0);
    }
}

template <int32_t N>
__aicore__ inline void EcEmitOutSrcDstHelper(
    __gm__ int32_t* outSrc, __gm__ int32_t* outDst,
    const EcBaseLayout& l, __ubuf__ uint32_t* maskFirstU32,
    int32_t k, int32_t kp, bool sortedSdReady, bool allPairs)
{
    __ubuf__ int32_t* sortedS = reinterpret_cast<__ubuf__ int32_t*>(l.sf);
    __ubuf__ int32_t* sortedD = reinterpret_cast<__ubuf__ int32_t*>(l.tf);
    uint32_t kpBytes = static_cast<uint32_t>(kp * 4);
    if (sortedSdReady) {
        __ubuf__ uint32_t* os = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
        __ubuf__ uint32_t* od = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA + N);
        EcCompactU32(os, reinterpret_cast<__ubuf__ uint32_t*>(sortedS), maskFirstU32, k);
        EcCompactU32(od, reinterpret_cast<__ubuf__ uint32_t*>(sortedD), maskFirstU32, k);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(outSrc, reinterpret_cast<__ubuf__ int32_t*>(os), 0, 1, kpBytes, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(outDst, reinterpret_cast<__ubuf__ int32_t*>(od), 0, 1, kpBytes, 0, 0, 0, 0);
        return;
    }
    __ubuf__ uint32_t* uniqOrd = reinterpret_cast<__ubuf__ uint32_t*>(l.bufA);
    if (allPairs) {
        vreducev2(uniqOrd, l.ord, l.ord, static_cast<uint8_t>(N >> 6), 1, 1, 8, 0);
    } else {
        EcCompactU32(uniqOrd, l.ord, maskFirstU32, k);
    }
    pipe_barrier(PIPE_V);
    EcMaskCount(kp);
    vmuls(reinterpret_cast<__ubuf__ int32_t*>(uniqOrd),
          reinterpret_cast<__ubuf__ int32_t*>(uniqOrd), 4, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sortedS), uniqOrd,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.s)), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sortedD), uniqOrd,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(l.t)), 8, 1);
    EcMaskNormAll();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(outSrc, sortedS, 0, 1, kpBytes, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(outDst, sortedD, 0, 1, kpBytes, 0, 0, 0, 0);
}

#endif

}

#endif

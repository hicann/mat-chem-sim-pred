/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsNeighborListPbc {
namespace NsMicro {

__aicore__ inline void WrapMicroSplitQ(__ubuf__ float* pQ, __ubuf__ float* pQHi, __ubuf__ float* pQLo)
{
    vshr(reinterpret_cast<__ubuf__ uint32_t*>(pQHi), reinterpret_cast<__ubuf__ uint32_t*>(pQ), uint32_t(12U), 1U, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vshl(reinterpret_cast<__ubuf__ uint32_t*>(pQHi), reinterpret_cast<__ubuf__ uint32_t*>(pQHi), uint32_t(12U), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(pQLo, pQ, pQHi, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void WrapMicroCalcFrac(
    __ubuf__ const float* pMeta, __ubuf__ float* pX, __ubuf__ float* pF,
    uint32_t xyzStride, bool isOrtho)
{
    if (isOrtho) {
        float iv0 = pMeta[40], iv4 = pMeta[44], iv8 = pMeta[48];
        vmuls(pF, pX, iv0, 1U, 1U, 1U, 8U, 8U);
        vmuls(pF + xyzStride, pX + xyzStride, iv4, 1U, 1U, 1U, 8U, 8U);
        vmuls(pF + 2U * xyzStride, pX + 2U * xyzStride, iv8, 1U, 1U, 1U, 8U, 8U);
        return;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        __ubuf__ float* pSrc = pX + r * xyzStride;
        float m0 = pMeta[40U + r * 3U], m1 = pMeta[40U + r * 3U + 1U], m2 = pMeta[40U + r * 3U + 2U];
        if (r == 0U) {
            vmuls(pF, pSrc, m0, 1U, 1U, 1U, 8U, 8U);
            vmuls(pF + xyzStride, pSrc, m1, 1U, 1U, 1U, 8U, 8U);
            vmuls(pF + 2U * xyzStride, pSrc, m2, 1U, 1U, 1U, 8U, 8U);
        } else {
            if (m0 != 0.0f) vaxpy(pF, pSrc, m0, 1U, 1U, 1U, 8U, 8U);
            if (m1 != 0.0f) vaxpy(pF + xyzStride, pSrc, m1, 1U, 1U, 1U, 8U, 8U);
            if (m2 != 0.0f) vaxpy(pF + 2U * xyzStride, pSrc, m2, 1U, 1U, 1U, 8U, 8U);
        }
        if (r < 2U) pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void WrapMicroAxpy3(
    __ubuf__ float* pX, __ubuf__ float* pQ, uint32_t xyzStride, float c0, float c1, float c2, uint32_t srcStride)
{
    if (c0 != 0.0f) vaxpy(pX, pQ, c0, 1U, 1U, 1U, 8U, 8U);
    if (c1 != 0.0f) vaxpy(pX + xyzStride, pQ + srcStride, c1, 1U, 1U, 1U, 8U, 8U);
    if (c2 != 0.0f) vaxpy(pX + 2U * xyzStride, pQ + 2U * srcStride, c2, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void WrapMicroSubBox(
    __ubuf__ const float* pMeta, __ubuf__ float* pX, __ubuf__ float* pQ, __ubuf__ float* pQHi, __ubuf__ float* pQLo,
    uint32_t xyzStride, bool isOrtho, bool needQLo)
{
    __ubuf__ float* pQP = needQLo ? pQHi : pQ;
    if (isOrtho) {
        const DfPair s0 = DfSplit(pMeta[0]), s4 = DfSplit(pMeta[4]), s8 = DfSplit(pMeta[8]);
        WrapMicroAxpy3(pX, pQP, xyzStride, -s0.hi, -s4.hi, -s8.hi, xyzStride);
        if (needQLo) WrapMicroAxpy3(pX, pQLo, xyzStride, -s0.hi, -s4.hi, -s8.hi, xyzStride);
        if (s0.lo != 0.0f || s4.lo != 0.0f || s8.lo != 0.0f) {
            WrapMicroAxpy3(pX, pQP, xyzStride, -s0.lo, -s4.lo, -s8.lo, xyzStride);
            if (needQLo) WrapMicroAxpy3(pX, pQLo, xyzStride, -s0.lo, -s4.lo, -s8.lo, xyzStride);
        }
        return;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        const DfPair s0 = DfSplit(pMeta[r * 3U]), s1 = DfSplit(pMeta[r * 3U + 1U]), s2 = DfSplit(pMeta[r * 3U + 2U]);
        WrapMicroAxpy3(pX, pQP + r * xyzStride, xyzStride, -s0.hi, -s1.hi, -s2.hi, 0U);
        if (needQLo) WrapMicroAxpy3(pX, pQLo + r * xyzStride, xyzStride, -s0.hi, -s1.hi, -s2.hi, 0U);
        if (s0.lo != 0.0f || s1.lo != 0.0f || s2.lo != 0.0f) {
            WrapMicroAxpy3(pX, pQP + r * xyzStride, xyzStride, -s0.lo, -s1.lo, -s2.lo, 0U);
            if (needQLo) WrapMicroAxpy3(pX, pQLo + r * xyzStride, xyzStride, -s0.lo, -s1.lo, -s2.lo, 0U);
        }
    }
}

template <bool kIsTiny8>
__aicore__ inline void BuildMicroDiff(__ubuf__ uint8_t* pUB, uint32_t N)
{
    __ubuf__ float* pXYZF = UbAt<float>(pUB, OFF_KMUXYZ);
    __ubuf__ float* pQiF = UbAt<float>(pUB, OFF_KMUQI);
    __ubuf__ float* pDhiF = UbAt<float>(pUB, OFF_KMUDHI);
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (kIsTiny8) {
        (void)N;
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pQiF), reinterpret_cast<__ubuf__ uint32_t*>(pXYZF), 1U, 8U, 3U);
        pipe_barrier(PIPE_V);
        vsub(pDhiF, pQiF, pXYZF, 3U, 1U, 1U, 0U, 8U, 8U, 1U);
    } else {
        const uint8_t subReps = static_cast<uint8_t>(((N + 3U) >> 2U) << 2U);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pQiF), reinterpret_cast<__ubuf__ uint32_t*>(pXYZF), 1U, 8U, 6U);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vsub(pDhiF, pQiF, pXYZF, subReps, 1U, 0U, 1U, 2U, 1U, 0U);
        vsub(pDhiF + 256U, pQiF + 128U, pXYZF + 16U, subReps, 1U, 0U, 1U, 2U, 1U, 0U);
        vsub(pDhiF + 512U, pQiF + 256U, pXYZF + 32U, subReps, 1U, 0U, 1U, 2U, 1U, 0U);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
}

template <bool kIsTiny8>
__aicore__ inline void WrapSingleBatchVec(__ubuf__ uint8_t* pUB, uint32_t N, bool isOrtho, float maxFrac)
{
    constexpr uint32_t xyzStride = kIsTiny8 ? 8U : 16U;
    constexpr uint64_t laneMask = kIsTiny8 ? 0xFFULL : 0xFFFFULL;
    constexpr uint64_t mask3 = kIsTiny8 ? 0xFFFFFFULL : 0xFFFFFFFFFFFFULL;
    __ubuf__ float* pMeta = UbAt<float>(pUB, OFF_KMUBOXMETA);
    __ubuf__ float* pXYZF = UbAt<float>(pUB, OFF_KMUXYZ);
    __ubuf__ float* pF = UbAt<float>(pUB, OFF_KMUDLO);
    __ubuf__ float* pQ = UbAt<float>(pUB, OFF_KMUJLO);
    const bool vecSafe = (maxFrac < 4096.0f);
    const uint32_t nPasses = (maxFrac >= 65536.0f) ? 2U : 1U;
    pipe_barrier(PIPE_V);
    if (isOrtho && vecSafe && pMeta[0] == pMeta[4] && pMeta[0] == pMeta[8]) {
        const DfPair sb = DfSplit(pMeta[0]);
        float invF = pMeta[40], negHi = -sb.hi, negLo = -sb.lo;
        set_vector_mask(0ULL, mask3);
        vmuls(pF, pXYZF, invF, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vconv_f322f32r(pQ, pF, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vaxpy(pXYZF, pQ, negHi, 1U, 1U, 1U, 8U, 8U);
        if (sb.lo != 0.0f) { pipe_barrier(PIPE_V); vaxpy(pXYZF, pQ, negLo, 1U, 1U, 1U, 8U, 8U); }
        pipe_barrier(PIPE_V);
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t pass = 0U; pass < nPasses; ++pass) {
            set_vector_mask(0ULL, laneMask);
            WrapMicroCalcFrac(pMeta, pXYZF, pF, xyzStride, isOrtho);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, mask3);
            vconv_f322f32r(pQ, pF, 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
            const bool needQLo = (!vecSafe) && (pass == 0U);
            if (needQLo) WrapMicroSplitQ(pQ, pQ + 64U, pQ + 128U);
            set_vector_mask(0ULL, laneMask);
            WrapMicroSubBox(pMeta, pXYZF, pQ, pQ + 64U, pQ + 128U, xyzStride, isOrtho, needQLo);
        }
    }
    BuildMicroDiff<kIsTiny8>(pUB, N);
}

static __aicore__ __attribute__((noinline, minsize)) void StoreMicroUnalignedCold(
    __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __ubuf__ int32_t* pBase,
    uint32_t gmRowOff, uint32_t N, uint32_t K, uint32_t sReps)
{
    __ubuf__ float* pD32 = reinterpret_cast<__ubuf__ float*>(pBase) + (OFF_KMUD32 >> 2U);
    set_vector_mask(~0ULL, ~0ULL);
    float neg1F = -1.0f;
    vmuls(pD32, pD32, neg1F, static_cast<uint8_t>(sReps), 1U, 1U, 8U, 8U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint32_t copyK = (K < 32U) ? K : 32U;
    __ubuf__ int32_t* pSI = pBase + (OFF_KMUSORTEDI >> 2U), *pSD = pBase + (OFF_KMUD32 >> 2U);
    __ubuf__ int32_t* pOI = pBase + (OFF_KMUOUTIDX >> 2U), *pOD = pBase + (OFF_KMUOUTDIST >> 2U);
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0U; q < N; ++q) {
        const uint32_t rowGm = (gmRowOff + q) * K;
        copy_ubuf_to_gm_align_b32(pGmIdx + rowGm, pSI + q * 32U, 0, 1, copyK * 4U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(pGmDist + rowGm, pSD + q * 32U, 0, 1, copyK * 4U, 0, 0, 0, 0);
        if (K > 32U) {
            copy_ubuf_to_gm_align_b32(pGmIdx + rowGm + 32U, pOI, 0, 1, (K - 32U) * 4U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b32(pGmDist + rowGm + 32U, pOD, 0, 1, (K - 32U) * 4U, 0, 0, 0, 0);
        }
    }
}

template <bool kIsTiny8>
__aicore__ inline void MicroLeafWriteCounts(
    __ubuf__ uint8_t* pUB, GM_ADDR numAddr, uint32_t gmRowOff, uint32_t N, uint32_t K)
{
    __ubuf__ int32_t* pOutNumI = UbAt<int32_t>(pUB, OFF_KMUOUTNUM);
    if constexpr (kIsTiny8) {
        uint64_t m64 = UbAt<uint64_t>(pUB, OFF_KMUMASK)[0];
        #pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < N; ++q) {
            uint32_t cnt = static_cast<uint32_t>(bcnt1(m64 & 0xFFULL));
            pOutNumI[q] = static_cast<int32_t>((cnt > K) ? K : cnt);
            m64 >>= 8U;
        }
    } else {
        __ubuf__ const uint16_t* pMask16 = UbAt<uint16_t>(pUB, OFF_KMUMASK);
        #pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < N; ++q) {
            uint32_t cnt = static_cast<uint32_t>(bcnt1(static_cast<uint64_t>(pMask16[q])));
            pOutNumI[q] = static_cast<int32_t>((cnt > K) ? K : cnt);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    if ((N & 7U) == 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(numAddr) + gmRowOff),
                        reinterpret_cast<__ubuf__ void*>(pOutNumI), 0, 1, static_cast<uint16_t>(N >> 3U), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numAddr) + gmRowOff, pOutNumI, 0, 1, N * 4U, 0, 0, 0, 0);
    }
}

template <bool kIsTiny8>
__aicore__ inline bool MicroLeafEmitZeroIfEmpty(
    __ubuf__ uint8_t* pUB, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t N, uint32_t K, uint32_t gmRowOff)
{
    if (UbAt<uint64_t>(pUB, OFF_KMUMASK)[0] != 0ULL) return false;
    const uint32_t outCount = N * K;
    const uint8_t outReps8 = static_cast<uint8_t>(((outCount + 63U) & ~63U) >> 6U);
    float infF = __builtin_inff();
    vector_dup(UbAt<float>(pUB, OFF_KMUOUTDIST), infF, outReps8, 1U, 1U, 8U, 0U);
    vector_dup(UbAt<int32_t>(pUB, OFF_KMUOUTIDX), int32_t(-1), outReps8, 1U, 1U, 8U, 0U);
    vector_dup(UbAt<int32_t>(pUB, OFF_KMUOUTNUM), int32_t(0), 1U, 1U, 1U, 8U, 0U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint16_t outBlks = static_cast<uint16_t>(outCount >> 3U);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxAddr) + gmRowOff * K),
                    reinterpret_cast<__ubuf__ void*>(pUB + OFF_KMUOUTIDX), 0, 1, outBlks, 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distAddr) + gmRowOff * K),
                    reinterpret_cast<__ubuf__ void*>(pUB + OFF_KMUOUTDIST), 0, 1, outBlks, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numAddr) + gmRowOff, UbAt<int32_t>(pUB, OFF_KMUOUTNUM), 0, 1, N * 4U, 0, 0, 0, 0);
    return true;
}

template <bool kIsTiny8, bool kCheckZeroEarlyExit>
__aicore__ inline void MicroLeafSortAndEmit(
    __ubuf__ uint8_t* pUB, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t N, uint32_t K, uint32_t gmRowOff, float neg1F)
{
    constexpr uint32_t xyzStride = kIsTiny8 ? 8U : 16U;
    constexpr uint8_t rowStrideBlk = kIsTiny8 ? 1U : 2U;
    set_vector_mask(0ULL, (1ULL << N) - 1ULL);
    vmuls(UbAt<float>(pUB, OFF_KMUNEGD2), UbAt<float>(pUB, OFF_KMUD32), neg1F, static_cast<uint8_t>(N), 1U, 1U, 4U, rowStrideBlk);
    vadds(UbAt<int32_t>(pUB, OFF_KMUNEGIDX), UbAt<int32_t>(pUB, OFF_KMUMASKEDIDX), int32_t(0), static_cast<uint8_t>(N), 1U, 1U, 4U, rowStrideBlk);
    pipe_barrier(PIPE_V); set_vector_mask(~0ULL, ~0ULL);
    vbitsort(UbAt<float>(pUB, OFF_KMUPROPA), UbAt<float>(pUB, OFF_KMUNEGD2), UbAt<uint32_t>(pUB, OFF_KMUNEGIDX), static_cast<uint8_t>(N));
    pipe_barrier(PIPE_V);
    vreducev2(UbAt<uint32_t>(pUB, OFF_KMUD32), UbAt<uint32_t>(pUB, OFF_KMUPROPA), UbAt<uint32_t>(pUB, OFF_KMUPROPA), static_cast<uint8_t>(N), 1U, 1U, 8U, 0U);
    vreducev2(UbAt<uint32_t>(pUB, OFF_KMUSORTEDI), UbAt<uint32_t>(pUB, OFF_KMUPROPA), UbAt<uint32_t>(pUB, OFF_KMUPROPA), static_cast<uint8_t>(N), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    const bool kAln8 = ((K & 7U) == 0U);
    if (kAln8) {
        const uint8_t dstRS = static_cast<uint8_t>(K >> 3U);
        const uint64_t cMask = kIsTiny8 ? 0xFFULL : ((1ULL << ((K <= xyzStride) ? K : xyzStride)) - 1ULL);
        set_vector_mask(0ULL, cMask);
        vmuls(UbAt<float>(pUB, OFF_KMUOUTDIST), UbAt<float>(pUB, OFF_KMUD32), neg1F, static_cast<uint8_t>(N), 1U, 1U, dstRS, 4U);
        vadds(UbAt<int32_t>(pUB, OFF_KMUOUTIDX), UbAt<int32_t>(pUB, OFF_KMUSORTEDI), int32_t(0), static_cast<uint8_t>(N), 1U, 1U, dstRS, 4U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    if constexpr (!(kIsTiny8 && kCheckZeroEarlyExit)) wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    MicroLeafWriteCounts<kIsTiny8>(pUB, numAddr, gmRowOff, N, K);
    if (kAln8) {
        const uint16_t outBlks = static_cast<uint16_t>((N * K) >> 3U);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxAddr) + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUB + OFF_KMUOUTIDX), 0, 1, outBlks, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distAddr) + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUB + OFF_KMUOUTDIST), 0, 1, outBlks, 0, 0);
    } else {
        StoreMicroUnalignedCold(reinterpret_cast<__gm__ int32_t*>(idxAddr), reinterpret_cast<__gm__ int32_t*>(distAddr),
                                reinterpret_cast<__ubuf__ int32_t*>(pUB), gmRowOff, N, K, (N + 1U) >> 1U);
    }
}

template <bool kIsTiny8, bool kCheckZeroEarlyExit = false>
__aicore__ inline void FinishMicro1BatchLeaf(
    __ubuf__ uint8_t* pUB, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t N, uint32_t K, uint32_t gmRowOff, float rCut)
{
    constexpr uint32_t axSpan = kIsTiny8 ? 64U : 256U;
    const uint8_t vReps8 = static_cast<uint8_t>(kIsTiny8 ? 1U : ((N + 3U) >> 2U));
    vmul(UbAt<float>(pUB, OFF_KMUQI), UbAt<float>(pUB, OFF_KMUDHI), UbAt<float>(pUB, OFF_KMUDHI), vReps8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmla(UbAt<float>(pUB, OFF_KMUQI), UbAt<float>(pUB, OFF_KMUDHI) + axSpan, UbAt<float>(pUB, OFF_KMUDHI) + axSpan, vReps8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vmla(UbAt<float>(pUB, OFF_KMUQI), UbAt<float>(pUB, OFF_KMUDHI) + 2U * axSpan, UbAt<float>(pUB, OFF_KMUDHI) + 2U * axSpan, vReps8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    float rCutSqF = rCut * rCut, neg1F = -1.0f;
    vcmpvs_lt(UbAt<uint8_t>(pUB, OFF_KMUMASK), UbAt<float>(pUB, OFF_KMUQI), rCutSqF, vReps8, 1U, 1U, 8U, 8U);
    vsqrt(UbAt<float>(pUB, OFF_KMUD32), UbAt<float>(pUB, OFF_KMUQI), vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(UbAt<uint16_t>(pUB, OFF_KMUMASK), UbAt<uint16_t>(pUB, OFF_KMUMASK), UbAt<uint16_t>(pUB, OFF_KMUNOSELF), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2); pipe_barrier(PIPE_V);
    set_cmpmask(UbAt<float>(pUB, OFF_KMUCONST));
    vsel(UbAt<float>(pUB, OFF_KMUD32), UbAt<float>(pUB, OFF_KMUD32), UbAt<uint8_t>(pUB, OFF_KMUMASK), vReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(UbAt<float>(pUB, OFF_KMUCONST) + 8U);
    vsel(UbAt<float>(pUB, OFF_KMUMASKEDIDX), UbAt<float>(pUB, OFF_KMUSEQSMALL), UbAt<uint8_t>(pUB, OFF_KMUMASK), vReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    if constexpr (kIsTiny8 && kCheckZeroEarlyExit) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        if (__builtin_expect(MicroLeafEmitZeroIfEmpty<kIsTiny8>(pUB, idxAddr, distAddr, numAddr, N, K, gmRowOff), 0)) return;
    }
    pipe_barrier(PIPE_V);
    MicroLeafSortAndEmit<kIsTiny8, kCheckZeroEarlyExit>(pUB, idxAddr, distAddr, numAddr, N, K, gmRowOff, neg1F);
}

template <bool kIsTiny8>
__aicore__ inline void MicroColdInitUb(__ubuf__ uint8_t* pUB, uint32_t N, uint32_t K)
{
    constexpr float kPosInf = __builtin_inff();
    constexpr uint32_t xyzStride = kIsTiny8 ? 8U : 16U;
    constexpr uint8_t rowStrideBlk = kIsTiny8 ? 1U : 2U;
    const uint32_t vReps = kIsTiny8 ? 1U : ((N + 3U) >> 2U);
    const uint8_t sReps8 = static_cast<uint8_t>((N + 1U) >> 1U);
    const uint8_t outReps8 = static_cast<uint8_t>(((N * K + 63U) & ~63U) >> 6U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    float negInfF = -kPosInf, infF = kPosInf;
    vector_dup(UbAt<float>(pUB, OFF_KMUNEGD2), negInfF, sReps8, 1U, 1U, 8U, 0U);
    vector_dup(UbAt<int32_t>(pUB, OFF_KMUNEGIDX), int32_t(-1), sReps8, 1U, 1U, 8U, 0U);
    if (K > xyzStride) {
        vector_dup(UbAt<float>(pUB, OFF_KMUOUTDIST), infF, outReps8, 1U, 1U, 8U, 0U);
        vector_dup(UbAt<int32_t>(pUB, OFF_KMUOUTIDX), int32_t(-1), outReps8, 1U, 1U, 8U, 0U);
    }
    __ubuf__ uint64_t* pConst64 = UbAt<uint64_t>(pUB, OFF_KMUCONST);
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 4U; ++i) { pConst64[i] = 0x7F8000007F800000ULL; pConst64[4U + i] = 0xFFFFFFFFFFFFFFFFULL; }
    __ubuf__ uint32_t* pPosOffU = UbAt<uint32_t>(pUB, OFF_KMUPOSOFF), *pSeqU = UbAt<uint32_t>(pUB, OFF_KMUSEQSMALL);
    #pragma clang loop unroll(disable)
    for (uint32_t a = 0U; a < xyzStride; ++a) { pPosOffU[a] = (a < N) ? (a * 12U) : 0U; pSeqU[a] = a; }
    const uint32_t validCols = (1U << N) - 1U;
    __ubuf__ uint64_t* pNoSelf64 = UbAt<uint64_t>(pUB, OFF_KMUNOSELF);
    if constexpr (kIsTiny8) {
        pNoSelf64[0] = ((static_cast<uint64_t>(validCols) * 0x0101010101010101ULL) & ~0x8040201008040201ULL)
                     & ((N < 8U) ? ((1ULL << (N << 3U)) - 1ULL) : ~0ULL);
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < vReps; ++r) {
            const uint32_t rb = r << 2U;
            pNoSelf64[r] = static_cast<uint64_t>((rb < N) ? (validCols & ~(1U << rb)) : 0U)
                         | (static_cast<uint64_t>((rb + 1U < N) ? (validCols & ~(2U << rb)) : 0U) << 16U)
                         | (static_cast<uint64_t>((rb + 2U < N) ? (validCols & ~(4U << rb)) : 0U) << 32U)
                         | (static_cast<uint64_t>((rb + 3U < N) ? (validCols & ~(8U << rb)) : 0U) << 48U);
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    set_vector_mask(0ULL, (1ULL << xyzStride) - 1ULL);
    vadds(UbAt<int32_t>(pUB, OFF_KMUPOSOFF) + xyzStride, UbAt<int32_t>(pUB, OFF_KMUPOSOFF), int32_t(4), 1U, 1U, 1U, 8U, 8U);
    vadds(UbAt<int32_t>(pUB, OFF_KMUPOSOFF) + 2U * xyzStride, UbAt<int32_t>(pUB, OFF_KMUPOSOFF), int32_t(8), 1U, 1U, 1U, 8U, 8U);
    if (N > 1U) vadds(UbAt<int32_t>(pUB, OFF_KMUSEQSMALL) + xyzStride, UbAt<int32_t>(pUB, OFF_KMUSEQSMALL), int32_t(0), static_cast<uint8_t>(N - 1U), 1U, 1U, rowStrideBlk, 0U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void MicroColdApplyMic(
    __ubuf__ float* pMeta, __ubuf__ float* pDhiF, __ubuf__ float* pDloF, __ubuf__ float* pJloF,
    uint32_t axSpan, uint8_t vReps8, uint8_t reps3, bool isOrtho)
{
    if (isOrtho) {
        float i0F = pMeta[40], i4F = pMeta[44], i8F = pMeta[48], nb0 = -pMeta[0], nb4 = -pMeta[4], nb8 = -pMeta[8];
        vmuls(pDloF, pDhiF, i0F, vReps8, 1U, 1U, 8U, 8U);
        vmuls(pDloF + axSpan, pDhiF + axSpan, i4F, vReps8, 1U, 1U, 8U, 8U);
        vmuls(pDloF + 2U * axSpan, pDhiF + 2U * axSpan, i8F, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vconv_f322f32r(pJloF, pDloF, reps3, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vaxpy(pDhiF, pJloF, nb0, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(pDhiF + axSpan, pJloF + axSpan, nb4, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(pDhiF + 2U * axSpan, pJloF + 2U * axSpan, nb8, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        return;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        float m0 = pMeta[40U + r * 3U], m1 = pMeta[40U + r * 3U + 1U], m2 = pMeta[40U + r * 3U + 2U];
        if (r == 0U) {
            vmuls(pDloF, pDhiF, m0, vReps8, 1U, 1U, 8U, 8U);
            vmuls(pDloF + axSpan, pDhiF, m1, vReps8, 1U, 1U, 8U, 8U);
            vmuls(pDloF + 2U * axSpan, pDhiF, m2, vReps8, 1U, 1U, 8U, 8U);
        } else {
            if (m0 != 0.0f) vaxpy(pDloF, pDhiF + r * axSpan, m0, vReps8, 1U, 1U, 8U, 8U);
            if (m1 != 0.0f) vaxpy(pDloF + axSpan, pDhiF + r * axSpan, m1, vReps8, 1U, 1U, 8U, 8U);
            if (m2 != 0.0f) vaxpy(pDloF + 2U * axSpan, pDhiF + r * axSpan, m2, vReps8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
    vconv_f322f32r(pJloF, pDloF, reps3, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        float a0 = -pMeta[r * 3U], a1 = -pMeta[r * 3U + 1U], a2 = -pMeta[r * 3U + 2U];
        if (a0 != 0.0f) vaxpy(pDhiF, pJloF + r * axSpan, a0, vReps8, 1U, 1U, 8U, 8U);
        if (a1 != 0.0f) vaxpy(pDhiF + axSpan, pJloF + r * axSpan, a1, vReps8, 1U, 1U, 8U, 8U);
        if (a2 != 0.0f) vaxpy(pDhiF + 2U * axSpan, pJloF + r * axSpan, a2, vReps8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

template <bool kIsTiny8>
static __aicore__ __attribute__((noinline, minsize)) void RunMicroCold(
    GM_ADDR posAddr, GM_ADDR boxAddr, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t B, uint64_t packedNKBlk, float rCut)
{
    pipe_barrier(PIPE_ALL);
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t blkNum = static_cast<uint32_t>(packedNKBlk >> 32U);
    const uint32_t safeBlk = (blkNum > 0U) ? blkNum : 1U;
    const uint32_t packedNK = static_cast<uint32_t>(packedNKBlk & 0xFFFFFFFFULL);
    const uint32_t bSpan = (B + safeBlk - 1U) / safeBlk;
    const uint32_t bStart = blkIdx * bSpan;
    if (bStart >= B) return;
    const uint32_t bEnd = ((bStart + bSpan) < B) ? (bStart + bSpan) : B;
    const uint32_t N = packedNK >> 16U, K = packedNK & 0xFFFFU;
    constexpr uint32_t axSpan = kIsTiny8 ? 64U : 256U;
    constexpr uint64_t gatherMask = kIsTiny8 ? 0xFFFFFFULL : 0xFFFFFFFFFFFFULL;
    const uint8_t vReps8 = static_cast<uint8_t>(kIsTiny8 ? 1U : ((N + 3U) >> 2U));
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    const uint32_t posBaseByte = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pUB + OFF_KMUPOSCHUNK));
    MicroColdInitUb<kIsTiny8>(pUB, N, K);
    __ubuf__ float* pMeta = UbAt<float>(pUB, OFF_KMUBOXMETA);
    #pragma clang loop unroll(disable)
    for (uint32_t bCur = bStart; bCur < bEnd; ++bCur) {
        copy_gm_to_ubuf_align_b32(pMeta, reinterpret_cast<__gm__ float*>(boxAddr) + bCur * 9U, 0, 1, 36U, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(UbAt<float>(pUB, OFF_KMUPOSCHUNK), reinterpret_cast<__gm__ float*>(posAddr) + bCur * N * 3U, 0, 1, N * 12U, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0ULL, gatherMask);
        vgather(UbAt<uint32_t>(pUB, OFF_KMUXYZ), UbAt<uint32_t>(pUB, OFF_KMUPOSOFF), posBaseByte, 8U, 1U); pipe_barrier(PIPE_V);
        vabs(UbAt<float>(pUB, OFF_KMUDLO), UbAt<float>(pUB, OFF_KMUXYZ), 1U, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        vcmax(pMeta + 56U, UbAt<float>(pUB, OFF_KMUDLO), 1U, 1U, 1U, 8U, Order_t::VALUE_INDEX);
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        BuildMicroDiff<kIsTiny8>(pUB, N);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
        const bool isOrtho = ComputeBoxInvToMeta(pMeta, pMeta);
        const float maxFrac = pMeta[56] * pMeta[49];
        if (maxFrac >= 16.0f) WrapSingleBatchVec<kIsTiny8>(pUB, N, isOrtho, maxFrac);
        else { pipe_barrier(PIPE_V); set_vector_mask(~0ULL, ~0ULL); }
        MicroColdApplyMic(pMeta, UbAt<float>(pUB, OFF_KMUDHI), UbAt<float>(pUB, OFF_KMUDLO), UbAt<float>(pUB, OFF_KMUJLO),
                          axSpan, vReps8, static_cast<uint8_t>((axSpan >> 6U) * 3U), isOrtho);
        FinishMicro1BatchLeaf<kIsTiny8, true>(pUB, idxAddr, distAddr, numAddr, N, K, bCur * N, rCut);
        if ((bCur + 1U) < bEnd) pipe_barrier(PIPE_ALL);
    }
}

} // namespace NsMicro
} // namespace NsNeighborListPbc

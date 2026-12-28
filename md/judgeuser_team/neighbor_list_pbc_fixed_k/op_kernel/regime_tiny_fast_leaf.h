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

namespace NsTinyFast {

template <bool kIsTiny8, int kDualMode, bool kUseDiagInf>
static __aicore__ inline void LeafDistSq(uint32_t axSpan, uint8_t vReps8)
{
    if constexpr (kIsTiny8) {
        vmul(UbAt<float>(OFF_DLO), UbAt<float>(OFF_DHI), UbAt<float>(OFF_DHI), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else if constexpr (kDualMode == 1) {
        vmul(UbAt<float>(OFF_DLO), UbAt<float>(OFF_DHI), UbAt<float>(OFF_DHI), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vmul(UbAt<float>(OFF_DLO), UbAt<float>(OFF_DHI), UbAt<float>(OFF_DHI), vReps8, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbAt<float>(OFF_DLO) + axSpan, UbAt<float>(OFF_DHI) + axSpan, UbAt<float>(OFF_DHI) + axSpan, vReps8, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbAt<float>(OFF_DLO) + 2U * axSpan, UbAt<float>(OFF_DHI) + 2U * axSpan, UbAt<float>(OFF_DHI) + 2U * axSpan, vReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    vadd(UbAt<float>(OFF_DLO), UbAt<float>(OFF_DLO), UbAt<float>(OFF_DLO) + axSpan, vReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (kUseDiagInf) {
        vadd(UbAt<float>(OFF_DLO) + 2U * axSpan, UbAt<float>(OFF_DLO) + 2U * axSpan, UbAt<float>(OFF_DIAGINF), vReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    vadd(UbAt<float>(OFF_QI), UbAt<float>(OFF_DLO), UbAt<float>(OFF_DLO) + 2U * axSpan, vReps8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void LeafEmitK1(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t gmRowOff, uint32_t rCnt, float rCutSqF)
{
    set_vector_mask(0ULL, 0xFFULL);
    vcmin(UbAt<float>(OFF_PROPA), UbAt<float>(OFF_QI), static_cast<uint8_t>(rCnt), 1U, 1U, 1U, Order_t::VALUE_INDEX);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vreducev2(UbAt<uint32_t>(OFF_D32), UbAt<uint32_t>(OFF_PROPA), UbAt<uint32_t>(OFF_PROPA), 1U, 1U, 1U, 8U, 0U);
    vreducev2(UbAt<uint32_t>(OFF_ROWIDX), UbAt<uint32_t>(OFF_PROPA), UbAt<uint32_t>(OFF_PROPA), 1U, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    vcmpvs_lt(UbAt<uint8_t>(OFF_MASK), UbAt<float>(OFF_D32), rCutSqF, 1U, 1U, 1U, 8U, 8U);
    vsqrt(UbAt<float>(OFF_D32), UbAt<float>(OFF_D32), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbAt<float>(OFF_MASK));
    vsel(UbAt<float>(OFF_OUTDIST), UbAt<float>(OFF_D32), UbAt<float>(OFF_CONST), 1U, 1U, 1U, 1U, 8U, 8U, 8U, 0U);
    vsel(UbAt<float>(OFF_OUTIDX), UbAt<float>(OFF_ROWIDX), UbAt<float>(OFF_CONST) + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U, 0U);
    vsel(UbAt<float>(OFF_OUTNUM), UbAt<float>(OFF_CONST) + 128U, UbAt<float>(OFF_ZERO), 1U, 1U, 1U, 1U, 8U, 8U, 8U, 0U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(idxAddr) + gmRowOff, UbAt<int32_t>(OFF_OUTIDX), 0, 1, rCnt * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(distAddr) + gmRowOff, UbAt<int32_t>(OFF_OUTDIST), 0, 1, rCnt * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numAddr) + gmRowOff, UbAt<int32_t>(OFF_OUTNUM), 0, 1, rCnt * 4U, 0, 0, 0, 0);
}

static __aicore__ inline void LeafSortTiny8(uint8_t nRep, uint16_t dstRS)
{
    set_cmpmask(UbAt<float>(OFF_MASK));
    vsel(UbAt<float>(OFF_NEGD2), UbAt<float>(OFF_D32), UbAt<float>(OFF_CONST) + 128U, 1U, 4U, 1U, 1U, 8U, 8U, 8U, 0U);
    vsel(UbAt<float>(OFF_NEGIDX), UbAt<float>(OFF_SEQSMALL), UbAt<float>(OFF_CONST) + 64U, 1U, 4U, 1U, 1U, 8U, 8U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vbitsort(UbAt<float>(OFF_PROPA), UbAt<float>(OFF_NEGD2), UbAt<uint32_t>(OFF_NEGIDX), nRep);
    pipe_barrier(PIPE_V);
    vreducev2(UbAt<uint32_t>(OFF_D32), UbAt<uint32_t>(OFF_PROPA), UbAt<uint32_t>(OFF_PROPA), nRep, 1U, 1U, 8U, 0U);
    vreducev2(UbAt<uint32_t>(OFF_SORTEDI), UbAt<uint32_t>(OFF_PROPA), UbAt<uint32_t>(OFF_PROPA), nRep, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vadds(UbAt<int32_t>(OFF_OUTIDX), UbAt<int32_t>(OFF_SORTEDI), int32_t(0), 1U, dstRS, 4U, 8U, 8U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    vabs(UbAt<float>(OFF_OUTDIST), UbAt<float>(OFF_D32), 1U, dstRS, 4U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsqrt(UbAt<float>(OFF_OUTDIST), UbAt<float>(OFF_OUTDIST), 1U, dstRS, dstRS, 8U, 8U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

template <int kDualMode, bool kKnownK8>
static __aicore__ inline void LeafSortMicro16(uint8_t vReps8, uint8_t nRep, uint16_t dstRS, uint32_t K, float neg1F)
{
    set_cmpmask(UbAt<float>(OFF_CONST));
    vsel(UbAt<float>(OFF_D32), UbAt<float>(OFF_D32), UbAt<uint8_t>(OFF_MASK), vReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(UbAt<float>(OFF_CONST) + 64U);
    vsel(UbAt<float>(OFF_MASKEDIDX), UbAt<float>(OFF_SEQSMALL), UbAt<uint8_t>(OFF_MASK), vReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vmuls(UbAt<float>(OFF_NEGD2), UbAt<float>(OFF_D32), neg1F, nRep, 1U, 1U, 4U, 2U);
    vadds(UbAt<int32_t>(OFF_NEGIDX), UbAt<int32_t>(OFF_MASKEDIDX), int32_t(0), nRep, 1U, 1U, 4U, 2U);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vbitsort(UbAt<float>(OFF_PROPA), UbAt<float>(OFF_NEGD2), UbAt<uint32_t>(OFF_NEGIDX), nRep);
    pipe_barrier(PIPE_V);
    vreducev2(UbAt<uint32_t>(OFF_D32), UbAt<uint32_t>(OFF_PROPA), UbAt<uint32_t>(OFF_PROPA), nRep, 1U, 1U, 8U, 0U);
    vreducev2(UbAt<uint32_t>(OFF_SORTEDI), UbAt<uint32_t>(OFF_PROPA), UbAt<uint32_t>(OFF_PROPA), nRep, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    if constexpr (kDualMode == 1 && kKnownK8) {
        set_vector_mask(~0ULL, ~0ULL);
        vabs(UbAt<float>(OFF_OUTDIST), UbAt<float>(OFF_D32), 1U, 1U, 4U, 8U, 8U);
        vadds(UbAt<int32_t>(OFF_OUTIDX), UbAt<int32_t>(OFF_SORTEDI), int32_t(0), 1U, 1U, 4U, 8U, 8U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        set_vector_mask(0ULL, kKnownK8 ? 0xFFULL : ((1ULL << ((K <= 16U) ? K : 16U)) - 1ULL));
        vabs(UbAt<float>(OFF_OUTDIST), UbAt<float>(OFF_D32), nRep, 1U, 1U, static_cast<uint8_t>(dstRS), 4U);
        vadds(UbAt<int32_t>(OFF_OUTIDX), UbAt<int32_t>(OFF_SORTEDI), int32_t(0), nRep, 1U, 1U, static_cast<uint8_t>(dstRS), 4U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

template <bool kIsTiny8>
static __aicore__ inline void LeafWriteNumAndOut(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t gmRowOff, uint32_t rCnt, uint32_t K)
{
    __ubuf__ int32_t* pOutNumI = UbAt<int32_t>(OFF_OUTNUM);
    if constexpr (kIsTiny8) {
        uint64_t m64 = UbAt<uint64_t>(OFF_MASK)[0];
        #pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < rCnt; ++q) { pOutNumI[q] = static_cast<int32_t>(bcnt1(m64 & 0xFFULL)); m64 >>= 8U; }
    } else {
        __ubuf__ const uint16_t* pMask16 = UbAt<uint16_t>(OFF_MASK);
        #pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < rCnt; ++q) {
            uint32_t c0 = static_cast<uint32_t>(bcnt1(static_cast<uint64_t>(pMask16[q])));
            pOutNumI[q] = static_cast<int32_t>((c0 > K) ? K : c0);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numAddr) + gmRowOff, pOutNumI, 0, 1, rCnt * 4U, 0, 0, 0, 0);
    const uint16_t outBlks = static_cast<uint16_t>((rCnt * K) >> 3U);
    if constexpr (kIsTiny8) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxAddr) + gmRowOff * K), UbAt<void>(OFF_OUTIDX), 0, 1, outBlks, 0, 0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distAddr) + gmRowOff * K), UbAt<void>(OFF_OUTDIST), 0, 1, outBlks, 0, 0);
    } else {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxAddr) + gmRowOff * K), UbAt<void>(OFF_OUTIDX), 0, 1, outBlks, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distAddr) + gmRowOff * K), UbAt<void>(OFF_OUTDIST), 0, 1, outBlks, 0, 0);
    }
}

static __aicore__ inline bool LeafTiny8EarlyZeroExit(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t gmRowOff, uint32_t rCnt, uint32_t K)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if (__builtin_expect(UbAt<uint64_t>(OFF_MASK)[0] != 0ULL, 1)) return false;
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint16_t outBlks = static_cast<uint16_t>((rCnt * K) >> 3U);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxAddr) + gmRowOff * K), UbAt<void>(OFF_OUTIDX), 0, 1, outBlks, 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distAddr) + gmRowOff * K), UbAt<void>(OFF_OUTDIST), 0, 1, outBlks, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numAddr) + gmRowOff, UbAt<int32_t>(OFF_OUTNUM), 0, 1, rCnt * 4U, 0, 0, 0, 0);
    return true;
}

template <bool kIsTiny8, int kDualMode>
static __aicore__ inline uint32_t LeafAxSpan(bool isDualRt)
{
    if constexpr (kIsTiny8) return 64U;
    if constexpr (kDualMode == 1) return 128U;
    if constexpr (kDualMode == 0) return 256U;
    return isDualRt ? 128U : 256U;
}

template <bool kIsTiny8, int kDualMode, bool kUseDiagInf, bool kKnownK8>
static __aicore__ inline void LeafPrepareSort(uint8_t vReps8, uint32_t rCnt, uint32_t K, float neg1F)
{
    if constexpr (kIsTiny8) vmuls(UbAt<float>(OFF_D32), UbAt<float>(OFF_QI), neg1F, 1U, 1U, 1U, 8U, 8U);
    else vsqrt(UbAt<float>(OFF_D32), UbAt<float>(OFF_QI), vReps8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if constexpr (!kUseDiagInf) {
        vand(UbAt<uint16_t>(OFF_MASK), UbAt<uint16_t>(OFF_MASK), UbAt<uint16_t>(OFF_NOSELF), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2); pipe_barrier(PIPE_V);
    }
    const uint16_t dstRS = kKnownK8 ? uint16_t(1U) : static_cast<uint16_t>(K >> 3U);
    if constexpr (kIsTiny8) LeafSortTiny8(static_cast<uint8_t>(rCnt), dstRS);
    else LeafSortMicro16<kDualMode, kKnownK8>(vReps8, static_cast<uint8_t>(rCnt), dstRS, K, neg1F);
}

template <bool kIsTiny8, bool kIsK1, bool kCheckZeroEarlyExit, int kDualMode = 0, bool kKnownK8 = false>
static __aicore__ inline void FinishLeafRows(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t packedNK,
    float rCut, uint32_t bCur, uint32_t rStart, uint32_t rCnt, bool isDualRt = false)
{
    const uint32_t gmRowOff = bCur * (packedNK >> 16U) + rStart;
    const uint32_t axSpan = LeafAxSpan<kIsTiny8, kDualMode>(isDualRt);
    const uint8_t vReps8 = kIsTiny8 ? uint8_t(1U) : ((kDualMode == 1) ? uint8_t(2U) : static_cast<uint8_t>((rCnt + 3U) >> 2U));
    constexpr bool kUseDiagInf = kIsK1 || kIsTiny8 || (kDualMode == 0);
    LeafDistSq<kIsTiny8, kDualMode, kUseDiagInf>(axSpan, vReps8);
    float rCutSqF = rCut * rCut, neg1F = -1.0f;
    if constexpr (kIsK1) { LeafEmitK1(idxAddr, distAddr, numAddr, gmRowOff, rCnt, rCutSqF); return; }
    const uint32_t K = kKnownK8 ? 8U : (packedNK & 0xFFFFU);
    vcmpvs_lt(UbAt<uint8_t>(OFF_MASK), UbAt<float>(OFF_QI), rCutSqF, vReps8, 1U, 1U, 8U, 8U);
    if constexpr (kUseDiagInf) set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    if constexpr (kIsTiny8 && kCheckZeroEarlyExit) {
        if (__builtin_expect(LeafTiny8EarlyZeroExit(idxAddr, distAddr, numAddr, gmRowOff, rCnt, K), 0)) return;
    }
    LeafPrepareSort<kIsTiny8, kDualMode, kUseDiagInf, kKnownK8>(vReps8, rCnt, K, neg1F);
    if constexpr (!(kIsTiny8 && kCheckZeroEarlyExit)) wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    LeafWriteNumAndOut<kIsTiny8>(idxAddr, distAddr, numAddr, gmRowOff, rCnt, K);
}

static __aicore__ __attribute__((noinline, minsize)) void PrepareColdDiff(uint32_t rStart, uint32_t rCnt, bool isTiny8, bool isDualRt)
{
    const uint32_t axSpan = isTiny8 ? 64U : (isDualRt ? 128U : 256U);
    const uint8_t vReps8 = static_cast<uint8_t>(isTiny8 ? 1U : ((rCnt + 3U) >> 2U));
    __ubuf__ float* pMeta = UbAt<float>(OFF_BOXMETA);
    const bool isOrtho = ComputeBoxInvToMeta(pMeta, pMeta);
    const float maxFrac = pMeta[56] * pMeta[49];
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    if (maxFrac >= 16.0f) WrapSingleBatchVec<false, true, false, true>(rStart, rCnt, isOrtho, maxFrac, isDualRt, isTiny8);
    if (isOrtho) {
        __ubuf__ float* pDhiF = UbAt<float>(OFF_DHI), *pDloF = UbAt<float>(OFF_DLO), *pJloF = UbAt<float>(OFF_JLO);
        float i0F = pMeta[40], i4F = pMeta[44], i8F = pMeta[48], nb0 = -pMeta[0], nb4 = -pMeta[4], nb8 = -pMeta[8];
        vmuls(pDloF, pDhiF, i0F, vReps8, 1U, 1U, 8U, 8U);
        vmuls(pDloF + axSpan, pDhiF + axSpan, i4F, vReps8, 1U, 1U, 8U, 8U);
        vmuls(pDloF + 2U * axSpan, pDhiF + 2U * axSpan, i8F, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        if (isTiny8) vconv_f322f32r(pJloF, pDloF, 3U, 1U, 1U, 8U, 8U);
        else {
            vconv_f322f32r(pJloF, pDloF, vReps8, 1U, 1U, 8U, 8U);
            vconv_f322f32r(pJloF + axSpan, pDloF + axSpan, vReps8, 1U, 1U, 8U, 8U);
            vconv_f322f32r(pJloF + 2U * axSpan, pDloF + 2U * axSpan, vReps8, 1U, 1U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vaxpy(pDhiF, pJloF, nb0, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(pDhiF + axSpan, pJloF + axSpan, nb4, vReps8, 1U, 1U, 8U, 8U);
        vaxpy(pDhiF + 2U * axSpan, pJloF + 2U * axSpan, nb8, vReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    } else {
        ApplyTriMic<false, true>(vReps8, isDualRt, isTiny8);
    }
}

template <bool kIsTiny8, bool kIsK1>
static __aicore__ __attribute__((noinline, minsize)) void RunColdPathAndFinish(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t packedNK, float rCut, uint32_t packedSlice)
{
    const uint32_t rStart = packedSlice & 0xFFU, rCnt = (packedSlice >> 8U) & 0xFFU;
    const uint32_t bCur = (packedSlice >> 16U) & 0xFFU;
    const bool isDual = ((packedSlice >> 24U) != 0U);
    PrepareColdDiff(rStart, rCnt, kIsTiny8, isDual);
    FinishLeafRows<kIsTiny8, kIsK1, false, 2>(idxAddr, distAddr, numAddr, packedNK, rCut, bCur, rStart, rCnt, isDual);
}

static __aicore__ inline uint32_t PackSlice(uint32_t bCur, uint32_t rStart, uint32_t rCnt, bool isDual)
{
    return (rStart & 0xFFU) | ((rCnt & 0xFFU) << 8U) | ((bCur & 0xFFU) << 16U) | (isDual ? (1U << 24U) : 0U);
}

} // namespace NsTinyFast

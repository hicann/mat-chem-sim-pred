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
// Included inside namespace NsNeighborListPbc::NsDirect

static __aicore__ __attribute__((noinline)) void StoreEmptyTileDirect(
    __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __gm__ int32_t* pGmNum,
    uint32_t gmRowOff, uint32_t curTi, uint32_t K, bool waitAfter)
{
    constexpr float kPosInf = __builtin_inff();
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    const uint32_t safeK = (K > 0U) ? K : 1U;
    const uint32_t maxRows = (K > 0U && kVecTileMax >= K) ? (kVecTileMax / safeK) : 1U;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(DUbAt<int32_t>(pUB, kOffCurCnt), int32_t(0), 1U, 1U, 1U, 8U, 0U);
    uint32_t doneR = 0U;
    #pragma clang loop unroll(disable)
    while (doneR < curTi) {
        const uint32_t chunkR = ((curTi - doneR) < maxRows) ? (curTi - doneR) : maxRows;
        const uint32_t outCount = chunkR * K;
        const uint32_t outReps = ((outCount + 63U) & ~63U) >> 6U;
        float posInfF = kPosInf;
        vector_dup(DUbAt<float>(pUB, kOffPackDist), posInfF, static_cast<uint8_t>(outReps), 1U, 1U, 8U, 0U);
        vector_dup(DUbAt<int32_t>(pUB, kOffPackIdx), int32_t(-1), static_cast<uint8_t>(outReps), 1U, 1U, 8U, 0U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(pGmIdx + (gmRowOff + doneR) * K, DUbAt<int32_t>(pUB, kOffPackIdx), 0, 1, outCount * 4U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(pGmDist + (gmRowOff + doneR) * K, DUbAt<int32_t>(pUB, kOffPackDist), 0, 1, outCount * 4U, 0, 0, 0, 0);
        doneR += chunkR;
        if (doneR < curTi) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
    }
    copy_ubuf_to_gm_align_b32(pGmNum + gmRowOff, DUbAt<int32_t>(pUB, kOffCurCnt), 0, 1, curTi * 4U, 0, 0, 0, 0);
    if (waitAfter) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
}

static __aicore__ inline void StoreFallbackAligned(
    __ubuf__ uint8_t* pUB, __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __gm__ int32_t* pGmNum,
    uint32_t gmRowOff, uint32_t curTi, uint32_t K, uint32_t effStride)
{
    constexpr float kPosInf = __builtin_inff();
    const uint32_t outCount = curTi * K;
    const uint32_t outReps = (outCount + 63U) >> 6U;
    set_vector_mask(~0ULL, ~0ULL);
    float posInfF = kPosInf;
    vector_dup(DUbAt<float>(pUB, kOffPackDist), posInfF, static_cast<uint8_t>(outReps), 1U, 1U, 8U, 0U);
    vector_dup(DUbAt<int32_t>(pUB, kOffPackIdx), int32_t(-1), static_cast<uint8_t>(outReps), 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);
    const uint16_t blkLen = static_cast<uint16_t>(effStride >> 3U);
    const uint16_t dstGap = static_cast<uint16_t>((K - effStride) >> 3U);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pUB + kOffPackIdx),
                      reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedI), 0, static_cast<uint16_t>(curTi), blkLen, 0, dstGap);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pUB + kOffPackDist),
                      reinterpret_cast<__ubuf__ void*>(pUB + kOffSortedD), 0, static_cast<uint16_t>(curTi), blkLen, 0, dstGap);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmIdx + gmRowOff * K),
                    reinterpret_cast<__ubuf__ void*>(pUB + kOffPackIdx), 0, 1, static_cast<uint16_t>(outCount >> 3U), 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmDist + gmRowOff * K),
                    reinterpret_cast<__ubuf__ void*>(pUB + kOffPackDist), 0, 1, static_cast<uint16_t>(outCount >> 3U), 0, 0);
    copy_ubuf_to_gm_align_b32(pGmNum + gmRowOff, DUbAt<int32_t>(pUB, kOffCurCnt), 0, 1, curTi * 4U, 0, 0, 0, 0);
}

static __aicore__ inline void StoreFallbackUnaligned(
    __ubuf__ uint8_t* pUB, __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __gm__ int32_t* pGmNum,
    uint32_t gmRowOff, uint32_t curTi, uint32_t K, uint32_t effStride)
{
    constexpr float kPosInf = __builtin_inff();
    if (K > effStride) {
        set_vector_mask(~0ULL, ~0ULL);
        float posInfF = kPosInf;
        vector_dup(DUbAt<float>(pUB, kOffPackDist), posInfF, 4U, 1U, 1U, 8U, 0U);
        vector_dup(DUbAt<int32_t>(pUB, kOffPackIdx), int32_t(-1), 4U, 1U, 1U, 8U, 0U);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint32_t copyK = (K < effStride) ? K : effStride;
    __ubuf__ int32_t* pSI = DUbAt<int32_t>(pUB, kOffSortedI);
    __ubuf__ int32_t* pSD = DUbAt<int32_t>(pUB, kOffSortedD);
    __ubuf__ int32_t* pPI = DUbAt<int32_t>(pUB, kOffPackIdx);
    __ubuf__ int32_t* pPD = DUbAt<int32_t>(pUB, kOffPackDist);
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < curTi; ++t) {
        const uint32_t rowGm = (gmRowOff + t) * K;
        copy_ubuf_to_gm_align_b32(pGmIdx + rowGm, pSI + t * effStride, 0, 1, copyK * 4U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(pGmDist + rowGm, pSD + t * effStride, 0, 1, copyK * 4U, 0, 0, 0, 0);
        if (K <= effStride) continue;
        uint32_t remK = K - effStride, offK = effStride;
        #pragma clang loop unroll(disable)
        while (remK > 0U) {
            const uint32_t ch = (remK < 256U) ? remK : 256U;
            copy_ubuf_to_gm_align_b32(pGmIdx + rowGm + offK, pPI, 0, 1, ch * 4U, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b32(pGmDist + rowGm + offK, pPD, 0, 1, ch * 4U, 0, 0, 0, 0);
            offK += ch; remK -= ch;
        }
    }
    copy_ubuf_to_gm_align_b32(pGmNum + gmRowOff, DUbAt<int32_t>(pUB, kOffCurCnt), 0, 1, curTi * 4U, 0, 0, 0, 0);
}

static __aicore__ __attribute__((noinline)) void StoreFallbackDirectCold(
    __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __gm__ int32_t* pGmNum,
    uint32_t gmRowOff, uint32_t curTi, uint32_t K, uint32_t effStride)
{
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    if (((K & 7U) == 0U) && (K > effStride) && (curTi * K <= kVecTileMax)) {
        StoreFallbackAligned(pUB, pGmIdx, pGmDist, pGmNum, gmRowOff, curTi, K, effStride);
    } else {
        StoreFallbackUnaligned(pUB, pGmIdx, pGmDist, pGmNum, gmRowOff, curTi, K, effStride);
    }
}

static __aicore__ inline bool AccumGuardAxis(
    __ubuf__ float* pAx, __ubuf__ float* pAccOff, __ubuf__ float* pTmp, uint8_t cR8, bool first)
{
    vconv_f322f32r(pTmp, pAx, cR8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(pTmp, pAx, pTmp, cR8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    if (first) {
        vabs(pAccOff, pTmp, cR8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        return false;
    }
    vabs(pTmp, pTmp, cR8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmax(pAccOff, pAccOff, pTmp, cR8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    return false;
}

static __aicore__ __attribute__((noinline)) void BuildGuardMaskInlineCold(uint32_t aStride, uint32_t vReps, uint32_t gMask)
{
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    __ubuf__ float* pNShF = DUbAt<float>(pUB, kOffNShift);
    __ubuf__ float* pAcc = DUbAt<float>(pUB, kOffD2);
    __ubuf__ float* pTmp = DUbAt<float>(pUB, kOffGuardTmp);
    __ubuf__ uint8_t* pGB = DUbAt<uint8_t>(pUB, kOffGuardBuf);
    __ubuf__ const float* pMeta = DUbAt<float>(pUB, kOffBoxMeta);
    const float gMargin0 = 2.0e-6f * pMeta[63U] * pMeta[13U];
    const float gMargin = (gMargin0 > 1.0e-4f) ? gMargin0 : 1.0e-4f;
    float gTolF = (gMargin < 5.0e-3f) ? (0.5f - gMargin) : 0.495f;
    set_vector_mask(~0ULL, ~0ULL);
    #pragma clang loop unroll(disable)
    for (uint32_t rOff = 0U; rOff < vReps; rOff += 40U) {
        const uint8_t cR8 = static_cast<uint8_t>(((vReps - rOff) < 40U) ? (vReps - rOff) : 40U);
        const uint32_t eOff = rOff << 6U;
        bool first = true;
        #pragma clang loop unroll(disable)
        for (uint32_t ax = 0U; ax < 3U; ++ax) {
            if ((gMask & (1U << ax)) == 0U) continue;
            first = AccumGuardAxis(pNShF + ax * aStride + eOff, pAcc + eOff, pTmp, cR8, first);
        }
        vcmpvs_gt(pGB + (rOff << 3U), pAcc + eOff, gTolF, cR8, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((noinline)) void MarkHugeBoxWrappedCold(uint32_t aStride, uint32_t vReps)
{
    __ubuf__ uint8_t* pUB = reinterpret_cast<__ubuf__ uint8_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    __ubuf__ float* pDF = DUbAt<float>(pUB, kOffDF);
    __ubuf__ float* pNShF = DUbAt<float>(pUB, kOffNShift);
    __ubuf__ uint16_t* pM016 = DUbAt<uint16_t>(pUB, kOffMask0);
    __ubuf__ uint16_t* pM116 = DUbAt<uint16_t>(pUB, kOffMask1);
    __ubuf__ uint16_t* pM216 = DUbAt<uint16_t>(pUB, kOffMask2);
    const uint8_t vR8 = static_cast<uint8_t>(vReps);
    set_vector_mask(~0ULL, ~0ULL);
    vabs(pDF, pNShF, vR8, 1U, 1U, 8U, 8U);
    vabs(pDF + aStride, pNShF + aStride, vR8, 1U, 1U, 8U, 8U);
    vabs(pDF + 2U * aStride, pNShF + 2U * aStride, vR8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(pDF, pDF, pDF + aStride, vR8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(pDF, pDF, pDF + 2U * aStride, vR8, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    float halfF = 0.5f;
    vcmpvs_gt(DUbAt<uint8_t>(pUB, kOffMask2), pDF, halfF, vR8, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vand(pM216, pM216, pM016, 3U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vor(pM116, pM116, pM216, 3U, 1U, 1U, 1U, 8U, 8U, 8U);
}

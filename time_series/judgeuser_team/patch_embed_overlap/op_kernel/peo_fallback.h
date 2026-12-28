/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_FALLBACK_H
#define PEO_FALLBACK_H

#include "peo_common.h"

namespace NsPeo {

constexpr uint32_t kFbMaskOff = 0U;
constexpr uint32_t kFbIdxOff  = 9216U;
constexpr uint32_t kFbIn0Off  = 43520U;
constexpr uint32_t kFbIn1Off  = 77312U;
constexpr uint32_t kFbOut0Off = 111616U;
constexpr uint32_t kFbOut1Off = 145408U;

__aicore__ inline bool ComputeRowRange(
    uint32_t blkIdx, uint32_t baseB, uint32_t remB, uint32_t stepUnit, uint32_t limit,
    uint32_t& start, uint32_t& end)
{
    const uint32_t bStart = blkIdx * baseB + ((blkIdx < remB) ? blkIdx : remB);
    const uint32_t bCount = baseB + ((blkIdx < remB) ? 1U : 0U);
    start = bStart * stepUnit;
    if (bCount == 0U || start >= limit) {
        return false;
    }
    end = (bStart + bCount) * stepUnit;
    if (end > limit) {
        end = limit;
    }
    return true;
}

__aicore__ inline void RunDbGatherRowsLoop(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ,
    uint32_t mStart, uint32_t mEnd, uint32_t batchM, uint32_t inBias,
    uint32_t inRowLen, uint32_t outRowLen)
{
    const uint32_t coreM = mEnd - mStart;
    const uint32_t safeBatch = (batchM > 0U) ? batchM : 1U;
    const uint32_t numChunks = (coreM + safeBatch - 1U) / safeBatch;
    for (uint32_t c = 0U; c < numChunks; ++c) {
        const uint32_t slot = c & 1U;
        const uint32_t next = slot ^ 1U;
        const uint32_t mCur = mStart + c * safeBatch;
        const uint32_t curR = ((mEnd - mCur) > safeBatch) ? safeBatch : (mEnd - mCur);
        const event_t evCur = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        const event_t evNxt = (next == 0U) ? EVENT_ID0 : EVENT_ID1;
        const event_t evOut = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
        const uint32_t inOff = (slot == 0U) ? kFbIn0Off : kFbIn1Off;
        const uint32_t outOff = (slot == 0U) ? kFbOut0Off : kFbOut1Off;

        if (c + 1U < numChunks) {
            if (c >= 1U) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evNxt);
            }
            const uint32_t mNxt = mStart + (c + 1U) * safeBatch;
            const uint32_t nxtR = ((mEnd - mNxt) > safeBatch) ? safeBatch : (mEnd - mNxt);
            RawLoadU32(((next == 0U) ? kFbIn0Off : kFbIn1Off) + inBias,
                       gmX + static_cast<uint64_t>(mNxt) * inRowLen, nxtR * inRowLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evNxt);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evCur);
        if (c >= 2U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOut);
        }
        RawGatherU32(outOff, inOff, kFbIdxOff, curR * outRowLen);
        if (c + 2U < numChunks) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evCur);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evCur);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evCur);
        RawStoreU32(gmZ + static_cast<uint64_t>(mCur) * outRowLen, outOff, curR * outRowLen);
        if (c + 2U < numChunks) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOut);
        }
    }
}

__aicore__ inline void BuildShortPadIdx(uint32_t maxBatchM, uint32_t L, uint32_t D, uint32_t padLast)
{
    __ubuf__ uint32_t* rawIdx = reinterpret_cast<__ubuf__ uint32_t*>(kFbIdxOff);
    for (uint32_t r = 0U; r < maxBatchM; ++r) {
        const uint32_t rowInBase = kShortPadOffset + r * L;
        const uint32_t rowOutBase = r * D;
        for (uint32_t d = 0U; d < D; ++d) {
            uint32_t byteOff = 0U;
            if (d < L) {
                byteOff = (rowInBase + d) << 2U;
            } else if (padLast != 0U) {
                byteOff = (rowInBase + (L - 1U)) << 2U;
            }
            rawIdx[rowOutBase + d] = byteOff;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
}

__aicore__ inline void RunShortPadFallback(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ, __gm__ int8_t* gmMask,
    uint64_t totalMaskBytes, uint32_t blkIdx, uint32_t M, uint32_t L, uint32_t D,
    uint32_t padLast, uint32_t maskVal, uint32_t stepUnit,
    uint32_t baseB, uint32_t remB, uint32_t maskBaseB, uint32_t maskRemB)
{
    uint32_t mStart = 0U;
    uint32_t mEnd = 0U;
    if (!ComputeRowRange(blkIdx, baseB, remB, stepUnit, M, mStart, mEnd)) {
        StoreGmMaskSliceRaw(gmMask, totalMaskBytes, blkIdx, maskBaseB, maskRemB, maskVal, kFbMaskOff, true);
        return;
    }
    const uint32_t coreM = mEnd - mStart;
    const uint32_t safeD = (D > 0U) ? D : 1U;
    uint32_t maxBatchM = kGatherMaxElems / safeD;
    if (maxBatchM > 64U) {
        maxBatchM = 64U;
    }
    if (maxBatchM > coreM) {
        maxBatchM = coreM;
    }
    if (maxBatchM < 1U) {
        maxBatchM = 1U;
    }
    const uint32_t r0 = (coreM > maxBatchM) ? maxBatchM : coreM;
    constexpr uint32_t kPadByteOff = kShortPadOffset * 4U;
    RawLoadU32(kFbIn0Off + kPadByteOff, gmX + static_cast<uint64_t>(mStart) * L, r0 * L);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    StoreGmMaskSliceRaw(gmMask, totalMaskBytes, blkIdx, maskBaseB, maskRemB, maskVal, kFbMaskOff, true);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(kFbIn0Off), 0U, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(kFbIn1Off), 0U, 1U, 1U, 1U, 8U, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    BuildShortPadIdx(maxBatchM, L, D, padLast);
    RunDbGatherRowsLoop(gmX, gmZ, mStart, mEnd, maxBatchM, kPadByteOff, L, D);
}

__aicore__ inline void InitMPPos(uint64_t mpStart, uint32_t P, uint32_t& mCur, uint32_t& pCur)
{
    const uint32_t safeP = (P > 0U) ? P : 1U;
    if (mpStart <= 0xFFFFFFFFULL) {
        const uint32_t mp32 = static_cast<uint32_t>(mpStart);
        mCur = mp32 / safeP;
        pCur = mp32 % safeP;
    } else {
        const uint64_t pU64 = static_cast<uint64_t>(safeP);
        mCur = static_cast<uint32_t>(mpStart / pU64);
        pCur = static_cast<uint32_t>(mpStart % pU64);
    }
}

__aicore__ inline void RunLongOverlapStep(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ, uint64_t curMP, uint32_t mCur, uint32_t pCur,
    uint32_t curP, uint32_t iter, uint32_t L, uint32_t D, uint32_t S)
{
    const uint32_t slot = iter & 1U;
    const event_t evCur = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t evOut = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
    const uint32_t inOff = (slot == 0U) ? kFbIn0Off : kFbIn1Off;
    const uint32_t outOff = (slot == 0U) ? kFbOut0Off : kFbOut1Off;
    const uint32_t needL = (curP - 1U) * S + D;
    const uint64_t gmInOff = static_cast<uint64_t>(mCur) * L + static_cast<uint64_t>(pCur) * S;
    if (iter >= 2U) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evCur);
    }
    RawLoadU32(inOff, gmX + gmInOff, needL);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evCur);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evCur);
    if (iter >= 2U) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOut);
    }
    RawGatherU32(outOff, inOff, kFbIdxOff, curP * D);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evCur);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evCur);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evCur);
    RawStoreU32(gmZ + curMP * D, outOff, curP * D);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOut);
}

__aicore__ inline void RunLongOverlapLoop(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ,
    uint64_t mpStart, uint64_t mpEnd, uint32_t maxSubP, uint32_t L, uint32_t P, uint32_t D, uint32_t S)
{
    uint32_t mCur = 0U;
    uint32_t pCur = 0U;
    InitMPPos(mpStart, P, mCur, pCur);
    uint64_t curMP = mpStart;
    uint32_t iter = 0U;
    while (curMP < mpEnd) {
        const uint64_t remAll = mpEnd - curMP;
        const uint32_t remRow = P - pCur;
        uint32_t curP = (remAll < static_cast<uint64_t>(remRow)) ? static_cast<uint32_t>(remAll) : remRow;
        if (curP > maxSubP) {
            curP = maxSubP;
        }
        RunLongOverlapStep(gmX, gmZ, curMP, mCur, pCur, curP, iter, L, D, S);
        curMP += static_cast<uint64_t>(curP);
        pCur += curP;
        if (pCur >= P) {
            pCur = 0U;
            ++mCur;
        }
        ++iter;
    }
    if (iter >= 1U) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    }
    if (iter >= 2U) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
}

__aicore__ inline void RunLongOverlapFallback(
    __gm__ uint32_t* gmX, __gm__ uint32_t* gmZ, __gm__ int8_t* gmMask,
    uint64_t totalMP, uint32_t blkIdx, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t maskVal, uint32_t stepUnit, uint32_t baseB, uint32_t remB, uint32_t maskBaseB, uint32_t maskRemB)
{
    StoreGmMaskSliceRaw(gmMask, totalMP, blkIdx, maskBaseB, maskRemB, maskVal, kFbMaskOff, true);
    const uint64_t bIdx = static_cast<uint64_t>(blkIdx);
    const uint64_t bStart = bIdx * baseB + ((blkIdx < remB) ? bIdx : static_cast<uint64_t>(remB));
    const uint64_t bCount = static_cast<uint64_t>(baseB) + ((blkIdx < remB) ? 1ULL : 0ULL);
    const uint64_t mpStart = bStart * stepUnit;
    if (bCount == 0ULL || mpStart >= totalMP) {
        return;
    }
    uint64_t mpEnd = (bStart + bCount) * stepUnit;
    if (mpEnd > totalMP) {
        mpEnd = totalMP;
    }
    const uint32_t safeD = (D > 0U) ? D : 1U;
    const uint32_t safeS = (S > 0U) ? S : 1U;
    uint32_t maxSubP = kGatherMaxElems / safeD;
    if (kGatherMaxElems >= D) {
        const uint32_t limIn = (kGatherMaxElems - D) / safeS + 1U;
        if (maxSubP > limIn) {
            maxSubP = limIn;
        }
    }
    if (maxSubP > P) {
        maxSubP = P;
    }
    if (maxSubP < 1U) {
        maxSubP = 1U;
    }
    BuildSubRowIdxCompact(kFbIdxOff, maxSubP, D, S);
    RunLongOverlapLoop(gmX, gmZ, mpStart, mpEnd, maxSubP, L, P, D, S);
}

__aicore__ inline void RunGeneralFallbackDevice(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint32_t M, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t padLast, uint32_t maskVal, uint32_t stepUnit,
    uint32_t baseB, uint32_t remB, uint32_t maskBaseB, uint32_t maskRemB)
{
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z);
    __gm__ int8_t* gmMask = reinterpret_cast<__gm__ int8_t*>(pad_mask);
    const uint64_t totalMaskBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(P);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if (L < D) {
        RunShortPadFallback(gmX, gmZ, gmMask, totalMaskBytes, blkIdx, M, L, D, padLast, maskVal,
                            stepUnit, baseB, remB, maskBaseB, maskRemB);
    } else {
        RunLongOverlapFallback(gmX, gmZ, gmMask, totalMaskBytes, blkIdx, L, P, D, S, maskVal,
                               stepUnit, baseB, remB, maskBaseB, maskRemB);
    }
}

}  // namespace NsPeo

#endif  // PEO_FALLBACK_H

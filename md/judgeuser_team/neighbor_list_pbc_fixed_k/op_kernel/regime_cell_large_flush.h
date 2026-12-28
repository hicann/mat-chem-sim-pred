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
namespace NsCellLarge {

__aicore__ inline bool TryStashTailRow(
    __ubuf__ int32_t* pTailStash, __ubuf__ int32_t* pPJ, __ubuf__ int32_t* pPD,
    uint32_t origI, uint32_t take, uint32_t& stashWords, uint32_t& stashCnt)
{
    const uint32_t takeAln8 = (take + 7U) & ~7U;
    const uint32_t needW = 2U * takeAln8;
    if (stashCnt >= 128U || (stashWords + needW) > kTailStashCap) return false;
    pTailStash[stashCnt] = static_cast<int32_t>(origI);
    pTailStash[128U + stashCnt] = static_cast<int32_t>(takeAln8);
    if (takeAln8 > 0U) {
        const uint16_t tBlks = static_cast<uint16_t>(takeAln8 >> 3U);
        __ubuf__ int32_t* pTData = pTailStash + kTailHdrWords + stashWords;
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pTData), reinterpret_cast<__ubuf__ void*>(pPJ), 0, 1, tBlks, 0, 0);
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pTData + takeAln8), reinterpret_cast<__ubuf__ void*>(pPD), 0, 1, tBlks, 0, 0);
    }
    stashWords += needW;
    ++stashCnt;
    return true;
}

static __aicore__ __attribute__((noinline, minsize)) void FlushPrevPackSlowCold(
    __ubuf__ int32_t* pI, GM_ADDR numBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t cfgPack, uint32_t prevGmQBase, uint32_t effQSafeEnd)
{
    const uint32_t prevQ = cfgPack & 0xFFU, prevBuf = (cfgPack >> 8U) & 1U;
    const bool prevAllSafe = ((cfgPack >> 9U) & 1U) != 0U;
    const bool prevUseGmOrig = ((cfgPack >> 10U) & 1U) != 0U;
    const uint32_t K = (cfgPack >> 16U) & 0xFFU;
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ int32_t* pPJ = pI + (((prevBuf == 0U) ? kP2PackJ0 : kP2PackJ1) >> 2U);
    __ubuf__ int32_t* pPD = pI + (((prevBuf == 0U) ? kP2PackD0 : kP2PackD1) >> 2U);
    __ubuf__ int32_t* pPN = pI + (((prevBuf == 0U) ? kP2PackN0 : kP2PackN1) >> 2U);
    __ubuf__ const uint32_t* pPackU = pU + (kP2PackMeta >> 2U) + ((prevBuf == 0U) ? 208U : 224U);
    __ubuf__ int32_t* pTailStash = pI + (kP2TailStash >> 2U);
    __gm__ const int32_t* gmSortedJ = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + pU[50] + pU[48];
    const uint16_t kBlks = static_cast<uint16_t>(K >> 3U);
    uint32_t stashWords = pU[86], stashCnt = pU[87], mySpill = pU[88];
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0U; q < prevQ; ++q) {
        const uint32_t origI = prevUseGmOrig ? static_cast<uint32_t>(gmSortedJ[prevGmQBase + q]) : pPackU[q];
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numBAddr) + origI, pPN, 0, 1, 4U, 0, 0, 0, 0);
        if (prevAllSafe || origI < effQSafeEnd) {
            const uint32_t gOff = origI * K;
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxBAddr) + gOff), reinterpret_cast<__ubuf__ void*>(pPJ), 0, 1, kBlks, 0, 0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distBAddr) + gOff), reinterpret_cast<__ubuf__ void*>(pPD), 0, 1, kBlks, 0, 0);
        } else if (mySpill == 0U && !TryStashTailRow(pTailStash, pPJ, pPD, origI, static_cast<uint32_t>(pPN[0]), stashWords, stashCnt)) {
            mySpill = 1U;
        }
        pPJ += K; pPD += K; pPN += 8U;
    }
    pU[86] = stashWords; pU[87] = stashCnt; pU[88] = mySpill;
}

static __aicore__ __attribute__((noinline, minsize)) void FlushPrevPackWrapCold(
    __ubuf__ int32_t* pI, GM_ADDR numBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t cfgPack, uint32_t prevGmQBase, uint32_t effQSafeEnd)
{
    if ((cfgPack & (1U << 11U)) != 0U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    FlushPrevPackSlowCold(pI, numBAddr, idxBAddr, distBAddr, cfgPack, prevGmQBase, effQSafeEnd);
    if (((cfgPack >> 8U) & 1U) == 0U) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }
}

static __aicore__ __attribute__((noinline, minsize)) void StashTailMaskCold(
    __ubuf__ int32_t* pI, uint32_t tailMask, uint32_t prevBuf, uint32_t prevQDelta, uint32_t K)
{
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    if (pU[88] != 0U) return;
    uint32_t stashWords = pU[86], stashCnt = pU[87], mySpill = 0U;
    __ubuf__ const uint32_t* pPrevO = pU + (kP2PackMeta >> 2U) + (prevBuf << 5U) + prevQDelta;
    __ubuf__ int32_t* fPJ0 = pI + (((prevBuf == 0U) ? kP2PackJ0 : kP2PackJ1) >> 2U);
    __ubuf__ int32_t* fPD0 = pI + (((prevBuf == 0U) ? kP2PackD0 : kP2PackD1) >> 2U);
    __ubuf__ int32_t* fPN0 = pI + (((prevBuf == 0U) ? kP2PackN0 : kP2PackN1) >> 2U);
    __ubuf__ int32_t* pTailStash = pI + (kP2TailStash >> 2U);
    #pragma clang loop unroll(disable)
    while (tailMask != 0U) {
        const uint32_t tq = static_cast<uint32_t>(__builtin_ctz(tailMask));
        tailMask &= (tailMask - 1U);
        if (!TryStashTailRow(pTailStash, fPJ0 + tq * K, fPD0 + tq * K, pPrevO[tq],
                             static_cast<uint32_t>(fPN0[tq * 8U]), stashWords, stashCnt)) {
            mySpill = 1U;
            break;
        }
    }
    pU[86] = stashWords; pU[87] = stashCnt; pU[88] = mySpill;
}

__aicore__ inline void FlushPrevPackMte3(
    bool& hasPrevFlush, bool waitVMte3, bool prevAllSafe, bool prevUseGmOrig,
    uint32_t prevGmQBase, uint32_t prevBuf, uint32_t prevQ, bool* mte3Pend,
    __ubuf__ int32_t* pI, GM_ADDR numBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t K, uint32_t effQSafeEnd)
{
    if (!hasPrevFlush) return;
    const uint32_t cfgPack = (prevQ & 0xFFU) | ((prevBuf & 1U) << 8U) | ((prevAllSafe ? 1U : 0U) << 9U)
                           | ((prevUseGmOrig ? 1U : 0U) << 10U) | ((waitVMte3 ? 1U : 0U) << 11U) | ((K & 0xFFU) << 16U);
    FlushPrevPackWrapCold(pI, numBAddr, idxBAddr, distBAddr, cfgPack, prevGmQBase, effQSafeEnd);
    mte3Pend[prevBuf] = true;
    hasPrevFlush = false;
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc

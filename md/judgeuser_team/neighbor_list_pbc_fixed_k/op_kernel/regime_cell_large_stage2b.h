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

__aicore__ inline void S2ResolvePrevSlab(
    __ubuf__ int32_t* pI, __ubuf__ uint32_t* pU, __ubuf__ const float* pF,
    GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr, GM_ADDR numBAddr,
    uint32_t flags, uint32_t K, uint32_t qSafeEnd, bool useFastVec,
    uint32_t prevGmQBase, uint64_t prevM01, uint32_t& st, bool& deferFlushInVred, bool& prevScalarTouched)
{
    deferFlushInVred = false; prevScalarTouched = false;
    if (__builtin_expect((st & (1U << 5U)) == 0U, 0)) return;
    const uint32_t prevQ = (st >> 16U) & 0xFFU, prevBuf = (st >> 10U) & 1U, prevQDelta = (st >> 11U) & 7U;
    const bool prevNeedsRes = ((st & (1U << 6U)) != 0U), prevAllSafe = ((st & (1U << 7U)) != 0U), prevUseGm = ((st & (1U << 8U)) != 0U);
    if (prevNeedsRes) {
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        __ubuf__ const uint32_t* pComb32 = UbPtr<const uint32_t>(kFD_TmpMask);
        __ubuf__ const uint64_t* pComb64 = UbPtr<const uint64_t>(kFD_TmpMask);
        uint64_t anyCw = ((prevQ & 1U) != 0U) ? static_cast<uint64_t>(pComb32[prevQ - 1U]) : 0ULL;
        #pragma clang loop unroll(disable)
        for (uint32_t w = 0U, np = prevQ >> 1U; w < np; ++w) anyCw |= pComb64[w];
        if (__builtin_expect(anyCw != 0ULL, 0)) {
            pU[108] = prevGmQBase; pU[111] = static_cast<uint32_t>(prevM01); pU[112] = static_cast<uint32_t>(prevM01 >> 32U);
            const uint32_t haCfg = (prevQ & 0xFFU) | (prevBuf << 8U) | ((prevUseGm ? 1U : 0U) << 9U)
                                 | ((useFastVec ? 1U : 0U) << 10U) | (((flags >> 1U) & 1U) << 11U)
                                 | ((prevAllSafe ? 1U : 0U) << 12U) | (prevQDelta << 13U) | ((K & 0xFFU) << 16U);
            if (HandleActivePrevSlabCold(pI, posBAddr, idxBAddr, distBAddr, haCfg, pF[104])) st |= (1U << (2U + prevBuf));
            prevScalarTouched = true;
        }
    }
    if (__builtin_expect(useFastVec && prevNeedsRes && prevUseGm, 1)) { deferFlushInVred = true; return; }
    const uint32_t cfgPack = (prevQ & 0xFFU) | (prevBuf << 8U) | ((prevAllSafe ? 1U : 0U) << 9U)
                           | ((prevUseGm ? 1U : 0U) << 10U) | ((prevNeedsRes ? 1U : 0U) << 11U) | ((K & 0xFFU) << 16U);
    FlushPrevPackWrapCold(pI, numBAddr, idxBAddr, distBAddr, cfgPack, prevGmQBase, qSafeEnd);
    st = (st & ~((1U << 5U) | (1U << 6U))) | (1U << prevBuf);
}

__aicore__ inline uint32_t S2OverlapReduceFlushLoop(
    GM_ADDR idxBAddr, GM_ADDR distBAddr, GM_ADDR numBAddr, uint32_t K, uint32_t qSafeEnd,
    uint32_t mCnt, uint32_t curQ, uint32_t flushQ, uint32_t prevBuf, uint32_t prevQDelta,
    uint32_t cStride, uint32_t cMaskW)
{
    const uint16_t kBlks = static_cast<uint16_t>(K >> 3U);
    __ubuf__ uint32_t* pSD = UbPtr<uint32_t>(kP2SurvD2), *pSJ = UbPtr<uint32_t>(kP2SurvJ);
    __ubuf__ uint32_t* pCX = UbPtr<uint32_t>(kCoarseXYZF), *pCM = UbPtr<uint32_t>(kCoarseMaskR);
    __ubuf__ uint32_t* pCandJU = UbPtr<uint32_t>(kP2Cand) + 3U * 512U;
    __ubuf__ int32_t* fPJ = UbPtr<int32_t>((prevBuf == 0U) ? kP2PackJ0 : kP2PackJ1);
    __ubuf__ int32_t* fPD = UbPtr<int32_t>((prevBuf == 0U) ? kP2PackD0 : kP2PackD1);
    __ubuf__ int32_t* fPN = UbPtr<int32_t>((prevBuf == 0U) ? kP2PackN0 : kP2PackN1);
    __ubuf__ const uint32_t* pPrevO = UbPtr<const uint32_t>(kP2PackMeta) + (prevBuf << 5U) + prevQDelta;
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>((mCnt > 0U) ? mCnt : 8U));
    uint32_t tailMask = 0U, curOrig = (flushQ > 0U) ? pPrevO[0] : 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t rq = 0U; rq < ((curQ > flushQ) ? curQ : flushQ); ++rq) {
        if (rq < curQ) vreducev2(pSD, pCX, pCM, 1, 1, 0, 8, 0);
        if (rq < flushQ) {
            const uint32_t nextOrig = pPrevO[rq + 1U];
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(numBAddr) + curOrig, fPN, 0, 1, 4U, 0, 0, 0, 0);
            if (__builtin_expect(curOrig < qSafeEnd, 1)) {
                copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idxBAddr) + curOrig * K), reinterpret_cast<__ubuf__ void*>(fPJ), 0, 1, kBlks, 0, 0);
                copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(distBAddr) + curOrig * K), reinterpret_cast<__ubuf__ void*>(fPD), 0, 1, kBlks, 0, 0);
            } else tailMask |= (1U << rq);
            fPJ += K; fPD += K; fPN += 8U; curOrig = nextOrig;
        }
        if (rq < curQ) { vreducev2(pSJ, pCandJU, pCM, 1, 1, 0, 8, 0); pSD += 64U; pCX += cStride; pSJ += 64U; pCM += cMaskW; }
    }
    pipe_barrier(PIPE_V); set_mask_norm();
    return tailMask;
}

__aicore__ inline void S2ReduceAndOverlapFlush(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, GM_ADDR numBAddr,
    uint32_t K, uint32_t qSafeEnd, uint32_t mCnt, uint32_t curQ, uint32_t curBuf, uint32_t origOff,
    uint32_t cStride, uint32_t cMaskW, bool useDirectPen, uint32_t qAln, uint32_t qDelta,
    bool deferFlushInVred, bool prevScalarTouched, uint32_t& st)
{
    const uint8_t curQ8 = static_cast<uint8_t>(curQ), nBrcb = static_cast<uint8_t>((qDelta + curQ + 7U) >> 3U);
    const uint32_t prevQ = (st >> 16U) & 0xFFU, prevBuf = (st >> 10U) & 1U, prevQDelta = (st >> 11U) & 7U;
    float posInfF = __builtin_inff();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbPtr<float>(kP2SurvD2), posInfF, curQ8, 1U, 1U, 8U, 0U);
    vector_dup(UbPtr<int32_t>(kP2SurvJ), int32_t(-1), curQ8, 1U, 1U, 8U, 0U);
    vbrcb(UbPtr<uint32_t>(kP2NextOff + kP2BrcbOff2),
          useDirectPen ? (UbPtr<uint32_t>(kP2Pen) + 3U * kPencilCap + qAln) : (UbPtr<uint32_t>(kP2PackMeta) + origOff), 1U, 8U, nBrcb);
    if (__builtin_expect(useDirectPen, 1)) {
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<uint32_t>(kP2PackMeta) + (curBuf << 5U)),
                          reinterpret_cast<__ubuf__ void*>(UbPtr<uint32_t>(kP2Pen) + 3U * kPencilCap + qAln), 0, 1, static_cast<uint16_t>(nBrcb), 0, 0);
    }
    pipe_barrier(PIPE_V);
    if (deferFlushInVred) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (__builtin_expect(prevScalarTouched, 0)) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        }
    }
    const uint32_t tailMask = S2OverlapReduceFlushLoop(idxBAddr, distBAddr, numBAddr, K, qSafeEnd, mCnt, curQ,
                                                       deferFlushInVred ? prevQ : 0U, prevBuf, prevQDelta, cStride, cMaskW);
    if (!deferFlushInVred) return;
    if (__builtin_expect(tailMask != 0U, 0)) StashTailMaskCold(pI, tailMask, prevBuf, prevQDelta, K);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    if (prevBuf == 0U) { AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
    else { AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1); AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1); }
    st = (st & ~((1U << 5U) | (1U << 6U))) | (1U << prevBuf);
}

__aicore__ inline void S2PackAndTieDetect(
    float tieTolF, uint32_t K, uint32_t curQ, uint32_t curBuf, uint32_t sortLanes, uint8_t sortReps8, uint32_t& st)
{
    WaitMte3Bit(st, curBuf);
    const uint32_t packJOff = (curBuf == 0U) ? kP2PackJ0 : kP2PackJ1, packDOff = (curBuf == 0U) ? kP2PackD0 : kP2PackD1;
    if (__builtin_expect(((st & (1U << (2U + curBuf))) != 0U) && K > 32U, 0)) {
        float posInfF = __builtin_inff();
        vector_dup(UbPtr<int32_t>(packJOff), int32_t(-1), 20U, 1U, 1U, 8U, 0U);
        vector_dup(UbPtr<float>(packDOff), posInfF, 20U, 1U, 1U, 8U, 0U);
        st &= ~(1U << (2U + curBuf)); pipe_barrier(PIPE_V);
    }
    vbrcb(UbPtr<uint32_t>((curBuf == 0U) ? kP2PackN0 : kP2PackN1), UbPtr<uint32_t>(kP2TmpF1), 1U, 8U, static_cast<uint8_t>((curQ + 7U) >> 3U));
    const uint32_t copyW = (K < 32U) ? K : 32U;
    const uint16_t blkL = static_cast<uint16_t>(copyW >> 3U), srcG = static_cast<uint16_t>((32U - copyW) >> 3U), dstG = static_cast<uint16_t>((K - copyW) >> 3U);
    copy_ubuf_to_ubuf(UbPtr<void>(packJOff), UbPtr<void>(kP2OutIdx), 0, static_cast<uint16_t>(curQ), blkL, srcG, dstG); pipe_barrier(PIPE_V);
    copy_ubuf_to_ubuf(UbPtr<void>(packDOff), UbPtr<void>(kP2OutDist), 0, static_cast<uint16_t>(curQ), blkL, srcG, dstG);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(sortLanes));
    vreducev2(UbPtr<uint32_t>(kP2TmpF0), UbPtr<uint32_t>(kP2OutDist), UbPtr<uint32_t>(kP2NextOff), 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    vsub(UbPtr<float>(kP2TmpF0), UbPtr<float>(kP2TmpF0), UbPtr<float>(kP2OutDist), sortReps8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_lt(UbPtr<uint8_t>(kFD_TmpMask + 256U), UbPtr<float>(kP2TmpF0), tieTolF, sortReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(UbPtr<uint16_t>(kP2PadBoth + 512U), UbPtr<uint16_t>(kFD_TmpMask + 256U), UbPtr<uint16_t>(kP2PadBoth + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vor(UbPtr<uint16_t>(kFD_TmpMask), UbPtr<uint16_t>(kFD_TmpMask), UbPtr<uint16_t>(kP2PadBoth + 512U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ inline void S2SortPackAndTieDetect(
    __ubuf__ const float* pF, uint32_t K, uint32_t curQ, uint32_t curBuf, uint32_t qDelta, uint32_t& st)
{
    const uint8_t curQ8 = static_cast<uint8_t>(curQ);
    const uint32_t sortLanes = curQ << 5U;
    const uint8_t sortReps8 = static_cast<uint8_t>((sortLanes + 63U) >> 6U);
    float ovLimF = 1.0e20f, rCutSqF = pF[109], negRCutSqF = -rCutSqF, neg1Scalar = -1.0f, nearTolF = pF[110];
    set_vector_mask(~0ULL, ~0ULL);
    vcmpvs_lt(UbPtr<uint8_t>(kCoarseMask), UbPtr<float>(kP2SurvD2), ovLimF, curQ8, 1U, 1U, 8U, 8U);
    copy_ubuf_to_ubuf(UbPtr<void>(kP2TmpF0), UbPtr<void>(kP2SurvD2), 0, static_cast<uint16_t>(curQ), 4U, 4U, 0U);
    copy_ubuf_to_ubuf(UbPtr<void>(kP2TmpJ32), UbPtr<void>(kP2SurvJ), 0, static_cast<uint16_t>(curQ), 4U, 4U, 0U);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(UbPtr<int32_t>(kP2OrigI), UbPtr<int32_t>(kP2NextOff + kP2BrcbOff2) + (qDelta << 3U), int32_t(0), curQ8, 1U, 0U, 4U, 1U);
    set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    vadds(UbPtr<float>(kP2TmpF2), UbPtr<float>(kP2TmpF0), negRCutSqF, sortReps8, 1U, 1U, 8U, 8U);
    vcmpvs_lt(UbPtr<uint8_t>(kFD_CMask), UbPtr<float>(kP2TmpF0), rCutSqF, sortReps8, 1U, 1U, 8U, 8U);
    vadds(UbPtr<int32_t>(kP2TmpF1), UbPtr<int32_t>(kP2TmpJ32), int32_t(0x4B000000), sortReps8, 1U, 1U, 8U, 8U);
    vadds(UbPtr<int32_t>(kSortPropA), UbPtr<int32_t>(kP2OrigI), int32_t(0x4B000000), sortReps8, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vmuls(UbPtr<float>(kP2TmpF0), UbPtr<float>(kP2TmpF0), neg1Scalar, sortReps8, 1U, 1U, 8U, 8U);
    vabs(UbPtr<float>(kP2TmpF2), UbPtr<float>(kP2TmpF2), sortReps8, 1U, 1U, 8U, 8U);
    vcmpv_ne(UbPtr<uint8_t>(kFD_TmpMask), UbPtr<float>(kP2TmpF1), UbPtr<float>(kSortPropA), sortReps8, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_lt(UbPtr<uint8_t>(kFD_NearMask), UbPtr<float>(kP2TmpF2), nearTolF, sortReps8, 1U, 1U, 8U, 8U);
    vand(UbPtr<uint16_t>(kFD_CMask), UbPtr<uint16_t>(kFD_CMask), UbPtr<uint16_t>(kFD_TmpMask), 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vand(UbPtr<uint16_t>(kFD_NearMask), UbPtr<uint16_t>(kFD_NearMask), UbPtr<uint16_t>(kFD_TmpMask), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_cmpmask(UbPtr<float>(kCoarseMask + 512U)); vsel(UbPtr<float>(kP2TmpF0), UbPtr<float>(kP2TmpF0), UbPtr<uint8_t>(kFD_CMask), sortReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(UbPtr<float>(kCoarseMask + 544U)); vsel(UbPtr<float>(kP2OrigI), UbPtr<float>(kP2TmpJ32), UbPtr<uint8_t>(kFD_CMask), sortReps8, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(UbPtr<float>(kCoarseMask + 576U)); vsel(UbPtr<float>(kP2TmpF1), UbPtr<float>(kCoarseMask + 256U), UbPtr<uint8_t>(kFD_CMask), sortReps8, 1U, 1U, 1U, 8U, 0U, 8U, 1U); pipe_barrier(PIPE_V);
    vbitsort(UbPtr<float>(kSortPropA), UbPtr<float>(kP2TmpF0), UbPtr<uint32_t>(kP2OrigI), curQ8);
    vreducev2(UbPtr<uint32_t>(kP2PadBoth + 512U), UbPtr<uint32_t>(kCoarseMask), UbPtr<uint32_t>(kCoarseMask), 1U, 1U, 1U, 8U, 0U);
    set_vector_mask(0ULL, 0xFFFFFFFFULL); vcadd(UbPtr<float>(kP2TmpF2), UbPtr<float>(kP2TmpF1), curQ8, 1U, 1U, 4U, 0); pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vconv_f322s32r(UbPtr<int32_t>(kFD_TmpMask + 512U), UbPtr<float>(kP2TmpF2), 1U, 1U, 1U, 8U, 8U);
    float kLimF = static_cast<float>(static_cast<int32_t>(K));
    vmins(UbPtr<float>(kP2TmpF1), UbPtr<float>(kP2TmpF2), kLimF, 1U, 1U, 1U, 8U, 8U);
    vand(UbPtr<uint16_t>(kFD_TmpMask), UbPtr<uint16_t>(kP2PadBoth + 512U), UbPtr<uint16_t>(kP2PadBoth), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vreducev2(UbPtr<uint32_t>(kP2OutDist), UbPtr<uint32_t>(kSortPropA), UbPtr<uint32_t>(kSortPropA), curQ8, 1U, 1U, 8U, 0U);
    vreducev2(UbPtr<uint32_t>(kP2OutIdx), UbPtr<uint32_t>(kSortPropA), UbPtr<uint32_t>(kSortPropA), curQ8, 1U, 2U, 8U, 0U); pipe_barrier(PIPE_V);
    vmuls(UbPtr<float>(kP2OutDist), UbPtr<float>(kP2OutDist), neg1Scalar, sortReps8, 1U, 1U, 8U, 8U);
    vconv_f322s32r(UbPtr<int32_t>(kP2TmpF1), UbPtr<float>(kP2TmpF1), 1U, 1U, 1U, 8U, 8U);
    vor(UbPtr<uint16_t>(kFD_TmpMask), UbPtr<uint16_t>(kFD_TmpMask), UbPtr<uint16_t>(kFD_NearMask), 1U, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsqrt(UbPtr<float>(kP2OutDist), UbPtr<float>(kP2OutDist), sortReps8, 1U, 1U, 8U, 8U);
    S2PackAndTieDetect(pF[101], K, curQ, curBuf, sortLanes, sortReps8, st);
}

__aicore__ inline uint32_t S2AcquireSlabQueries(
    __ubuf__ int32_t* pI, __ubuf__ const uint32_t* pU, GM_ADDR idxBAddr,
    const SlabIterState& si, bool isDrain, uint32_t curBuf, uint32_t origOff, uint32_t qSafeEnd,
    uint32_t& qCursor, uint32_t& nextCstepCid, uint32_t& qBasePen, uint32_t& curGmQBase,
    uint32_t& maxOrigI, bool& useDirectPen, int32_t cachedCol, uint32_t& st)
{
    if (__builtin_expect(isDrain, 0)) { qCursor = si.qTotalInSlab; return 0U; }
    if (__builtin_expect((st & (1U << 9U)) == 0U, 0)) {
        qCursor = GatherQuerySlowCold(pI, idxBAddr, 1U | (origOff << 8U), si.qTotalInSlab, qCursor, 0U, si.qGmBeg);
        maxOrigI = pU[97]; return pU[96];
    }
    const uint32_t chunk = ((si.qTotalInSlab - qCursor) < 20U) ? (si.qTotalInSlab - qCursor) : 20U;
    qBasePen = si.qPenBeg + qCursor; curGmQBase = si.qGmBeg + qCursor;
    const uint32_t gz = pU[45], colCidBase = static_cast<uint32_t>(cachedCol) * gz;
    const uint32_t slabCid0 = colCidBase + static_cast<uint32_t>(si.cz0), slabCid1End = colCidBase + static_cast<uint32_t>(si.cz1 + 1);
    #pragma clang loop unroll(disable)
    while (nextCstepCid <= slabCid0) nextCstepCid += pU[117];
    if (__builtin_expect(slabCid1End < nextCstepCid && slabCid1End < pU[46], 1)) {
        useDirectPen = true; maxOrigI = qSafeEnd - 1U; qCursor += chunk; return chunk;
    }
    (void)curBuf;
    qCursor = CheckPadAndGatherCold(pI, idxBAddr, chunk | (origOff << 8U), si.qTotalInSlab, qCursor, qBasePen, curGmQBase);
    maxOrigI = pU[97]; useDirectPen = (pU[98] != 0U);
    return pU[96];
}

__aicore__ inline void S2DispatchSlowStage1(
    __ubuf__ int32_t* pI, __ubuf__ uint32_t* pU, __ubuf__ const float* pF,
    GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr, const SlabIterState& si,
    uint32_t flags, uint32_t K, uint32_t curQ, uint32_t curBuf, bool useDirectPen, bool curAllSafe,
    uint32_t curGmQBase, uint32_t& prevGmQBase, uint64_t& prevM01, uint32_t& st)
{
    WaitMte3Bit(st, curBuf);
    pU[111] = static_cast<uint32_t>(si.curM01); pU[112] = static_cast<uint32_t>(si.curM01 >> 32U);
    const uint32_t s1Cfg = (curQ & 0xFFU) | (curBuf << 8U) | ((useDirectPen ? 1U : 0U) << 9U)
                         | (1U << 11U) | (((flags >> 1U) & 1U) << 12U) | ((K & 0xFFU) << 16U);
    if (RunStage1Cold(pI, posBAddr, idxBAddr, distBAddr, s1Cfg, curGmQBase, pF[104])) st |= (1U << (2U + curBuf));
    prevGmQBase = curGmQBase; prevM01 = si.curM01;
    st = (st & ~((1U << 6U) | (1U << 7U) | (1U << 8U) | (1U << 10U) | (0xFFU << 16U)))
       | (1U << 5U) | ((curAllSafe ? 1U : 0U) << 7U) | ((useDirectPen ? 1U : 0U) << 8U)
       | (curBuf << 10U) | ((curQ & 0xFFU) << 16U);
    st ^= (1U << 4U);
}

__aicore__ inline void S2RunSingleQueryBatch(
    __ubuf__ int32_t* pI, __ubuf__ uint32_t* pU, __ubuf__ const float* pF,
    GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr, GM_ADDR numBAddr,
    const SlabIterState& si, bool isDrain, uint32_t flags, uint32_t K, uint32_t qSafeEnd,
    int32_t cachedCol, uint32_t& qCursor, uint32_t& nextCstepCid,
    uint32_t& prevGmQBase, uint64_t& prevM01, uint32_t& st)
{
    const uint32_t curBuf = (st >> 4U) & 1U, origOff = (curBuf == 0U) ? 208U : 224U;
    uint32_t qBasePen = 0U, curGmQBase = 0U, maxOrigI = qSafeEnd;
    bool useDirectPen = false;
    const uint32_t curQ = S2AcquireSlabQueries(pI, pU, idxBAddr, si, isDrain, curBuf, origOff, qSafeEnd,
                                                qCursor, nextCstepCid, qBasePen, curGmQBase, maxOrigI, useDirectPen, cachedCol, st);
    if (!isDrain && curQ == 0U) return;
    const bool useFastVec = (!isDrain) && (si.mCnt <= kCandBufCap), curAllSafe = (maxOrigI < qSafeEnd);
    const uint32_t cStepReps = (si.mCnt > 0U && si.mCnt <= kCandBufCap) ? ((si.mCnt + 63U) >> 6U) : 8U;
    const uint32_t cStride = cStepReps << 6U, cMaskW = (cStepReps <= 4U) ? 8U : 16U;
    const uint32_t qAln = useDirectPen ? (qBasePen & ~7U) : 0U, qDelta = useDirectPen ? (qBasePen - qAln) : 0U;
    if (useFastVec) S2ComputeDistAndMask(pF, curQ, cStepReps, cStride, cMaskW, static_cast<uint8_t>(cStepReps << 3U),
                                         useDirectPen, ((flags & 8U) != 0U) && (si.cz1 == (static_cast<int32_t>(pU[45]) - 1)), qAln, qDelta);
    bool deferFlush = false, prevTouched = false;
    S2ResolvePrevSlab(pI, pU, pF, posBAddr, idxBAddr, distBAddr, numBAddr, flags, K, qSafeEnd, useFastVec, prevGmQBase, prevM01, st, deferFlush, prevTouched);
    if (__builtin_expect(!isDrain && !useFastVec, 0)) {
        S2DispatchSlowStage1(pI, pU, pF, posBAddr, idxBAddr, distBAddr, si, flags, K, curQ, curBuf, useDirectPen, curAllSafe, curGmQBase, prevGmQBase, prevM01, st);
        return;
    }
    if (!useFastVec) return;
    S2ReduceAndOverlapFlush(pI, idxBAddr, distBAddr, numBAddr, K, qSafeEnd, si.mCnt, curQ, curBuf, origOff, cStride, cMaskW, useDirectPen, qAln, qDelta, deferFlush, prevTouched, st);
    S2SortPackAndTieDetect(pF, K, curQ, curBuf, qDelta, st);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0); AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    prevGmQBase = curGmQBase; prevM01 = si.curM01;
    st = (st & ~((1U << 7U) | (1U << 8U) | (1U << 10U) | (7U << 11U) | (0xFFU << 16U)))
       | (1U << 5U) | (1U << 6U) | ((curAllSafe ? 1U : 0U) << 7U) | ((useDirectPen ? 1U : 0U) << 8U)
       | (curBuf << 10U) | ((qDelta & 7U) << 11U) | ((curQ & 0xFFU) << 16U);
    st ^= (1U << 4U);
}

static __aicore__ __attribute__((noinline, minsize, section(".text.cell_hot"), aligned(256))) void RunCellStage2Once(
    GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr, GM_ADDR numBAddr, uint32_t K)
{
    __ubuf__ int32_t* pI = UbPtr<int32_t>(0U);
    __ubuf__ float* pF = UbPtr<float>(0U);
    __ubuf__ uint32_t* pU = UbPtr<uint32_t>(0U);
    const uint32_t flags = pU[119], qSafeEnd = pU[52], totalItems = pU[85] - pU[84];
    const int32_t gz = static_cast<int32_t>(pU[45]), xPadBits = ((flags & 8U) != 0U) ? 0x49742400 : 0;
    uint32_t nextCstepCid = pU[118], st = 0U, prevGmQBase = 0U, col0GmBeg = 0U;
    uint32_t p0Pack = (pU[116] & 0x3FU) | ((pU[115] & 0x3FU) << 6U) | ((pU[114] & 0x3FU) << 12U) | ((pU[113] & 0x3FFFU) << 18U);
    uint64_t prevM01 = 0ULL;
    int32_t cachedCol = -1;
    SlabIterState si;
    #pragma clang loop unroll(disable)
    for (uint32_t item = 0U; item < totalItems || ((st & (1U << 5U)) != 0U); item = si.itemEnd) {
        const bool isDrain = (item >= totalItems);
        if (__builtin_expect(!isDrain, 1)) {
            if (!S2PrepareSlabItem(pI, pU, idxBAddr, distBAddr, flags, gz, totalItems, item, xPadBits, p0Pack, st, col0GmBeg, cachedCol, si)) continue;
        } else { si.mCnt = 0xFFFFFFFFU; si.qTotalInSlab = 1U; si.itemEnd = item; }
        uint32_t qCursor = 0U;
        #pragma clang loop unroll(disable)
        while (qCursor < si.qTotalInSlab) {
            S2RunSingleQueryBatch(pI, pU, pF, posBAddr, idxBAddr, distBAddr, numBAddr, si, isDrain, flags, K,
                                  qSafeEnd, cachedCol, qCursor, nextCstepCid, prevGmQBase, prevM01, st);
        }
    }
    WaitMte3Bit(st, 0U); WaitMte3Bit(st, 1U);
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc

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

constexpr uint32_t kS64_D2   = kCoarseTmp8F +    0U;
constexpr uint32_t kS64_J    = kCoarseTmp8F +  256U;
constexpr uint32_t kS64_T0   = kCoarseTmp8F +  512U;
constexpr uint32_t kS64_T1   = kCoarseTmp8F +  768U;
constexpr uint32_t kS64_T2   = kCoarseTmp8F + 1024U;
constexpr uint32_t kS64_PrA  = kCoarseTmp8F + 1536U;
constexpr uint32_t kS64_PrB  = kCoarseTmp8F + 2048U;
constexpr uint32_t kS64_OutD = kCoarseTmp8F + 2560U;
constexpr uint32_t kS64_OutI = kCoarseTmp8F + 2816U;
constexpr uint32_t kS64_M0   = kCoarseTmp8F + 3072U;
constexpr uint32_t kS64_M1   = kCoarseTmp8F + 3328U;
constexpr uint32_t kS64_Res  = kCoarseTmp8F + 4096U;

static __aicore__ inline void BuildSurv64Masks(
    __ubuf__ int32_t* pI, uint32_t origI, uint32_t q, uint32_t resOff, float rCutSq, float nearTolSq)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    float negRCutSqF = -rCutSq;
    float neg1F = -1.0f;
    int32_t selfKey = static_cast<int32_t>(origI) + int32_t(0x4B000000);
    __ubuf__ uint8_t* pM0U8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + kS64_M0;
    __ubuf__ uint8_t* pM1U8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + kS64_M1;
    __ubuf__ uint8_t* pM2U8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + resOff;
    __ubuf__ float* pSD = pF + (kP2SurvD2 >> 2U) + q * 64U;
    __ubuf__ int32_t* pSJ = pI + (kP2SurvJ >> 2U) + q * 64U;
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vadds(pF + (kS64_T2 >> 2U), pSD, negRCutSqF, 1U, 1U, 1U, 8U, 8U);
    vcmpvs_lt(pM0U8, pSD, rCutSq, 1U, 1U, 1U, 8U, 8U);
    vmuls(pF + (kS64_D2 >> 2U), pSD, neg1F, 1U, 1U, 1U, 8U, 8U);
    vadds(pI + (kS64_T1 >> 2U), pSJ, int32_t(0x4B000000), 1U, 1U, 1U, 8U, 8U);
    vector_dup(pI + (kS64_T0 >> 2U), selfKey, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vabs(pF + (kS64_T2 >> 2U), pF + (kS64_T2 >> 2U), 1U, 1U, 1U, 8U, 8U);
    vcmpv_ne(pM1U8, pF + (kS64_T1 >> 2U), pF + (kS64_T0 >> 2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(pM2U8, pF + (kS64_T2 >> 2U), nearTolSq, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(pM0U8), reinterpret_cast<__ubuf__ uint16_t*>(pM0U8),
         reinterpret_cast<__ubuf__ uint16_t*>(pM1U8), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(pM2U8), reinterpret_cast<__ubuf__ uint16_t*>(pM2U8),
         reinterpret_cast<__ubuf__ uint16_t*>(pM1U8), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void SortAndStoreSurv64(
    __ubuf__ int32_t* pI, uint32_t actBuf, uint32_t K, uint32_t q, uint32_t resOff, float tieTol)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ uint8_t* pM0U8 = reinterpret_cast<__ubuf__ uint8_t*>(pI) + kS64_M0;
    __ubuf__ float* pPrAF = pF + (kS64_PrA >> 2U);
    __ubuf__ float* pOutDF = pF + (kS64_OutD >> 2U);
    __ubuf__ uint32_t* pOutDU = pU + (kS64_OutD >> 2U);
    __ubuf__ uint32_t* pPrBU = pU + (kS64_PrB >> 2U);
    float neg1F = -1.0f;
    set_cmpmask(pF + ((kCoarseMask + 512U) >> 2U));
    vsel(pF + (kS64_D2 >> 2U), pF + (kS64_D2 >> 2U), pM0U8, 1U, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(pF + ((kCoarseMask + 544U) >> 2U));
    vsel(pF + (kS64_J >> 2U), pF + (kP2SurvJ >> 2U) + q * 64U, pM0U8, 1U, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(pF + ((kCoarseMask + 576U) >> 2U));
    vsel(pF + (kS64_T1 >> 2U), pF + ((kCoarseMask + 256U) >> 2U), pM0U8, 1U, 1U, 1U, 1U, 8U, 0U, 8U, 1U);
    pipe_barrier(PIPE_V);
    vbitsort(pPrAF, pF + (kS64_D2 >> 2U), pU + (kS64_J >> 2U), 2U);
    vcadd(pF + ((resOff + 512U) >> 2U), pF + (kS64_T1 >> 2U), 1U, 1U, 1U, 8U, 0);
    pipe_barrier(PIPE_V);
    __ubuf__ float* aa[4] = { pPrAF, pPrAF + 64U, pPrAF, pPrAF };
    vmrgsort4(pF + (kS64_PrB >> 2U), aa, 32ULL | (32ULL << 16U), 1ULL | (0x3ULL << 8U));
    pipe_barrier(PIPE_V);
    vreducev2(pOutDU, pPrBU, pPrBU, 2U, 1U, 1U, 8U, 0U);
    vreducev2(pU + (kS64_OutI >> 2U), pPrBU, pPrBU, 2U, 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vmuls(pOutDF, pOutDF, neg1F, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsqrt(pOutDF, pOutDF, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    __ubuf__ int32_t* pActJB = pI + (((actBuf == 0U) ? kP2PackJ0 : kP2PackJ1) >> 2U);
    __ubuf__ int32_t* pActDB = pI + (((actBuf == 0U) ? kP2PackD0 : kP2PackD1) >> 2U);
    const uint16_t blkL = static_cast<uint16_t>(K >> 3U);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pActJB + q * K), pI + (kS64_OutI >> 2U), 0, 1U, blkL, 0U, 0U);
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(pActDB + q * K), pOutDF, 0, 1U, blkL, 0U, 0U);
    set_mask_count();
    set_vector_mask(0ULL, 64ULL);
    vreducev2(pU + (kS64_T0 >> 2U), pOutDU, pU + (kP2NextOff >> 2U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vsub(pF + (kS64_T0 >> 2U), pF + (kS64_T0 >> 2U), pOutDF, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(pI) + resOff + 256U, pF + (kS64_T0 >> 2U), tieTol, 1U, 1U, 1U, 8U, 8U);
}

static __aicore__ inline uint32_t HarvestSurv64One(
    __ubuf__ int32_t* pI, uint32_t actBuf, uint32_t K, uint32_t q, uint32_t resOff, uint32_t exWorkCnt)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    __ubuf__ uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    __ubuf__ int32_t* pActNB = pI + (((actBuf == 0U) ? kP2PackN0 : kP2PackN1) >> 2U);
    const uint64_t near64 = reinterpret_cast<__ubuf__ const uint64_t*>(
        reinterpret_cast<__ubuf__ const uint8_t*>(pI) + resOff)[0];
    const uint64_t rawTie = reinterpret_cast<__ubuf__ const uint64_t*>(
        reinterpret_cast<__ubuf__ const uint8_t*>(pI) + resOff + 256U)[0];
    const uint32_t vCnt = static_cast<uint32_t>(static_cast<int32_t>(pF[(resOff + 512U) >> 2U] + 0.5f));
    pActNB[q * 8U] = static_cast<int32_t>((vCnt < K) ? vCnt : K);
    uint64_t ret = 0ULL;
    if (__builtin_expect(near64 != 0ULL, 0)) {
        ret = 0x8000000000000000ULL;
    } else if (vCnt >= 2U) {
        const uint32_t allLim = (vCnt - 1U < 63U) ? (vCnt - 1U) : 63U;
        const uint32_t cutLim = (allLim < K) ? allLim : K;
        const uint64_t allTie = (rawTie & 0x7FFFFFFFFFFFFFFFULL) & ((1ULL << allLim) - 1ULL);
        const uint64_t cutTie = allTie & ((cutLim >= 64U) ? ~0ULL : ((1ULL << cutLim) - 1ULL));
        if (__builtin_expect(cutTie != 0ULL, 0)) {
            ret = (K < 64U && ((allTie & (1ULL << (K - 1U))) != 0ULL)) ? 0x8000000000000000ULL : allTie;
        }
    }
    if (__builtin_expect(ret != 0ULL, 0)) {
        pPackU[256U + exWorkCnt * 2U + 0U] = q;
        if (ret == 0x8000000000000000ULL) {
            pPackU[256U + exWorkCnt * 2U + 1U] = 4U;
        } else {
            pPackU[256U + exWorkCnt * 2U + 1U] = 1U;
            reinterpret_cast<__ubuf__ uint64_t*>(pPackU + 320U)[exWorkCnt] = ret;
        }
        ++exWorkCnt;
    }
    return exWorkCnt;
}

// Batched pure-UB 64-slot vector evaluator for all queries in a slab with 32 <= survCnt <= 63
static __aicore__ NL_CELL_WARM_FN uint32_t EvalSurv64BatchCold(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, uint32_t s64Mask,
    uint32_t packedCfg, uint32_t actGmQBase, float rCutSq, float nearTolSq)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t K = packedCfg & 0xFFU;
    const uint32_t actBuf = (packedCfg >> 8U) & 1U;
    const bool actUseGmOrig = ((packedCfg >> 9U) & 1U) != 0U;
    uint32_t exWorkCnt = (packedCfg >> 16U) & 0xFFU;
    const uint32_t actQDelta = (packedCfg >> 24U) & 7U;
    const float tieTol = pF[101];
    (void)idxBAddr;
    (void)actGmQBase;
    const uint32_t actOrigOff = actUseGmOrig ? ((actBuf << 5U) + actQDelta) : ((actBuf == 0U) ? 208U : 224U);
    __ubuf__ uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    uint32_t m = s64Mask;
    uint32_t sIdx = 0U;
    #pragma clang loop unroll(disable)
    while (m != 0U) {
        const uint32_t q = static_cast<uint32_t>(__builtin_ctz(m));
        m &= (m - 1U);
        const uint32_t resOff = kS64_Res + sIdx * 768U;
        BuildSurv64Masks(pI, pPackU[actOrigOff + q], q, resOff, rCutSq, nearTolSq);
        SortAndStoreSurv64(pI, actBuf, K, q, resOff, tieTol);
        ++sIdx;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    m = s64Mask;
    sIdx = 0U;
    #pragma clang loop unroll(disable)
    while (m != 0U) {
        const uint32_t q = static_cast<uint32_t>(__builtin_ctz(m));
        m &= (m - 1U);
        exWorkCnt = HarvestSurv64One(pI, actBuf, K, q, kS64_Res + sIdx * 768U, exWorkCnt);
        ++sIdx;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    return exWorkCnt;
}

static __aicore__ inline bool RunOvVecForQuery(
    __ubuf__ int32_t* pI, uint32_t origI, float qx, float qy, float qz,
    uint32_t actBuf, uint32_t q, uint32_t K, uint32_t cCap,
    float rCutSqF, float nearTol, float nearTolSqF)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    const uint8_t cReps8 = static_cast<uint8_t>(cCap >> 6U);
    set_vector_mask(~0ULL, ~0ULL);
    ComputeOvAxisD2(pF, 0U, qx, cReps8);
    ComputeOvAxisD2(pF, 1U, qy, cReps8);
    ComputeOvAxisD2(pF, 2U, qz, cReps8);
    BuildOvMasksAndSort(pI, origI, rCutSqF, nearTolSqF, cCap);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    return HarvestOvRow(pI, actBuf, q, K, cCap >> 6U, nearTol);
}

static __aicore__ inline bool EnsureOvQueryWindow(
    __ubuf__ int32_t* pI, GM_ADDR idxBAddr, GM_ADDR distBAddr, const OvGridMeta& g,
    bool actUseGmOrig, uint32_t gmQIdx, float qz, int32_t& prevCzQ, uint32_t& cCap)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __gm__ const int32_t* gmCellHead = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + g.offCellHead;
    const uint32_t myColHeadOff = static_cast<uint32_t>((g.actCx * g.gy + g.actCy) * g.gz);
    const int32_t czQ = ResolveOvQueryCellZ(pF, gmCellHead, myColHeadOff, g.gz, actUseGmOrig, gmQIdx, qz);
    if (czQ == prevCzQ) return true;
    cCap = LoadOvCandWindow(pI, idxBAddr, distBAddr, PackOvZWindow(czQ, g.gz));
    if (cCap == 0U) { prevCzQ = -1; return false; }
    prevCzQ = czQ;
    return true;
}

static __aicore__ inline uint32_t EvalOverflowSlabLoop(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    const OvGridMeta& g, uint32_t packedCfg, uint32_t actGmQBase, float rCut, uint32_t cCap)
{
    __ubuf__ uint32_t* pPackU = reinterpret_cast<__ubuf__ uint32_t*>(pI) + (kP2PackMeta >> 2U);
    __gm__ const int32_t* gmSortedJ = reinterpret_cast<__gm__ const int32_t*>(idxBAddr) + g.offSortedJ;
    __gm__ const float* gmPos = reinterpret_cast<__gm__ const float*>(posBAddr);
    const uint32_t K = packedCfg & 0xFFU, actBuf = (packedCfg >> 8U) & 1U;
    const bool actUseGmOrig = ((packedCfg >> 9U) & 1U) != 0U, slabLoaded = (cCap != 0U);
    const uint32_t ovStart = (packedCfg >> 16U) & 0xFFU, actQ = (packedCfg >> 24U) & 0xFFU;
    const float rCutSqF = rCut * rCut, nearTol = (rCut * 3.5e-7f > 1.8e-6f) ? (rCut * 3.5e-7f) : 1.8e-6f;
    const float nearTolSqF = 2.0f * rCut * nearTol + 1.0e-5f;
    int32_t prevCzQ = -1;
    bool needSVSync = false;
    uint32_t fallbackMask = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t q = ovStart; q < actQ; ++q) {
        if (needSVSync) {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            needSVSync = false;
        }
        const uint32_t origI = actUseGmOrig ? static_cast<uint32_t>(gmSortedJ[actGmQBase + q])
                                            : pPackU[((actBuf == 0U) ? 208U : 224U) + q];
        const float qx = gmPos[origI * 3U], qy = gmPos[origI * 3U + 1U], qz = gmPos[origI * 3U + 2U];
        if (!slabLoaded && !EnsureOvQueryWindow(pI, idxBAddr, distBAddr, g, actUseGmOrig, actGmQBase + q, qz, prevCzQ, cCap)) {
            fallbackMask |= (1U << q); continue;
        }
        needSVSync = true;
        if (!RunOvVecForQuery(pI, origI, qx, qy, qz, actBuf, q, K, cCap, rCutSqF, nearTol, nearTolSqF)) {
            fallbackMask |= (1U << q);
        }
    }
    return fallbackMask;
}

// Cold pure-vector overflow evaluator (ortho): handles both slab-shared (cN <= 512) and merged-slab overflow (cN > 512)
static __aicore__ __attribute__((noinline, minsize)) uint32_t EvalOverflowSlabVecCold(
    __ubuf__ int32_t* pI, GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t packedCfg, uint32_t actGmQBase, float rCut)
{
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(pI);
    __ubuf__ uint32_t* pU = reinterpret_cast<__ubuf__ uint32_t*>(pI);
    const uint32_t ovStart = (packedCfg >> 16U) & 0xFFU, actQ = (packedCfg >> 24U) & 0xFFU;
    const uint32_t fullMask = (((actQ >= 32U) ? ~0U : ((1U << actQ) - 1U)) & ~((1U << ovStart) - 1U));
    if (pF[9] <= 0.5f || ovStart >= actQ) return fullMask;
    __ubuf__ uint32_t* pPackU = pU + (kP2PackMeta >> 2U);
    const OvGridMeta g = ReadOvGridMeta(pU);
    const uint32_t initWin = (pPackU[242U] & 0x3FU) | ((pPackU[243U] & 0x3FU) << 6U)
                           | ((pPackU[244U] & 0x3FU) << 12U) | ((pPackU[245U] & 0x3FU) << 18U);
    const uint32_t cCap = LoadOvCandWindow(pI, idxBAddr, distBAddr, initWin);
    const uint32_t fallbackMask = EvalOverflowSlabLoop(
        pI, posBAddr, idxBAddr, distBAddr, g, packedCfg, actGmQBase, rCut, cCap);
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    return CommitOvFallbackMask(pU, fallbackMask);
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc

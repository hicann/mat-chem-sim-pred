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
#include "common_utils.h"

namespace NsNeighborListPbc {
namespace NsFallback {

constexpr uint32_t kFbPos     = 512U;
constexpr uint32_t kFbOutBoth = 3584U;
constexpr uint32_t kFbNum     = 4608U;

__aicore__ inline void FbScanSourceRange(
    __ubuf__ float* pF, __ubuf__ int32_t* pI, GM_ADDR posBAddr,
    uint32_t N, uint32_t origI, float qx, float qy, float qz, DfPair rCutSqDf,
    uint32_t cLen, bool hasPrev, float prevD, int32_t prevJ, uint32_t& chunkCnt)
{
    __ubuf__ float* pPos = pF + (kFbPos >> 2U);
    __ubuf__ float* pOutDist = pF + (kFbOutBoth >> 2U);
    __ubuf__ int32_t* pOutIdx = pI + (kFbOutBoth >> 2U) + 128U;
    #pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < N; s += 256U) {
        const uint32_t pLen = ((N - s) < 256U) ? (N - s) : 256U;
        AscendC::PipeBarrier<PIPE_ALL>();
        LoadGmPadPtr(pI + (kFbPos >> 2U), posBAddr + static_cast<uint64_t>(s) * 12ULL, 0U, pLen * 3U, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < pLen; ++p) {
            const uint32_t gJ = s + p;
            if (gJ == origI) continue;
            float d32 = 0.0f;
            const bool hit = EvalExactPairPtr(
                pF, pF[9] > 0.5f, pF[0], pF[4], pF[8], pF[16], pF[20], pF[24],
                qx, qy, qz, pPos[p * 3U + 0U], pPos[p * 3U + 1U], pPos[p * 3U + 2U], rCutSqDf, d32);
            if (!hit) continue;
            const int32_t gJi = static_cast<int32_t>(gJ);
            if (!hasPrev || (d32 > prevD) || (d32 == prevD && gJi > prevJ)) {
                InsertTopKPtr(pOutDist, pOutIdx, chunkCnt, cLen, d32, gJi);
            }
        }
    }
}

__aicore__ inline uint32_t FbEvalQueryRow(
    __ubuf__ float* pF, __ubuf__ int32_t* pI,
    const AscendC::LocalTensor<float>& ubOutDist, const AscendC::LocalTensor<int32_t>& ubOutIdx,
    GM_ADDR posBAddr, GM_ADDR idxBAddr, GM_ADDR distBAddr,
    uint32_t N, uint32_t K, uint32_t origI, bool hasValidCut, DfPair rCutSqDf)
{
    constexpr float kPosInf = __builtin_inff();
    const uint64_t rowBaseBytes = static_cast<uint64_t>(origI) * static_cast<uint64_t>(K) * 4ULL;
    __ubuf__ float* pPos = pF + (kFbPos >> 2U);
    __ubuf__ float* pOutDist = pF + (kFbOutBoth >> 2U);
    __ubuf__ int32_t* pOutIdx = pI + (kFbOutBoth >> 2U) + 128U;
    float qx = 0.0f, qy = 0.0f, qz = 0.0f;
    if (hasValidCut) {
        AscendC::PipeBarrier<PIPE_ALL>();
        LoadGmPadPtr(pI + (kFbPos >> 2U), posBAddr + static_cast<uint64_t>(origI) * 12ULL, 0U, 3U, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        qx = pPos[0U]; qy = pPos[1U]; qz = pPos[2U];
    }
    uint32_t totalCnt = 0U;
    bool hasPrev = false, doneScan = !hasValidCut, outIsEmpty = false;
    float prevD = 0.0f; int32_t prevJ = -1;
    #pragma clang loop unroll(disable)
    for (uint32_t kOff = 0U; kOff < K; kOff += 128U) {
        const uint32_t cLen = ((K - kOff) < 128U) ? (K - kOff) : 128U;
        if (!outIsEmpty) {
            AscendC::PipeBarrier<PIPE_ALL>(); AscendC::ResetMask();
            VecDupF(ubOutDist, kPosInf, 2U); VecDupI(ubOutIdx, -1, 2U);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }
        uint32_t chunkCnt = 0U;
        if (!doneScan) {
            FbScanSourceRange(pF, pI, posBAddr, N, origI, qx, qy, qz, rCutSqDf, cLen, hasPrev, prevD, prevJ, chunkCnt);
            totalCnt += chunkCnt;
            if (chunkCnt == cLen && (kOff + cLen) < K) {
                prevD = pOutDist[cLen - 1U]; prevJ = pOutIdx[cLen - 1U]; hasPrev = true;
            } else {
                doneScan = true;
            }
        }
        outIsEmpty = (chunkCnt == 0U);
        const uint64_t chunkByteOff = rowBaseBytes + static_cast<uint64_t>(kOff) * 4ULL;
        AscendC::PipeBarrier<PIPE_ALL>();
        StoreGmBytePtr(distBAddr + chunkByteOff, 0U, pI + (kFbOutBoth >> 2U), cLen);
        StoreGmBytePtr(idxBAddr + chunkByteOff, 0U, pOutIdx, cLen);
    }
    return totalCnt;
}

__aicore__ inline void RunCellLargeFallback(
    GM_ADDR posAddr, GM_ADDR boxAddr, GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr,
    uint32_t B, uint32_t N, uint32_t K, float rCut, uint32_t blockNum)
{
    const uint32_t safeBlocks = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t qStepAln8 = (((N + safeBlocks - 1U) / safeBlocks) + 7U) & ~7U;
    const uint32_t qStart = blkIdx * qStepAln8;
    const uint32_t qEnd = (qStart < N) ? (((qStart + qStepAln8) < N) ? (qStart + qStepAln8) : N) : qStart;
    if (qStart >= qEnd) return;
    AscendC::LocalTensor<int32_t> ubMetaI(AscendC::TPosition::VECCALC, kOffMeta, 128U);
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(ubMetaI.GetPhyAddr());
    __ubuf__ int32_t* pI = reinterpret_cast<__ubuf__ int32_t*>(ubMetaI.GetPhyAddr());
    AscendC::LocalTensor<int32_t> ubOutBothI(AscendC::TPosition::VECCALC, kFbOutBoth, 256U);
    AscendC::LocalTensor<float> ubOutDist = ubOutBothI[0].ReinterpretCast<float>();
    AscendC::LocalTensor<int32_t> ubOutIdx = ubOutBothI[128];
    const bool hasValidCut = (rCut > 0.0f && N > 1U && K > 0U);
    const DfPair rCutSqDf = hasValidCut ? DfTwoProd(rCut, rCut) : DfMake(0.0f, 0.0f);
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0U; b < B; ++b) {
        GM_ADDR posBAddr = posAddr + static_cast<uint64_t>(b) * static_cast<uint64_t>(N) * 12ULL;
        GM_ADDR idxBAddr = idxAddr + static_cast<uint64_t>(b) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * 4ULL;
        GM_ADDR distBAddr = distAddr + static_cast<uint64_t>(b) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * 4ULL;
        GM_ADDR numBAddr = numAddr + static_cast<uint64_t>(b) * static_cast<uint64_t>(N) * 4ULL;
        if (hasValidCut) {
            AscendC::PipeBarrier<PIPE_ALL>();
            LoadGmPadPtr(pI, boxAddr + static_cast<uint64_t>(b) * 36ULL, 0U, 9U, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            ComputeBoxMetaPtr(pF, rCut);
        }
        #pragma clang loop unroll(disable)
        for (uint32_t qBase = qStart; qBase < qEnd; qBase += 64U) {
            const uint32_t qChunk = ((qEnd - qBase) < 64U) ? (qEnd - qBase) : 64U;
            #pragma clang loop unroll(disable)
            for (uint32_t q = 0U; q < qChunk; ++q) {
                pI[(kFbNum >> 2U) + q] = static_cast<int32_t>(FbEvalQueryRow(
                    pF, pI, ubOutDist, ubOutIdx, posBAddr, idxBAddr, distBAddr, N, K, qBase + q, hasValidCut, rCutSqDf));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreGmBytePtr(numBAddr, qBase, pI + (kFbNum >> 2U), qChunk);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace NsFallback
}  // namespace NsNeighborListPbc

#ifndef NL_OPP_BUILD
__global__ __vector__ __attribute__((minsize)) void neighbor_list_cell_fallback_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t B, uint32_t N, uint32_t K, float r_cut, uint32_t blockNum)
{
    set_mask_norm();
    NsNeighborListPbc::NsFallback::RunCellLargeFallback(pos, box, idx, dist, num, B, N, K, r_cut, blockNum);
}

namespace NsNeighborListPbc {

inline void LaunchCellFallbackKernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t B, uint32_t N, uint32_t K, float r_cut, uint32_t blockNum, aclrtStream stream)
{
    neighbor_list_cell_fallback_kernel<<<blockNum, nullptr, stream>>>(
        pos, box, idx, dist, num, B, N, K, r_cut, blockNum);
}

}  // namespace NsNeighborListPbc
#endif  // NL_OPP_BUILD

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

__aicore__ NL_CELL_HOT_INLINE inline void RunCellUnifiedCore(
    GM_ADDR posAddr, GM_ADDR boxAddr, GM_ADDR idxAddr, GM_ADDR distAddr,
    GM_ADDR numAddr, uint32_t B, uint64_t packedNR, uint32_t packedBase)
{
    const uint32_t N = static_cast<uint32_t>(packedNR >> 32U);
    const uint32_t K = packedBase & 0xFFU;
    const uint32_t blockNum = (packedBase >> 8U) & 0x3FU;
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    __ubuf__ int32_t* pI = UbPtr<int32_t>(0U);
    __ubuf__ float* pF = UbPtr<float>(0U);
    __ubuf__ uint32_t* pU = UbPtr<uint32_t>(0U);
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0U; b < B; ++b) {
        const uint64_t bN = static_cast<uint64_t>(b) * static_cast<uint64_t>(N);
        const uint64_t bNK4 = bN * static_cast<uint64_t>(K) * 4ULL;
        GM_ADDR posBAddr = posAddr + bN * 12ULL;
        GM_ADDR boxBAddr = boxAddr + static_cast<uint64_t>(b) * 36ULL;
        GM_ADDR idxBAddr = idxAddr + bNK4;
        GM_ADDR distBAddr = distAddr + bNK4;
        GM_ADDR numBAddr = numAddr + bN * 4ULL;
        PrepareBatchCellCold(pI, posBAddr, boxBAddr, idxBAddr, distBAddr, packedNR, packedBase);
        const uint32_t flags = pU[119];
        const float rCut = pF[104];
        const uint32_t finCfg = (blkIdx & 0x3FU) | ((blockNum & 0x3FU) << 6U) | ((K & 0xFFU) << 12U) | (((flags >> 1U) & 1U) << 20U);
        if (__builtin_expect((flags & 1U) == 0U, 0)) {
            RunNoCellFallbackCold(pI, posBAddr, idxBAddr, distBAddr, numBAddr, finCfg, rCut);
            continue;
        }
        RunCellStage2Once(posBAddr, idxBAddr, distBAddr, numBAddr, K);
        FinishPass0AndSpillCold(pI, posBAddr, idxBAddr, distBAddr, numBAddr, finCfg, rCut);
    }
}

} // namespace NsCellLarge
} // namespace NsNeighborListPbc

__global__ __vector__ NL_CELL_HOT_KERN void neighbor_list_cell_unified_kernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    uint32_t B, uint64_t packedNR, uint32_t packedBase)
{
    AscendC::ICachePreLoad(int64_t(2));
    set_mask_norm();
    NsNeighborListPbc::NsCellLarge::RunCellUnifiedCore(pos, box, idx, dist, num, B, packedNR, packedBase);
}

namespace NsNeighborListPbc {

inline bool TryCellMaxCellsForDiv(uint32_t N, uint32_t K, uint32_t blockNum, uint32_t tryCap)
{
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint64_t safeK = (K > 0U) ? static_cast<uint64_t>(K) : 1ULL;
    const uint64_t kDenMax = (K > 1U) ? static_cast<uint64_t>(K - 1U) : 1ULL;
    const uint32_t maxCAln = (tryCap + 63U) & ~63U, nAln = (N + blockNum * 8U + 63U) & ~63U;
    const uint32_t aPerCore = (((N + safeBlk - 1U) / safeBlk) + 7U) & ~7U;
    const uint32_t aStride = (aPerCore + blockNum * 8U + 63U) & ~63U;
    const uint64_t totalCap64 = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint64_t tailCidCapMax = (((2ULL * nAln + maxCAln + 128ULL + kDenMax - 1ULL) / kDenMax) + 256ULL) & ~63ULL;
    const uint64_t needTailIdxMax = 2ULL * nAln + maxCAln + 64ULL + tailCidCapMax;
    if (aPerCore > 3072U || aStride > 3584U || totalCap64 <= needTailIdxMax || totalCap64 <= 2ULL * nAln) {
        return false;
    }
    const uint64_t offTailIdxMin = (totalCap64 - needTailIdxMax) & ~7ULL;
    const uint64_t offTailDistMin = (totalCap64 - 2ULL * nAln) & ~7ULL;
    const uint64_t minTailOff = (offTailIdxMin < offTailDistMin) ? offTailIdxMin : offTailDistMin;
    const uint64_t rawTailRowsMax = (totalCap64 - minTailOff + safeK - 1ULL) / safeK;
    const uint64_t qSafeEndMin = (rawTailRowsMax < N) ? ((N - rawTailRowsMax) & ~7ULL) : 0ULL;
    const uint64_t tailRowsMax = N - qSafeEndMin;
    const uint64_t tailStepMax = (((tailRowsMax + safeBlk - 1ULL) / safeBlk) + 7ULL) & ~7ULL;
    const uint64_t idxScratchMax = static_cast<uint64_t>(blockNum) * (144ULL + aStride);
    const uint64_t distScratchMax = 3ULL * static_cast<uint64_t>(blockNum) * aStride;
    return offTailIdxMin != 0ULL && offTailDistMin != 0ULL && qSafeEndMin != 0ULL
        && tailRowsMax <= tailCidCapMax && tailStepMax <= 128ULL && (tailStepMax * K) <= 6144ULL
        && idxScratchMax <= qSafeEndMin * K && distScratchMax <= qSafeEndMin * K;
}

inline bool TrySelectCellMaxCellsCap(uint32_t N, uint32_t K, uint32_t blockNum, uint32_t& maxCellsCap)
{
    constexpr uint32_t kDivs[2] = {4U, 7U};
    const uint32_t tileCap = (blockNum * 640U < 24576U) ? (blockNum * 640U) : 24576U;
    for (uint32_t di = 0U; di < 2U; ++di) {
        const uint32_t rawCap = N / kDivs[di];
        const uint32_t tryCap = (rawCap < 1U) ? 1U : ((rawCap > tileCap) ? tileCap : rawCap);
        if (TryCellMaxCellsForDiv(N, K, blockNum, tryCap)) {
            maxCellsCap = tryCap;
            return true;
        }
    }
    return false;
}

inline void LaunchCellLargeKernel(
    GM_ADDR pos, GM_ADDR box, GM_ADDR idx, GM_ADDR dist, GM_ADDR num,
    int64_t B64, int64_t N64, int64_t K64, float r_cut, int64_t maxAiv, aclrtStream stream)
{
    int64_t needBlocks = (B64 * N64 + 63LL) / 64LL;
    if (needBlocks < 1LL) needBlocks = 1LL;
    int64_t blockNum64 = (needBlocks < maxAiv) ? needBlocks : maxAiv;
    if (blockNum64 < 1LL) blockNum64 = 1LL;
    if (blockNum64 > 40LL) blockNum64 = 40LL;
    const uint32_t B = static_cast<uint32_t>(B64), N = static_cast<uint32_t>(N64);
    const uint32_t K = static_cast<uint32_t>(K64), blockNum = static_cast<uint32_t>(blockNum64);
    const bool eligible = (B > 0U) && (N > 1U) && (r_cut > 0.0f) && (K >= 8U) && (K <= 64U) && ((K & 7U) == 0U) && (blockNum <= 40U);
    uint32_t maxCellsCap = 1U;
    if (eligible && TrySelectCellMaxCellsCap(N, K, blockNum, maxCellsCap) && maxCellsCap <= 65535U) {
        const uint32_t packedBase = (K & 0xFFU) | ((blockNum & 0x3FU) << 8U) | (maxCellsCap << 16U);
        uint32_t rCutBits = 0U;
        __builtin_memcpy(&rCutBits, &r_cut, 4U);
        neighbor_list_cell_unified_kernel<<<blockNum, nullptr, stream>>>(
            pos, box, idx, dist, num, B, (static_cast<uint64_t>(N) << 32U) | static_cast<uint64_t>(rCutBits), packedBase);
    } else {
        LaunchCellFallbackKernel(pos, box, idx, dist, num, B, N, K, r_cut, blockNum, stream);
    }
}

} // namespace NsNeighborListPbc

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

namespace NsDirectTile {

__aicore__ inline void TilePackSortInputs(
    uint64_t ubBase, const DsQueue* q, const uint16_t* sOff, uint32_t totalSort,
    uint32_t& svByteOff, uint32_t& siByteOff)
{
    uint8_t repTot = static_cast<uint8_t>((totalSort + 63U) >> 6U);
    __ubuf__ float* negD32 = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ int32_t* pJI = UbPtr<int32_t>(ubBase, WsOff(6));
    __ubuf__ float* svBase = UbPtr<float>(ubBase, svByteOff);
    __ubuf__ int32_t* siBase = UbPtr<int32_t>(ubBase, siByteOff);
    vector_dup(svBase, -__builtin_inff(), repTot, 1U, 1U, 8U, 8U);
    vector_dup(siBase, static_cast<int32_t>(-1), repTot, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_mask_count();
    uint32_t prevMa = 0U;
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t ma = q->ma[di];
        if (ma != prevMa) {
            set_vector_mask(0ULL, static_cast<uint64_t>(ma));
            prevMa = ma;
        }
        uint32_t off = q->off[di];
        uint32_t dst = sOff[di];
        vadds(svBase + dst, negD32 + off, 0.0f, 1U, 1U, 1U, 8U, 8U);
        vadds(siBase + dst, pJI + off, static_cast<int32_t>(0), 1U, 1U, 1U, 8U, 8U);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void TileMergeSorted(
    const AscendC::LocalTensor<uint8_t>& root, int32_t nDS, const uint16_t* sOff, const uint8_t* sMs)
{
    auto ltPropB = MakeView<float>(root, WsOff(12));
    auto ltPropA = MakeView<float>(root, WsOff(16));
    uint16_t lens2[4] = {32U, 32U, 0U, 0U};
    uint16_t lens3[4] = {32U, 32U, 32U, 0U};
    uint16_t lens4[4] = {32U, 32U, 32U, 32U};
    AscendC::MrgSort4Info info2(lens2, false, 0b0011U, 1U);
    AscendC::MrgSort4Info info3(lens3, false, 0b0111U, 1U);
    bool anyMerged = false;
    int32_t k = 0;
    while (k < nDS) {
        uint32_t ms = sMs[k];
        if (ms <= 32U) {
            ++k;
            continue;
        }
        anyMerged = true;
        uint32_t po = static_cast<uint32_t>(sOff[k]) * 2U;
        if (ms == 64U) {
            AscendC::MrgSortSrcList<float> src(ltPropB[po], ltPropB[po + 64U], ltPropB[po], ltPropB[po]);
            AscendC::MrgSort<float>(ltPropA[po], src, info2);
            ++k;
        } else if (ms == 96U) {
            AscendC::MrgSortSrcList<float> src(ltPropB[po], ltPropB[po + 64U], ltPropB[po + 128U], ltPropB[po]);
            AscendC::MrgSort<float>(ltPropA[po], src, info3);
            ++k;
        } else {
            int32_t run = 1;
            while (k + run < nDS && sMs[k + run] == 128U) {
                ++run;
            }
            AscendC::MrgSortSrcList<float> src(ltPropB[po], ltPropB[po + 64U], ltPropB[po + 128U], ltPropB[po + 192U]);
            AscendC::MrgSort4Info info4(lens4, false, 0b1111U, static_cast<uint16_t>(run));
            AscendC::MrgSort<float>(ltPropA[po], src, info4);
            k += run;
        }
    }
    if (anyMerged) {
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void TileExtractContig(
    uint64_t ubBase, const DsQueue* q, uint32_t firstMs, uint32_t totalSort, uint32_t K_ub)
{
    __ubuf__ float* oDistBase = UbPtr<float>(ubBase, OFF_OUT_DIST);
    __ubuf__ int32_t* oIdxBase = UbPtr<int32_t>(ubBase, OFF_OUT_IDX);
    __ubuf__ uint32_t* pSrcAll = UbPtr<uint32_t>(ubBase, (firstMs <= 32U) ? WsOff(12) : WsOff(16));
    __ubuf__ float* extD = UbPtr<float>(ubBase, WsOff(20));
    __ubuf__ int32_t* extI = UbPtr<int32_t>(ubBase, WsOff(22));
    uint16_t extReps = static_cast<uint16_t>(totalSort >> 5U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(extD), pSrcAll, pSrcAll, extReps, 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(extI), pSrcAll, pSrcAll, extReps, 1U, 2U, 8U, 0U);

    uint32_t r0 = q->rows[0];
    uint8_t dstRS = static_cast<uint8_t>(K_ub >> 3U);
    uint8_t srcRS = static_cast<uint8_t>(firstMs >> 3U);
    if (firstMs < K_ub) {
        uint64_t fullK = (K_ub == 64U) ? ~0ULL : ((1ULL << K_ub) - 1ULL);
        uint64_t padM = fullK & ~((1ULL << firstMs) - 1ULL);
        set_vector_mask(0ULL, padM);
        vector_dup(oDistBase + r0 * K_ub, __builtin_inff(), static_cast<uint8_t>(q->nDS), 1U, 1U, dstRS, dstRS);
        vector_dup(oIdxBase + r0 * K_ub, static_cast<int32_t>(-1),
                   static_cast<uint8_t>(q->nDS), 1U, 1U, dstRS, dstRS);
        set_vector_mask(~0ULL, ~0ULL);
    }
    pipe_barrier(PIPE_V);
    uint32_t extN = (firstMs < K_ub) ? firstMs : K_ub;
    uint64_t km = (extN == 64U) ? ~0ULL : ((1ULL << extN) - 1ULL);
    set_vector_mask(0ULL, km);
    vmuls(oDistBase + r0 * K_ub, extD, -1.0f, static_cast<uint8_t>(q->nDS), 1U, 1U, dstRS, srcRS);
    vadds(oIdxBase + r0 * K_ub, extI, static_cast<int32_t>(0), static_cast<uint8_t>(q->nDS), 1U, 1U, dstRS, srcRS);
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void TileExtractGeneral(
    uint64_t ubBase, const DsQueue* q, const uint16_t* sOff, const uint8_t* sMs, uint32_t K_ub)
{
    __ubuf__ float* oDistBase = UbPtr<float>(ubBase, OFF_OUT_DIST);
    __ubuf__ int32_t* oIdxBase = UbPtr<int32_t>(ubBase, OFF_OUT_IDX);
    __ubuf__ float* propABase = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* propBBase = UbPtr<float>(ubBase, WsOff(12));
    set_mask_count();
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t ms = sMs[di];
        uint32_t extOut = (ms < K_ub) ? ms : K_ub;
        uint32_t r = q->rows[di];
        if (ms < K_ub) {
            set_vector_mask(0ULL, static_cast<uint64_t>(K_ub - ms));
            vector_dup(oDistBase + r * K_ub + ms, __builtin_inff(), 1U, 1U, 1U, 8U, 8U);
            vector_dup(oIdxBase + r * K_ub + ms, static_cast<int32_t>(-1), 1U, 1U, 1U, 8U, 8U);
        }
        uint32_t po = static_cast<uint32_t>(sOff[di]) * 2U;
        __ubuf__ uint32_t* pSrc = reinterpret_cast<__ubuf__ uint32_t*>((ms <= 32U ? propBBase : propABase) + po);
        set_vector_mask(0ULL, static_cast<uint64_t>(extOut * 2U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oDistBase + r * K_ub), pSrc, pSrc, 1U, 1U, 1U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oIdxBase + r * K_ub), pSrc, pSrc, 1U, 1U, 2U, 8U, 0U);
    }
    pipe_barrier(PIPE_V);
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t ms = sMs[di];
        uint32_t extOut = (ms < K_ub) ? ms : K_ub;
        uint32_t r = q->rows[di];
        set_vector_mask(0ULL, static_cast<uint64_t>(extOut));
        vmuls(oDistBase + r * K_ub, oDistBase + r * K_ub, -1.0f, 1U, 1U, 1U, 8U, 8U);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void TileCountValidDS(uint64_t ubBase, const DsQueue* q, uint32_t K)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    __ubuf__ uint64_t* pMk64 = UbPtr<uint64_t>(ubBase, OFF_AUX_MASK);
    __ubuf__ int32_t* pNum = UbPtr<int32_t>(ubBase, OFF_OUT_NUM);
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t rem = q->M[di];
        uint32_t pos = q->off[di];
        uint32_t cnt = 0U;
        while (rem > 0U) {
            uint32_t wIdx = pos >> 6U;
            uint32_t bOff = pos & 63U;
            uint32_t take = 64U - bOff;
            if (take > rem) { take = rem; }
            uint64_t m = (take == 64U) ? ~0ULL : ((1ULL << take) - 1ULL);
            cnt += static_cast<uint32_t>(bcnt1((pMk64[wIdx] >> bOff) & m));
            pos += take;
            rem -= take;
        }
        pNum[q->rows[di]] = static_cast<int32_t>((cnt < K) ? cnt : K);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((noinline)) void SortAndExtractDS(
    const AscendC::LocalTensor<uint8_t>& root, uint64_t ubBase, const DsQueue* q, uint32_t K, uint32_t K_ub)
{
    const int32_t nDS = q->nDS;
    uint16_t sOff[T_MAX];
    uint8_t sMs[T_MAX];
    uint32_t totalSort = 0U, firstMs = 0U;
    bool allAligned32 = true, allSameMs = true, contigRows = true;
    for (int32_t di = 0; di < nDS; ++di) {
        uint32_t M = q->M[di];
        uint32_t ms = (M <= 32U) ? 32U : ((M <= 64U) ? 64U : ((M <= 96U) ? 96U : 128U));
        if (q->ma[di] != ms || q->off[di] != totalSort) { allAligned32 = false; }
        if (di == 0) {
            firstMs = ms;
        } else {
            if (ms != firstMs) { allSameMs = false; }
            if (q->rows[di] != q->rows[di - 1] + 1U) { contigRows = false; }
        }
        sOff[di] = static_cast<uint16_t>(totalSort);
        sMs[di] = static_cast<uint8_t>(ms);
        totalSort += ms;
    }
    uint32_t svByteOff = WsOff(3), siByteOff = WsOff(6);
    if (!allAligned32) {
        svByteOff = WsOff(7);
        siByteOff = WsOff(9);
        TilePackSortInputs(ubBase, q, sOff, totalSort, svByteOff, siByteOff);
    }
    vbitsort(UbPtr<float>(ubBase, WsOff(12)), UbPtr<float>(ubBase, svByteOff),
             UbPtr<uint32_t>(ubBase, siByteOff), static_cast<uint8_t>(totalSort >> 5U));
    pipe_barrier(PIPE_V);
    TileMergeSorted(root, nDS, sOff, sMs);
    if (allSameMs && contigRows && K_ub <= 64U) {
        TileExtractContig(ubBase, q, firstMs, totalSort, K_ub);
    } else {
        TileExtractGeneral(ubBase, q, sOff, sMs, K_ub);
    }
    TileCountValidDS(ubBase, q, K);
}

} // namespace NsDirectTile

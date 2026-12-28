/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace neighbor_v5 {

static __aicore__ __attribute__((always_inline)) inline void Med128TricDirectBuildMasks(
    int32_t qb, int32_t nPad, int32_t inStride, uint8_t fReps)
{
    using namespace med128_ub;
    static_assert(CMP_EXP + 1024u == W0, "CMP_EXP+CMP_SCR must provide 1024B for 32 rows x 32B");
    int32_t wordsPerRow64 = nPad >> 6;
    const __ubuf__ uint64_t* pSurv64 = UbU64(CMP_SURV);
    const __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    __ubuf__ uint16_t* pValid16 = UbU16(CMP_HALF);
    __ubuf__ uint32_t* pValid32 = UbU32(CMP_HALF);
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < qb; ++q) {
        __ubuf__ uint64_t* pM = UbU64(CMP_EXP + static_cast<uint32_t>(q) * 32u);
        pM[0] = pSurv64[q * wordsPerRow64];
        if (wordsPerRow64 > 1) pM[1] = pSurv64[q * 2 + 1];
        int32_t vc = rowVCnt[q];
        if (inStride == 16) {
            pValid16[q] = (vc >= 16) ? static_cast<uint16_t>(0xFFFFu) : static_cast<uint16_t>((1u << vc) - 1u);
        } else {
            pValid32[q] = (vc >= 32) ? 0xFFFFFFFFu : ((1u << vc) - 1u);
        }
    }
    if (inStride == 16) {
        int32_t pad16 = static_cast<int32_t>(fReps) * 4;
#pragma clang loop unroll(disable)
        for (int32_t q = qb; q < pad16; ++q) pValid16[q] = 0u;
    } else {
        int32_t pad32 = static_cast<int32_t>(fReps) * 2;
#pragma clang loop unroll(disable)
        for (int32_t q = qb; q < pad32; ++q) pValid32[q] = 0u;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void Med128TricDirectGatherPairs(
    int32_t iBase, int32_t qb, int32_t nPad, int32_t inStride, uint8_t fReps)
{
    using namespace med128_ub;
    const __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    set_mask_norm();
    ResetMaskAll();
    vector_dup(UbI32(RF_FJ), 0, fReps, 1, 1, 8, 8);
    vadds(UbI32(RF_A0), UbI32(IDX_I32), iBase, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(UbU32(RF_A1), UbU32(RF_A0), 1, 8, static_cast<uint8_t>((qb + 7) >> 3));
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nPad));
    uint32_t rowByteStride = static_cast<uint32_t>(inStride) * 4u;
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < qb; ++q) {
        if (rowVCnt[q] <= 0) continue;
        vreducev2(UbU32(RF_FJ + static_cast<uint32_t>(q) * rowByteStride),
                  UbU32(IDX_I32), UbU32(CMP_EXP + static_cast<uint32_t>(q) * 32u), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    uint8_t dstStep = static_cast<uint8_t>(inStride >> 3);
#pragma clang loop unroll(disable)
    for (uint32_t sub = 0u; sub < static_cast<uint32_t>(dstStep); ++sub) {
        vadds(UbI32(RF_FI + sub * 32u), UbI32(RF_A1), 0, static_cast<uint8_t>(qb), 1, 1, dstStep, 1);
    }
    ResetMaskAll();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Med128TricDirectSort32(
    int32_t qb, int32_t inStride, uint8_t fReps, uint8_t sReps)
{
    using namespace med128_ub;
    set_mask_norm();
    ResetMaskAll();
    vcmpvs_lt(UbU8(CMP2), UbF32(RF_OUTD), 3.4e38f, fReps, 1, 1, 8, 8);
    vmuls(UbF32(RF_A2), UbF32(RF_OUTD), -1.0f, fReps, 1, 1, 8, 8);
    vector_dup(UbU32(RF_A3), CMP2, 1, 1, 1, 8, 0);
    if (inStride == 16) {
        vector_dup(UbF32(W0), NegInfF(), sReps, 1, 1, 8, 8);
        vector_dup(UbI32(W1), -1, sReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vand(UbU16(CMP2), UbU16(CMP2), UbU16(CMP_HALF), 1, 1, 1, 1, 8, 8, 8);
    set_cmpmask(UbU32(RF_A3));
    pipe_barrier(PIPE_V);
    vsel(UbF32(RF_A2), UbF32(RF_A2), UbF32(NEGINF), fReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    vsel(UbF32(RF_A1), UbF32(RF_FJ), UbF32(NEG1), fReps, 1, 1, 1, 8, 8, 0, VSEL_MODE_TENSOR);
    pipe_barrier(PIPE_V);
    if (inStride == 16) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(UbF32(W0), UbF32(RF_A2), 0.0f, static_cast<uint8_t>(qb), 1, 1, 4, 2);
        vadds(UbI32(W1), UbI32(RF_A1), 0, static_cast<uint8_t>(qb), 1, 1, 4, 2);
        ResetMaskAll();
        pipe_barrier(PIPE_V);
        vbitsort(UbF32(SORT_B), UbF32(W0), UbU32(W1), qb);
    } else {
        vbitsort(UbF32(SORT_B), UbF32(RF_A2), UbU32(RF_A1), qb);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline bool Med128TricDirect32(
    FastBox& fb, Med128Ctx& ctx, int32_t maxSurv)
{
    using namespace med128_ub;
    if (ctx.didFastWrap && !ctx.didPreWrap48) Med128EnsurePreWrap48(fb, ctx);
    int32_t qb = ctx.qb, K = ctx.K;
    int32_t inStride = (maxSurv <= 16) ? 16 : 32;
    int32_t flatTot = qb * inStride;
    uint8_t fReps = static_cast<uint8_t>((flatTot + 63) >> 6);
    Med128TricDirectBuildMasks(qb, ctx.nPad, inStride, fReps);
    Med128TricDirectGatherPairs(ctx.iBase, qb, ctx.nPad, inStride, fReps);
    if (!ctx.didPreWrap48 && !ctx.hugeWrap) {
        RefinePairs48UltraImpl<true>(fb, flatTot, false, 0.0f, false);
    } else {
        RefinePairs48Ultra(fb, flatTot, ctx.didPreWrap48, ctx.halfBand48, ctx.hugeWrap);
    }
    int32_t sSlots = qb * 32;
    uint8_t sReps = static_cast<uint8_t>((sSlots + 63) >> 6);
    Med128TricDirectSort32(qb, inStride, fReps, sReps);
    Med128UnpackAndDetectTies(SORT_B, W0, W1, W2, sSlots, sReps, 1, false, 0.0f);
    __ubuf__ int32_t* rowVCnt = UbI32(UB_ROW_VCNT);
    bool anyTie = false;
#pragma clang loop unroll(disable)
    for (int32_t q = 0; q < qb; ++q) {
        uint32_t vw = UbU32(CMP1)[q];
        int32_t nv = (vw == 0xFFFFFFFFu) ? 32 : FastCtz32(~vw);
        rowVCnt[q] = nv < K ? nv : K;
        if ((UbU32(CMP0)[q] & 0x7FFFFFFFu) != 0u && nv > 1) anyTie = true;
    }
    if (anyTie) {
        BreakExactTiesPipeVImpl<32>(W0, W1, 0x10000u, 0x22000u, 0x24000u, 0x26000u, 0x13000u, 0x16000u, qb, 32);
    }
    return anyTie;
}

static __aicore__ __attribute__((always_inline)) inline void Med128SmallTieFixRow(
    FastBox& fb, int32_t iBase, int32_t q, int32_t rowStride,
    const uint32_t activeTie[4], const uint32_t expMask[4])
{
    using namespace med128_ub;
    const __ubuf__ float* pRaw = UbF32(RAW_POS);
    __ubuf__ float* sd = UbF32(W0) + q * rowStride;
    __ubuf__ int32_t* si = UbI32(W1) + q * rowStride;
    int32_t ai = iBase + q;
    float xi = pRaw[ai * 3 + 0], yi = pRaw[ai * 3 + 1], zi = pRaw[ai * 3 + 2];
    float pinf = PosInfF();
    bool rowRej = false;
    int32_t pos = 0;
    while (pos < rowStride) {
        int32_t w = pos >> 5;
        uint32_t em = expMask[w] & (0xFFFFFFFFu << (pos & 31));
        if (em == 0u) { pos = (w + 1) << 5; continue; }
        int32_t L = (w << 5) + FastCtz32(em);
        int32_t R = L;
        while (R + 1 < rowStride && (((activeTie[R >> 5] >> (R & 31)) & 1u) != 0u)) ++R;
        for (int32_t k = L; k <= R; ++k) {
            int32_t j = si[k];
            float exD = 0.0f;
            if (ExactPairFastRaw(fb, xi, yi, zi, pRaw[j * 3], pRaw[j * 3 + 1], pRaw[j * 3 + 2], sd[k], exD)) {
                sd[k] = exD;
            } else {
                sd[k] = pinf; si[k] = -1; rowRej = true;
            }
        }
        SortClusterInPlace(sd, si, L, R);
        pos = R + 1;
    }
    if (!rowRej) return;
    int32_t vc = UbI32(UB_ROW_VCNT)[q], dst = 0;
    for (int32_t k = 0; k < vc; ++k) {
        if (si[k] >= 0) { sd[dst] = sd[k]; si[dst] = si[k]; ++dst; }
    }
    for (int32_t k = dst; k < vc; ++k) { sd[k] = pinf; si[k] = -1; }
    UbI32(UB_ROW_VCNT)[q] = dst;
}

__attribute__((noinline)) __aicore__ inline bool Med128SmallTieFixup(
    FastBox& fb, int32_t iBase, int32_t qb, int32_t K, int32_t rowStride)
{
    using namespace med128_ub;
    const __ubuf__ uint32_t* pTieW = UbU32(CMP0);
    const __ubuf__ int32_t* rowHi = UbI32(UB_ROW_HI);
    int32_t rowWords = rowStride >> 5;
    uint32_t rowActiveTie[16][4];
    uint32_t rowExpMask[16][4];
    int32_t tiedQ[16];
    int32_t totExpPairs = 0, ti = 0;
    for (int32_t q = 0; q < qb; ++q) {
        if (rowHi[q] == 0) continue;
        if (ti >= 16) return false;
        int32_t ec = 0, hiTmp = 0;
        BuildActiveRowTieMasks(pTieW + q * rowWords, rowWords, rowStride, K,
                               rowActiveTie[ti], rowExpMask[ti], ec, hiTmp);
        tiedQ[ti] = q;
        totExpPairs += ec;
        ++ti;
    }
    if (totExpPairs > 32) return false;
    for (int32_t t = 0; t < ti; ++t) {
        Med128SmallTieFixRow(fb, iBase, tiedQ[t], rowStride, rowActiveTie[t], rowExpMask[t]);
    }
    return true;
}

}  // namespace neighbor_v5

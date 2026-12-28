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

namespace NsDirectSym {

static __aicore__ __attribute__((noinline)) void ExpandVectorPrefixGatherCold(
    uint64_t ubBase, uint32_t chunkM, uint32_t sentIdx)
{
    const uint8_t reps = static_cast<uint8_t>(chunkM);
    float negInf = -__builtin_inff();
    __ubuf__ float* E0 = UbPtr<float>(ubBase, SYM_E0_OFF);
    __ubuf__ float* E2 = UbPtr<float>(ubBase, SYM_E2_OFF);
    __ubuf__ int32_t* X = UbPtr<int32_t>(ubBase, SYM_ARENA_OFF + 0U * SYM_GRP_STRIDE);
    __ubuf__ int32_t* T1 = UbPtr<int32_t>(ubBase, SYM_ARENA_OFF + 1U * SYM_GRP_STRIDE);
    __ubuf__ int32_t* P = UbPtr<int32_t>(ubBase, SYM_ARENA_OFF + 2U * SYM_GRP_STRIDE);
    __ubuf__ int32_t* Bbuf = UbPtr<int32_t>(ubBase, SYM_ARENA_OFF + 3U * SYM_GRP_STRIDE);
    __ubuf__ uint32_t* rowSum = UbPtr<uint32_t>(ubBase, SYM_ARENA_OFF + 4U * SYM_GRP_STRIDE);
    __ubuf__ int32_t* bBase = UbPtr<int32_t>(ubBase, SYM_ARENA_OFF + 4U * SYM_GRP_STRIDE + 2048U);
    __ubuf__ uint8_t* pM1 = UbPtr<uint8_t>(ubBase, H_MASK1);

    set_mask_count();
    set_vector_mask(0ULL, 8ULL);
    vector_dup(E2 + sentIdx, negInf, 1U, 1U, 1U, 8U, 8U);
    vector_dup(UbPtr<uint32_t>(ubBase, H_CONST_SENT), sentIdx * 4U, 1U, 1U, 1U, 8U, 8U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(X, static_cast<int32_t>(4), reps, 1U, 1U, 8U, 8U);
    set_cmpmask(UbPtr<float>(ubBase, H_CONST_ZERO)); pipe_barrier(PIPE_V);
    vsel(reinterpret_cast<__ubuf__ float*>(X), reinterpret_cast<__ubuf__ float*>(X),
         pM1, reps, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
    Transpose8x8TilesF32(reinterpret_cast<__ubuf__ float*>(T1), reinterpret_cast<__ubuf__ float*>(X), chunkM);
    VerticalPrefix8I32(T1, reps);
    set_vector_mask(0ULL, 0xFFFFULL);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(rowSum), reinterpret_cast<__ubuf__ uint16_t*>(T1 + 56),
        reinterpret_cast<__ubuf__ uint16_t*>(T1 + 56), reps, 1U, 1U, 1U, 1U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    Transpose8x8TilesF32(reinterpret_cast<__ubuf__ float*>(P), reinterpret_cast<__ubuf__ float*>(T1), chunkM);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(Bbuf), rowSum, 1U, 8U, reps);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bBase), UbPtr<uint32_t>(ubBase, H_TILE_BASE), 1U, 8U, 4U);
    pipe_barrier(PIPE_V);
    VerticalPrefix8I32(Bbuf, reps);
    set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
    vadd(P + 8, P + 8, Bbuf, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    vsub(P, P, X, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(P, P, bBase, reps, 1U, 1U, 0U, 8U, 8U, 1U);
    set_cmpmask(UbPtr<float>(ubBase, H_CONST_SENT)); pipe_barrier(PIPE_V);
    vsel(reinterpret_cast<__ubuf__ float*>(P), reinterpret_cast<__ubuf__ float*>(P),
         pM1, reps, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
    const uint32_t e2Addr = static_cast<uint32_t>(ubBase) + SYM_E2_OFF;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(E0), reinterpret_cast<__ubuf__ uint32_t*>(P), e2Addr, 8U, reps);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((noinline)) void SymPhase1PwlAddCold(
    uint64_t ubBase, const TileRun* runs, uint32_t numRuns,
    uint32_t T_Npad, uint32_t chunkSurvPack, uint32_t isCompact)
{
    const uint32_t T = T_Npad & 0xFFFFU;
    const uint32_t N_pad = T_Npad >> 16U;
    const uint32_t chunkM = chunkSurvPack & 0xFFFFU;
    const uint32_t survReps = chunkSurvPack >> 16U;
    const uint32_t strF = chunkM * 64U;
    __ubuf__ float* pPwl[3] = {
        UbPtr<float>(ubBase, H_PWL), UbPtr<float>(ubBase, H_PWL) + N_pad, UbPtr<float>(ubBase, H_PWL) + 2U * N_pad
    };
    __ubuf__ float* G0 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 0U * SYM_GRP_STRIDE);
    __ubuf__ float* G1 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 1U * SYM_GRP_STRIDE);
    __ubuf__ float* G2 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 2U * SYM_GRP_STRIDE);
    __ubuf__ float* G3 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 3U * SYM_GRP_STRIDE);
    __ubuf__ float* G4 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 4U * SYM_GRP_STRIDE);
    __ubuf__ float* G5 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 5U * SYM_GRP_STRIDE);
    __ubuf__ float* pBrc[3] = {G2, G2 + 2048U, G2 + 4096U};
    __ubuf__ float* pRep[3] = {G2 + 1024U, G2 + 3072U, G2 + 5120U};

    ExpandTileBrcAndRep(pBrc, pRep, pPwl, T);
    __ubuf__ float* diffDst = (isCompact != 0U) ? G0 : G3;
    for (int c = 0; c < 3; ++c) {
        __ubuf__ float* dC = diffDst + static_cast<uint32_t>(c) * strF;
        for (uint32_t r = 0U; r < numRuns; ++r) {
            const uint32_t off = static_cast<uint32_t>(runs[r].dstTileOff) * 64U;
            vsub(dC + off, pBrc[c] + runs[r].ti * 64U, pRep[c] + runs[r].tj0 * 64U,
                 runs[r].len, 1U, 1U, 1U, 8U, 0U, 8U);
        }
    }
    pipe_barrier(PIPE_V);
    if (isCompact != 0U) {
        const uint8_t survRep3 = static_cast<uint8_t>(survReps * 3U);
        const uint32_t survStrF = survReps * 64U;
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(chunkM * 64U));
        __ubuf__ uint32_t* pSurvM = UbPtr<uint32_t>(ubBase, H_MASK1);
        CompactB32(G5 + 0U * survStrF, G0 + 0U * strF, pSurvM);
        CompactB32(G5 + 1U * survStrF, G0 + 1U * strF, pSurvM);
        CompactB32(G5 + 2U * survStrF, G0 + 2U * strF, pSurvM);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
        vadd(G4, G4, G5, survRep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    } else {
        vadd(G1, G1, G3, static_cast<uint8_t>(chunkM * 3U), 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void StoreGeneralKRows(
    uint64_t ubBase, uint32_t outValOff, uint32_t outIdxOff,
    __ubuf__ float* pAllVal, __ubuf__ float* pAllIdx, __ubuf__ int32_t* pNum,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow,
    uint32_t R, uint32_t N_sort, uint32_t K)
{
    if (K <= N_sort) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        for (uint32_t r = 0U; r < R; ++r) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(distGmRow + r * K),
                                      pAllVal + r * N_sort, 0, 1U, K * 4U, 0U, 0U, 0U, 0U);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(idxGmRow + r * K),
                                      pAllIdx + r * N_sort, 0, 1U, K * 4U, 0U, 0U, 0U, 0U);
        }
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(numGmRow), pNum, 0, 1U, R * 4U, 0U, 0U, 0U, 0U);
        return;
    }
    const uint8_t repK = static_cast<uint8_t>((K + 63U) >> 6U);
    float posInf = __builtin_inff();
    __ubuf__ float* pStageD = UbPtr<float>(ubBase, outValOff);
    __ubuf__ int32_t* pStageI = UbPtr<int32_t>(ubBase, outIdxOff);
    vector_dup(pStageD, posInf, repK, 1U, 1U, 8U, 8U);
    vector_dup(pStageI, static_cast<int32_t>(-1), repK, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    const uint8_t repNs = static_cast<uint8_t>(N_sort >> 6U);
    for (uint32_t r = 0U; r < R; ++r) {
        if (r > 0U) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
        vor(reinterpret_cast<__ubuf__ uint16_t*>(pStageD),
            reinterpret_cast<__ubuf__ uint16_t*>(pAllVal + r * N_sort),
            reinterpret_cast<__ubuf__ uint16_t*>(pAllVal + r * N_sort), repNs, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(reinterpret_cast<__ubuf__ uint16_t*>(pStageI),
            reinterpret_cast<__ubuf__ uint16_t*>(pAllIdx + r * N_sort),
            reinterpret_cast<__ubuf__ uint16_t*>(pAllIdx + r * N_sort), repNs, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(distGmRow + r * K), pStageD,
                                  0, 1U, K * 4U, 0U, 0U, 0U, 0U);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(idxGmRow + r * K), pStageI,
                                  0, 1U, K * 4U, 0U, 0U, 0U, 0U);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(numGmRow), pNum, 0, 1U, R * 4U, 0U, 0U, 0U, 0U);
}

static __aicore__ __attribute__((noinline)) void StoreGeneralKImpl(
    uint64_t ubBase, uint32_t srcValOff, uint32_t srcIdxOff, uint32_t outValOff, uint32_t outIdxOff,
    uint32_t maskOff, __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow,
    uint32_t R, uint32_t N_sort, uint32_t K)
{
    const uint8_t totReps = static_cast<uint8_t>((R * N_sort) >> 6U);
    float negInf = -__builtin_inff();
    float negOne = -1.0f;
    __ubuf__ float* pAllVal = UbPtr<float>(ubBase, srcValOff);
    __ubuf__ float* pAllIdx = UbPtr<float>(ubBase, srcIdxOff);

    vcmpvs_gt(UbPtr<uint8_t>(ubBase, maskOff), pAllVal, negInf, totReps, 1U, 1U, 8U, 8U);
    vmuls(pAllVal, pAllVal, negOne, totReps, 1U, 1U, 8U, 8U);
    set_cmpmask(UbPtr<float>(ubBase, H_CONST_M1));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vsel(pAllIdx, pAllIdx, UbPtr<uint8_t>(ubBase, maskOff), totReps, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* m64 = UbPtr<uint64_t>(ubBase, maskOff);
    __ubuf__ int32_t* pNum = UbPtr<int32_t>(ubBase, H_OUT_NUM);
    for (uint32_t r = 0U; r < R; ++r) {
        uint32_t c = (N_sort == 64U)
            ? static_cast<uint32_t>(bcnt1(m64[r]))
            : static_cast<uint32_t>(bcnt1(m64[2U * r]) + bcnt1(m64[2U * r + 1U]));
        pNum[r] = static_cast<int32_t>((c < K) ? c : K);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreGeneralKRows(ubBase, outValOff, outIdxOff, pAllVal, pAllIdx, pNum,
                      distGmRow, idxGmRow, numGmRow, R, N_sort, K);
}

__aicore__ inline void SymStoreK64Out(
    uint64_t ubBase, __ubuf__ float* pOutVal, __ubuf__ int32_t* pOutIdx,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow, uint32_t R)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(distGmRow, pOutVal, 0, 1U, static_cast<uint16_t>(R * 8U), 0U, 0U);
    copy_ubuf_to_gm(idxGmRow, pOutIdx, 0, 1U, static_cast<uint16_t>(R * 8U), 0U, 0U);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(numGmRow), UbPtr<void>(ubBase, H_OUT_NUM),
                              0, 1U, R * 4U, 0U, 0U, 0U, 0U);
}

__aicore__ inline void SymCompact64MergeAndEmit(
    uint64_t ubBase, uint32_t R, const uint8_t* rowCnt,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow)
{
    float negOne = -1.0f;
    __ubuf__ float* pSorted32 = UbPtr<float>(ubBase, P2_SORTED32);
    __ubuf__ float* pMergedF = UbPtr<float>(ubBase, P2_MERGED);
    __ubuf__ float* pOutVal = UbPtr<float>(ubBase, P2_OUTVAL);
    __ubuf__ int32_t* pOutIdx = UbPtr<int32_t>(ubBase, P2_OUTIDX);
    __ubuf__ uint16_t* dstM16 = UbPtr<uint16_t>(ubBase, P2_MERGED);
    __ubuf__ uint16_t* srcS16 = UbPtr<uint16_t>(ubBase, P2_SORTED32);
    constexpr uint64_t kSrc1_32x2 = 32ULL | (32ULL << 16U);
    constexpr uint64_t kCfg_2way1 = 1ULL | (0x3ULL << 8U);
    for (uint32_t r = 0U; r < R; ++r) {
        if (rowCnt[r] <= 32U) {
            const uint32_t off16 = r * 256U;
            vor(dstM16 + off16, srcS16 + off16, srcS16 + off16, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            const uint32_t po = r * 128U;
            __ubuf__ float* aa[4] = {pSorted32 + po, pSorted32 + po + 64U, pSorted32 + po, pSorted32 + po};
            vmrgsort4(pMergedF + po, aa, kSrc1_32x2, kCfg_2way1);
        }
    }
    pipe_barrier(PIPE_V);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    __ubuf__ uint32_t* pMerged = UbPtr<uint32_t>(ubBase, P2_MERGED);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pOutVal), pMerged, pMerged, static_cast<uint16_t>(R * 2U), 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pOutIdx), pMerged, pMerged, static_cast<uint16_t>(R * 2U), 1U, 2U, 8U, 0U);
    pipe_barrier(PIPE_V);
    vmuls(pOutVal, pOutVal, negOne, static_cast<uint8_t>(R), 1U, 1U, 8U, 8U);
    SymStoreK64Out(ubBase, pOutVal, pOutIdx, distGmRow, idxGmRow, numGmRow, R);
}

__aicore__ inline void SymWideSortCompact64(
    uint64_t ubBase, uint32_t R, uint32_t Nu, const uint8_t* rowCnt,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow)
{
    float negInf = -__builtin_inff();
    __ubuf__ float* pVals = UbPtr<float>(ubBase, P2_VALS);
    __ubuf__ float* pCVal = UbPtr<float>(ubBase, P2_CVAL);
    __ubuf__ uint32_t* pCIdx = UbPtr<uint32_t>(ubBase, P2_CIDX);
    __ubuf__ float* pSorted32 = UbPtr<float>(ubBase, P2_SORTED32);
    vector_dup(pCVal, negInf, static_cast<uint8_t>(R), 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(pCIdx), static_cast<int32_t>(-1),
               static_cast<uint8_t>(R), 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(Nu));
    for (uint32_t r = 0U; r < R; ++r) {
        __ubuf__ uint32_t* fm = UbPtr<uint32_t>(ubBase, P2_MASK32 + r * 32U);
        CompactB32(pCVal + r * 64U, pVals + r * 128U, fm);
        CompactB32(pCIdx + r * 64U, UbPtr<void>(ubBase, H_IDX_RAMP), fm);
    }
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    vbitsort(pSorted32, pCVal, pCIdx, static_cast<uint8_t>(R * 2U)); pipe_barrier(PIPE_V);
    SymCompact64MergeAndEmit(ubBase, R, rowCnt, distGmRow, idxGmRow, numGmRow);
}

__aicore__ inline void SymWideSortFullEmit(
    uint64_t ubBase, uint32_t R, uint32_t N_sort, uint32_t Ku,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow)
{
    const uint16_t gmReps = static_cast<uint16_t>(R * (N_sort >> 5U));
    __ubuf__ uint32_t* pMerged = UbPtr<uint32_t>(ubBase, P2_MERGED);
    __ubuf__ float* pAllVal = UbPtr<float>(ubBase, P2_ALLVAL);
    __ubuf__ uint32_t* pAllIdx = UbPtr<uint32_t>(ubBase, P2_ALLIDX);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pAllVal), pMerged, pMerged, gmReps, 1U, 1U, 8U, 0U);
    vreducev2(pAllIdx, pMerged, pMerged, gmReps, 1U, 2U, 8U, 0U); pipe_barrier(PIPE_V);
    if (Ku != 64U || N_sort < 64U) {
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        StoreGeneralKImpl(ubBase, P2_ALLVAL, P2_ALLIDX, P2_OUTVAL, P2_OUTIDX, P2_MERGED,
                          distGmRow, idxGmRow, numGmRow, R, N_sort, Ku);
        return;
    }
    float negInf = -__builtin_inff(), negOne = -1.0f;
    const uint8_t rs = (N_sort == 64U) ? 8U : 16U;
    __ubuf__ float* pOutVal = UbPtr<float>(ubBase, P2_OUTVAL);
    __ubuf__ int32_t* pOutIdx = UbPtr<int32_t>(ubBase, P2_OUTIDX);
    vcmpvs_gt(UbPtr<uint8_t>(ubBase, P2_MERGED), pAllVal, negInf, static_cast<uint8_t>(R), 1U, 1U, 8U, rs);
    vmuls(pOutVal, pAllVal, negOne, static_cast<uint8_t>(R), 1U, 1U, 8U, rs);
    vor(reinterpret_cast<__ubuf__ uint16_t*>(pOutIdx), reinterpret_cast<__ubuf__ uint16_t*>(pAllIdx),
        reinterpret_cast<__ubuf__ uint16_t*>(pAllIdx), static_cast<uint8_t>(R), 1U, 1U, 1U, 8U, rs, rs);
    set_cmpmask(UbPtr<float>(ubBase, H_CONST_M1)); pipe_barrier(PIPE_V);
    vsel(reinterpret_cast<__ubuf__ float*>(pOutIdx), reinterpret_cast<__ubuf__ float*>(pOutIdx),
         UbPtr<uint8_t>(ubBase, P2_MERGED), static_cast<uint8_t>(R), 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    SymStoreK64Out(ubBase, pOutVal, pOutIdx, distGmRow, idxGmRow, numGmRow, R);
}

__aicore__ inline void SymWideSortFull(
    uint64_t ubBase, uint32_t R, uint32_t N_sort, uint32_t Ku,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow)
{
    __ubuf__ float* pVals = UbPtr<float>(ubBase, P2_VALS);
    __ubuf__ float* pSorted32 = UbPtr<float>(ubBase, P2_SORTED32);
    __ubuf__ float* pMergedF = UbPtr<float>(ubBase, P2_MERGED);
    __ubuf__ uint16_t* pIdx16 = UbPtr<uint16_t>(ubBase, P2_ALLIDX);
    __ubuf__ uint16_t* pRamp16 = UbPtr<uint16_t>(ubBase, H_IDX_RAMP);
    if (N_sort == 64U) {
        vor(pIdx16, pRamp16, pRamp16, static_cast<uint8_t>(R), 1U, 1U, 1U, 8U, 0U, 0U);
    } else {
        vor(pIdx16, pRamp16, pRamp16, static_cast<uint8_t>(R), 1U, 1U, 1U, 16U, 0U, 0U);
        vor(pIdx16 + 128U, pRamp16 + 128U, pRamp16 + 128U, static_cast<uint8_t>(R), 1U, 1U, 1U, 16U, 0U, 0U);
    }
    pipe_barrier(PIPE_V);
    vbitsort(pSorted32, pVals, UbPtr<uint32_t>(ubBase, P2_ALLIDX), static_cast<uint8_t>(R * (N_sort >> 5U)));
    pipe_barrier(PIPE_V);
    if (N_sort == 64U) {
        constexpr uint64_t kSrc1_32x2 = 32ULL | (32ULL << 16U), kCfg_2way1 = 1ULL | (0x3ULL << 8U);
        for (uint32_t r = 0U; r < R; ++r) {
            const uint32_t po = r * 128U;
            __ubuf__ float* aa[4] = {pSorted32 + po, pSorted32 + po + 64U, pSorted32 + po, pSorted32 + po};
            vmrgsort4(pMergedF + po, aa, kSrc1_32x2, kCfg_2way1);
        }
    } else {
        constexpr uint64_t kSrc1_32x4 = 32ULL | (32ULL << 16U) | (32ULL << 32U) | (32ULL << 48U);
        constexpr uint64_t kCfg_4way1 = 1ULL | (0xFULL << 8U);
        for (uint32_t r0 = 0U; r0 < R; ++r0) {
            __ubuf__ float* pS = pSorted32 + r0 * 256U;
            __ubuf__ float* aa[4] = {pS, pS + 64U, pS + 128U, pS + 192U};
            vmrgsort4(pMergedF + r0 * 256U, aa, kSrc1_32x4, kCfg_4way1);
        }
    }
    pipe_barrier(PIPE_V); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    SymWideSortFullEmit(ubBase, R, N_sort, Ku, distGmRow, idxGmRow, numGmRow);
}

static __aicore__ __attribute__((noinline)) void SymPhase2WideSortCold(
    uint64_t ubBase, uint64_t shapePack, const uint8_t* rowCnt,
    __gm__ float* distGmRow, __gm__ int32_t* idxGmRow, __gm__ int32_t* numGmRow)
{
    const uint32_t R = static_cast<uint32_t>(shapePack & 0xFFULL);
    const uint32_t Nu = static_cast<uint32_t>((shapePack >> 8U) & 0xFFULL);
    const uint32_t N_sort = static_cast<uint32_t>((shapePack >> 16U) & 0xFFULL);
    const uint32_t Ku = static_cast<uint32_t>((shapePack >> 24U) & 0xFFFFULL);
    const uint32_t maxCnt = static_cast<uint32_t>((shapePack >> 40U) & 0xFFULL);
    if (maxCnt <= 64U && Ku == 64U && N_sort == 128U) {
        SymWideSortCompact64(ubBase, R, Nu, rowCnt, distGmRow, idxGmRow, numGmRow);
        return;
    }
    SymWideSortFull(ubBase, R, N_sort, Ku, distGmRow, idxGmRow, numGmRow);
}

} // namespace NsDirectSym

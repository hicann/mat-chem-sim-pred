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

__aicore__ inline void SymInitConstTables(uint64_t ubBase, uint32_t Nu, uint32_t N_pad, uint8_t repN)
{
    float negInf = -__builtin_inff();
    float zeroF = 0.0f;
    InitDeintAndRampBase(ubBase, H_DEINT_MASK, H_IDX_RAMP, Nu > 64U);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    uint32_t smVal = 0xFFFFF000U;
    vector_dup(UbPtr<uint32_t>(ubBase, H_SPLIT_MASK), smVal, 1U, 1U, 1U, 8U, 8U);
    set_mask_count();
    set_vector_mask(0ULL, 8ULL);
    vector_dup(UbPtr<float>(ubBase, H_CONST_NINF), negInf, 1U, 1U, 1U, 8U, 8U);
    vector_dup(UbPtr<int32_t>(ubBase, H_CONST_M1), static_cast<int32_t>(-1), 1U, 1U, 1U, 8U, 8U);
    vector_dup(UbPtr<float>(ubBase, H_CONST_ZERO), zeroF, 1U, 1U, 1U, 8U, 8U);
    BuildIdxRampVec(ubBase, H_IDX_RAMP, N_pad > 64U);
    if (Nu < N_pad) {
        vector_dup(UbPtr<float>(ubBase, H_PWH), zeroF, static_cast<uint8_t>(repN * 3U), 1U, 1U, 8U, 8U);
    }
}

__aicore__ inline void SymComputeBoxMeta(uint64_t ubBase, float rc2h, float rc2l, BoxMeta& meta)
{
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ float* pBox = UbPtr<float>(ubBase, H_BOX);
    float maxB = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        float v = pBox[k];
        meta.B[k] = v;
        float av = (v < 0.0f) ? -v : v;
        if (av > maxB) {
            maxB = av;
        }
    }
    meta.maxB = maxB;
    meta.rc2h = rc2h;
    meta.rc2l = rc2l;
    meta.gMask = 0U;
    meta.isLowerTri = (meta.B[1] == 0.0f && meta.B[2] == 0.0f && meta.B[5] == 0.0f);
    meta.isOrtho = meta.isLowerTri && (meta.B[3] == 0.0f && meta.B[6] == 0.0f && meta.B[7] == 0.0f);
    if (!meta.isOrtho) {
        if (meta.isLowerTri) {
            ComputeLowerTriInv3(meta.B, meta.inv32);
        } else {
            ComputeGeneralInv3(meta.B, meta.inv32);
        }
    }
}

__aicore__ inline void SymAnalyzeSpan(
    BoxMeta& meta, __ubuf__ float* rMin, __ubuf__ float* rMax,
    bool& allNoWrap, bool& allSmallSpan, float& maxAbsF)
{
    allNoWrap = true;
    allSmallSpan = true;
    maxAbsF = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float mn = rMin[c], mx = rMax[c];
        float aMn = (mn < 0.0f) ? -mn : mn, aMx = (mx < 0.0f) ? -mx : mx;
        float absM = (aMn > aMx) ? aMn : aMx;
        if (meta.isOrtho) {
            float bc = meta.B[c * 4];
            float ab = (bc < 0.0f) ? -bc : bc;
            if ((mx - mn) + 1e-4f * (absM + ab) >= 0.495f * ab) { allNoWrap = false; }
            if ((mx - mn) >= 2.45f * ab || absM >= 1e4f * ab) { allSmallSpan = false; }
            if (absM >= 2048.0f * ab) { maxAbsF = 4096.0f; }
        } else {
            if ((mx - mn) + 1e-4f * (absM + 1.0f) >= 0.495f) { allNoWrap = false; }
            if ((mx - mn) >= 2.45f || absM >= 1e4f) { allSmallSpan = false; }
            if (absM > maxAbsF) { maxAbsF = absM; }
        }
    }
}

__aicore__ inline void SymConfigureWrapMeta(
    uint64_t ubBase, uint32_t N_pad, float r_cut, bool allNoWrap, bool allSmallSpan, float maxAbsF, BoxMeta& meta)
{
    float te = r_cut * 6.0e-7f;
    if (te < 2.5e-6f) { te = 2.5e-6f; }
    if (allNoWrap) {
        meta.noWrap = true; meta.pwlAllZero = true; meta.batchForceDS = (r_cut > 1e11f);
        float eps_d = 1e-5f * r_cut;
        if (eps_d < 2e-5f) { eps_d = 2e-5f; }
        float r_hi = r_cut + eps_d, r_lo = (r_cut > eps_d) ? (r_cut - eps_d) : 0.0f;
        meta.r_hi2 = r_hi * r_hi; meta.r_lo2 = r_lo * r_lo; meta.tie_eps = te;
        return;
    }
    meta.noWrap = false;
    float eps_d = 4e-6f * meta.maxB;
    if (eps_d < 1e-4f) { eps_d = 1e-4f; }
    float r_hi = r_cut + eps_d, r_lo = (r_cut > eps_d) ? (r_cut - eps_d) : 0.0f;
    meta.r_hi2 = r_hi * r_hi; meta.r_lo2 = r_lo * r_lo; meta.tie_eps = te + meta.maxB * 2.0e-7f;
    if (meta.isOrtho) {
        meta.inv32[0] = 1.0f / meta.B[0]; meta.inv32[1] = 0.0f; meta.inv32[2] = 0.0f;
        meta.inv32[3] = 0.0f; meta.inv32[4] = 1.0f / meta.B[4]; meta.inv32[5] = 0.0f;
        meta.inv32[6] = 0.0f; meta.inv32[7] = 0.0f; meta.inv32[8] = 1.0f / meta.B[8];
    }
    uint32_t gm = 0U;
    #pragma unroll
    for (uint32_t col = 0U; col < 3U; ++col) {
        float c0 = meta.inv32[col], c1 = meta.inv32[3U + col], c2 = meta.inv32[6U + col];
        if (0.4995f * 0.4995f <= meta.r_hi2 * (c0 * c0 + c1 * c1 + c2 * c2)) { gm |= (1U << col); }
    }
    meta.gMask = static_cast<uint8_t>(gm);
    if (allSmallSpan) {
        meta.pwlAllZero = true; meta.batchForceDS = (r_cut > 1e11f);
    } else {
        meta.batchForceDS = (!meta.isOrtho && maxAbsF >= 2048.0f) || (r_cut > 1e11f);
        PrepareBatchWrapCold(ubBase, SYM_ARENA_OFF, N_pad, 0ULL, &meta);
    }
}

__aicore__ inline void SymReduceSpanAndFlags(
    uint64_t ubBase, uint32_t Nu, uint32_t N_pad, uint8_t repN,
    uint64_t validMask0, uint64_t validMask1, float r_cut, BoxMeta& meta)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); pipe_barrier(PIPE_V);
    __ubuf__ float* pPwh0 = UbPtr<float>(ubBase, H_PWH);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(Nu * 3U));
    CompactB32(pPwh0, UbPtr<void>(ubBase, H_POS_RAW), UbPtr<uint32_t>(ubBase, H_DEINT_MASK + 0U));
    CompactB32(pPwh0 + N_pad, UbPtr<void>(ubBase, H_POS_RAW), UbPtr<uint32_t>(ubBase, H_DEINT_MASK + 64U));
    CompactB32(pPwh0 + 2U * N_pad, UbPtr<void>(ubBase, H_POS_RAW), UbPtr<uint32_t>(ubBase, H_DEINT_MASK + 128U));
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    __ubuf__ float* spanSrc = pPwh0;
    if (!meta.isOrtho) {
        VecMatMul3(UbPtr<float>(ubBase, SYM_ARENA_OFF + 2048U), pPwh0,
                   UbPtr<float>(ubBase, SYM_ARENA_OFF + 10240U), N_pad, meta.inv32, false, meta.isLowerTri, repN);
        spanSrc = UbPtr<float>(ubBase, SYM_ARENA_OFF + 2048U);
    }
    __ubuf__ float* rMin = UbPtr<float>(ubBase, H_RED_TMP);
    __ubuf__ float* rMax = UbPtr<float>(ubBase, H_RED_TMP + 256U);
    if (N_pad == 64U) {
        set_vector_mask(0ULL, validMask0);
        vcmin(rMin, spanSrc, 3U, 1U, 1U, 8U, Order_t::ONLY_VALUE);
        vcmax(rMax, spanSrc, 3U, 1U, 1U, 8U, Order_t::ONLY_VALUE);
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        vcmin(rMin, spanSrc, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
        vcmax(rMax, spanSrc, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
        set_vector_mask(0ULL, validMask1);
        vcmin(rMin + 8U, spanSrc + 64U, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
        vcmax(rMax + 8U, spanSrc + 64U, 3U, 1U, 1U, 16U, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V); set_vector_mask(0ULL, 0x7ULL);
        vmin(rMin, rMin, rMin + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmax(rMax, rMax, rMax + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(~0ULL, ~0ULL);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    bool allNoWrap = true, allSmallSpan = true;
    float maxAbsF = 0.0f;
    SymAnalyzeSpan(meta, rMin, rMax, allNoWrap, allSmallSpan, maxAbsF);
    SymConfigureWrapMeta(ubBase, N_pad, r_cut, allNoWrap, allSmallSpan, maxAbsF, meta);
}

__aicore__ inline uint32_t SymBuildTileRuns(uint32_t T, uint32_t Cb, uint32_t localId, TileRun* allRuns)
{
    const uint32_t safeCb = (Cb > 0U) ? Cb : 1U;
    uint32_t totalRuns = 0U;
    for (uint32_t ti = 0U; ti < T; ++ti) {
        const uint32_t grp = ti / safeCb;
        const uint32_t rem = ti % safeCb;
        const uint32_t owner = ((grp & 1U) == 0U) ? rem : (safeCb - 1U - rem);
        if (owner == localId) {
            allRuns[totalRuns++] = TileRun{
                static_cast<uint8_t>(ti), static_cast<uint8_t>(ti), static_cast<uint8_t>(T - ti), 0U
            };
        }
    }
    return totalRuns;
}

__aicore__ inline uint32_t SymChunkSliceRuns(
    const TileRun* allRuns, uint32_t totalRuns, uint32_t& rIdx, uint32_t& subOff,
    TileRun* runs, uint32_t& numRuns)
{
    constexpr uint32_t CHUNK_TILES = 32U;
    numRuns = 0U;
    uint32_t chunkM = 0U;
    while (rIdx < totalRuns && chunkM < CHUNK_TILES) {
        const uint32_t remInRun = static_cast<uint32_t>(allRuns[rIdx].len) - subOff;
        const uint32_t space = CHUNK_TILES - chunkM;
        const uint32_t take = (remInRun < space) ? remInRun : space;
        runs[numRuns++] = TileRun{
            allRuns[rIdx].ti, static_cast<uint8_t>(static_cast<uint32_t>(allRuns[rIdx].tj0) + subOff),
            static_cast<uint8_t>(take), static_cast<uint8_t>(chunkM)
        };
        chunkM += take;
        subOff += take;
        if (subOff >= static_cast<uint32_t>(allRuns[rIdx].len)) {
            ++rIdx;
            subOff = 0U;
        }
    }
    return chunkM;
}

__aicore__ inline void SymChunkExpandAndD2(
    uint64_t ubBase, BoxMeta& meta, uint32_t T, uint32_t N_pad, const TileRun* runs, uint32_t numRuns, uint32_t chunkM)
{
    const uint8_t reps = static_cast<uint8_t>(chunkM);
    const uint8_t rep3 = static_cast<uint8_t>(chunkM * 3U);
    const uint32_t strF = chunkM * 64U;
    __ubuf__ float* pPwh[3] = {
        UbPtr<float>(ubBase, H_PWH), UbPtr<float>(ubBase, H_PWH) + N_pad, UbPtr<float>(ubBase, H_PWH) + 2U * N_pad
    };
    __ubuf__ float* G0 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 0U * SYM_GRP_STRIDE);
    __ubuf__ float* G2 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 2U * SYM_GRP_STRIDE);
    __ubuf__ float* G4 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 4U * SYM_GRP_STRIDE);
    __ubuf__ float* G5 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 5U * SYM_GRP_STRIDE);
    __ubuf__ float* E0 = UbPtr<float>(ubBase, SYM_E0_OFF);
    __ubuf__ float* pBrc[3] = {G2, G2 + 2048U, G2 + 4096U};
    __ubuf__ float* pRep[3] = {G2 + 1024U, G2 + 3072U, G2 + 5120U};

    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbPtr<uint32_t>(ubBase, H_MASK2), 0xFFFFFFFFU, 1U, 1U, 1U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    ExpandTileBrcAndRep(pBrc, pRep, pPwh, T);
    for (int c = 0; c < 3; ++c) {
        __ubuf__ uint16_t* dstI16 = reinterpret_cast<__ubuf__ uint16_t*>(G4 + static_cast<uint32_t>(c) * strF);
        __ubuf__ uint16_t* dstJ16 = reinterpret_cast<__ubuf__ uint16_t*>(G5 + static_cast<uint32_t>(c) * strF);
        __ubuf__ uint16_t* brc16 = reinterpret_cast<__ubuf__ uint16_t*>(pBrc[c]);
        __ubuf__ uint16_t* rep16 = reinterpret_cast<__ubuf__ uint16_t*>(pRep[c]);
        for (uint32_t r = 0U; r < numRuns; ++r) {
            const uint32_t off16 = static_cast<uint32_t>(runs[r].dstTileOff) * 128U;
            __ubuf__ uint16_t* sI = brc16 + static_cast<uint32_t>(runs[r].ti) * 128U;
            __ubuf__ uint16_t* sJ = rep16 + static_cast<uint32_t>(runs[r].tj0) * 128U;
            vor(dstI16 + off16, sI, sI, runs[r].len, 1U, 1U, 1U, 8U, 0U, 0U);
            vor(dstJ16 + off16, sJ, sJ, runs[r].len, 1U, 1U, 1U, 8U, 8U, 8U);
        }
    }
    pipe_barrier(PIPE_V);
    vsub(G0, G4, G5, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    if (!meta.noWrap) {
        Stage1WrappedPbcInline(ubBase, meta, SYM_ARENA_OFF, SYM_GRP_STRIDE, SYM_E0_OFF, H_MASK1, chunkM);
    }
    vmul(G0, G0, G0, rep3, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(E0, G0, G0 + strF, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(E0, E0, G0 + 2U * strF, reps, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vcmpvs_lt(UbPtr<uint8_t>(ubBase, H_MASK0), E0, meta.r_hi2, reps, 1U, 1U, 8U, 8U);
}

__aicore__ inline uint32_t SymChunkMaskCount(
    uint64_t ubBase, BoxMeta& meta, uint32_t T, uint32_t padTail,
    const TileRun* runs, uint32_t numRuns, uint32_t chunkM, uint32_t* tbLocal)
{
    const uint64_t colPadMask64 = (padTail > 0U)
        ? ((((1ULL << padTail) - 1ULL) << (8U - padTail)) * 0x0101010101010101ULL) : 0ULL;
    const uint64_t rowPadMask64 = (padTail > 0U) ? ((~0ULL) << ((8U - padTail) * 8U)) : 0ULL;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ uint64_t* vm64 = UbPtr<uint64_t>(ubBase, H_MASK2);
    for (uint32_t r = 0U; r < numRuns; ++r) {
        const uint32_t ti = runs[r].ti, tj0 = runs[r].tj0, len = runs[r].len, off = runs[r].dstTileOff;
        for (uint32_t k = 0U; k < len; ++k) {
            const uint32_t tj = tj0 + k;
            uint64_t m = ~0ULL;
            if (ti == tj) { m &= ~0x8040201008040201ULL; }
            if (padTail > 0U && tj == T - 1U) { m &= ~colPadMask64; }
            if (padTail > 0U && ti == T - 1U) { m &= ~rowPadMask64; }
            if (m != ~0ULL) { vm64[off + k] = m; }
        }
    }
    for (uint32_t t = chunkM; t < 32U; ++t) { vm64[t] = 0ULL; }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2); pipe_barrier(PIPE_V);
    if (!meta.noWrap && meta.gMask != 0U) {
        vor(UbPtr<uint16_t>(ubBase, H_MASK0), UbPtr<uint16_t>(ubBase, H_MASK0),
            UbPtr<uint16_t>(ubBase, H_MASK1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
    vand(UbPtr<uint16_t>(ubBase, H_MASK0), UbPtr<uint16_t>(ubBase, H_MASK0),
         UbPtr<uint16_t>(ubBase, H_MASK2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); pipe_barrier(PIPE_V);
    vor(UbPtr<uint16_t>(ubBase, H_MASK1), UbPtr<uint16_t>(ubBase, H_MASK0),
        UbPtr<uint16_t>(ubBase, H_MASK0), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ uint64_t* mSurv64 = UbPtr<uint64_t>(ubBase, H_MASK0);
    uint32_t totalSurv = 0U;
    for (uint32_t t = 0U; t < chunkM; ++t) {
        tbLocal[t] = totalSurv * 4U;
        totalSurv += static_cast<uint32_t>(bcnt1(mSurv64[t]));
    }
    for (uint32_t t = chunkM; t < 32U; ++t) { tbLocal[t] = totalSurv * 4U; }
    return totalSurv;
}

__aicore__ inline void SymChunkCompactDS48(
    uint64_t ubBase, BoxMeta& meta, uint32_t T, uint32_t N_pad, const TileRun* runs,
    uint32_t numRuns, uint32_t chunkM, uint32_t totalSurv, const uint32_t* tbLocal)
{
    const uint32_t strF = chunkM * 64U;
    const uint8_t survReps = static_cast<uint8_t>((totalSurv + 63U) >> 6U);
    const uint8_t survRep3 = static_cast<uint8_t>(survReps * 3U);
    const uint32_t survStrF = static_cast<uint32_t>(survReps) * 64U;
    __ubuf__ float* G0 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 0U * SYM_GRP_STRIDE);
    __ubuf__ float* G1 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 1U * SYM_GRP_STRIDE);
    __ubuf__ float* G2 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 2U * SYM_GRP_STRIDE);
    __ubuf__ float* G3 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 3U * SYM_GRP_STRIDE);
    __ubuf__ float* G4 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 4U * SYM_GRP_STRIDE);
    __ubuf__ float* G5 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 5U * SYM_GRP_STRIDE);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(chunkM * 64U));
    __ubuf__ uint32_t* pSurvM = UbPtr<uint32_t>(ubBase, H_MASK1);
    CompactB32(G0 + 0U * survStrF, G4 + 0U * strF, pSurvM);
    CompactB32(G0 + 1U * survStrF, G4 + 1U * strF, pSurvM);
    CompactB32(G0 + 2U * survStrF, G4 + 2U * strF, pSurvM);
    CompactB32(G1 + 0U * survStrF, G5 + 0U * strF, pSurvM);
    CompactB32(G1 + 1U * survStrF, G5 + 1U * strF, pSurvM);
    CompactB32(G1 + 2U * survStrF, G5 + 2U * strF, pSurvM);
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
    VecTwoDiff(G3, G4, G0, G1, G2, G5, survRep3);
    if (!meta.pwlAllZero) {
        SymPhase1PwlAddCold(ubBase, runs, numRuns, T | (N_pad << 16U),
                            chunkM | (static_cast<uint32_t>(survReps) << 16U), 1U);
    }
    const uint64_t symGPack = static_cast<uint64_t>(SYM_ARENA_OFF) | (static_cast<uint64_t>(SYM_GRP_STRIDE) << 32U);
    const uint64_t symEPack = static_cast<uint64_t>(SYM_E0_OFF) | (static_cast<uint64_t>(SYM_E1_OFF) << 32U);
    const uint64_t cPack = static_cast<uint64_t>(survReps) | (meta.noWrap ? 256ULL : 0ULL) | (1ULL << 9U);
    DirectCartesianDS48Cold(ubBase, &meta, symGPack, symEPack, static_cast<uint64_t>(SYM_E2_OFF), cPack);
    __ubuf__ uint64_t* tb64 = UbPtr<uint64_t>(ubBase, H_TILE_BASE);
    for (uint32_t p = 0U; p < 16U; ++p) {
        tb64[p] = static_cast<uint64_t>(tbLocal[2U * p]) | (static_cast<uint64_t>(tbLocal[2U * p + 1U]) << 32U);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    ExpandVectorPrefixGatherCold(ubBase, chunkM, survStrF);
}

__aicore__ inline void SymChunkEvalDS48(
    uint64_t ubBase, BoxMeta& meta, uint32_t T, uint32_t N_pad, const TileRun* runs,
    uint32_t numRuns, uint32_t chunkM, uint32_t totalSurv, const uint32_t* tbLocal)
{
    if (totalSurv == 0U) {
        float negInf = -__builtin_inff();
        vector_dup(UbPtr<float>(ubBase, SYM_E0_OFF), negInf, static_cast<uint8_t>(chunkM), 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        return;
    }
    if (totalSurv < 1600U) {
        SymChunkCompactDS48(ubBase, meta, T, N_pad, runs, numRuns, chunkM, totalSurv, tbLocal);
        return;
    }
    __ubuf__ float* G0 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 0U * SYM_GRP_STRIDE);
    __ubuf__ float* G1 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 1U * SYM_GRP_STRIDE);
    __ubuf__ float* G2 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 2U * SYM_GRP_STRIDE);
    __ubuf__ float* G3 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 3U * SYM_GRP_STRIDE);
    __ubuf__ float* G4 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 4U * SYM_GRP_STRIDE);
    __ubuf__ float* G5 = UbPtr<float>(ubBase, SYM_ARENA_OFF + 5U * SYM_GRP_STRIDE);
    VecTwoDiff(G0, G1, G4, G5, G2, G3, static_cast<uint8_t>(chunkM * 3U));
    if (!meta.pwlAllZero) {
        SymPhase1PwlAddCold(ubBase, runs, numRuns, T | (N_pad << 16U), chunkM, 0U);
    }
    const uint64_t symGPack = static_cast<uint64_t>(SYM_ARENA_OFF) | (static_cast<uint64_t>(SYM_GRP_STRIDE) << 32U);
    const uint64_t symEPack = static_cast<uint64_t>(SYM_E0_OFF) | (static_cast<uint64_t>(SYM_E1_OFF) << 32U);
    const uint64_t oPack = static_cast<uint64_t>(SYM_E0_OFF) | (static_cast<uint64_t>(H_MASK2) << 32U);
    const uint64_t cPack = static_cast<uint64_t>(chunkM) | (meta.noWrap ? 256ULL : 0ULL);
    DirectCartesianDS48Cold(ubBase, &meta, symGPack, symEPack, oPack, cPack);
}

__aicore__ inline void SymChunkWriteWs(
    uint64_t ubBase, __gm__ float* wsTileGm, uint32_t T,
    const TileRun* runs, uint32_t numRuns, uint32_t chunkM, bool moreChunks)
{
    __ubuf__ float* E0 = UbPtr<float>(ubBase, SYM_E0_OFF);
    __ubuf__ float* E1 = UbPtr<float>(ubBase, SYM_E1_OFF);
    Transpose8x8TilesF32(E1, E0, chunkM);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint16_t loDstStride = static_cast<uint16_t>((T - 1U) * 8U);
    for (uint32_t r = 0U; r < numRuns; ++r) {
        const uint32_t ti = runs[r].ti, tj0 = runs[r].tj0, len = runs[r].len, off = runs[r].dstTileOff;
        const uint64_t offUp = (static_cast<uint64_t>(ti) * T + tj0) * 64ULL;
        copy_ubuf_to_gm(wsTileGm + offUp, E0 + off * 64U, 0, 1U, static_cast<uint16_t>(len * 8U), 0U, 0U);
        const uint32_t skip = (tj0 == ti) ? 1U : 0U;
        if (len > skip) {
            const uint32_t loLen = len - skip;
            const uint32_t loTj0 = tj0 + skip;
            const uint64_t offLo = (static_cast<uint64_t>(loTj0) * T + ti) * 64ULL;
            copy_ubuf_to_gm(wsTileGm + offLo, E1 + (off + skip) * 64U, 0,
                            static_cast<uint16_t>(loLen), 8U, 0U, loDstStride);
        }
    }
    if (moreChunks) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
}

} // namespace NsDirectSym

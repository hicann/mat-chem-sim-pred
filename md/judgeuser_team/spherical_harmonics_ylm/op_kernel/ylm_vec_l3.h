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

#define L3_UNP_DISJOINT 1
#define L3_EARLY_PK1 1

namespace NsSphericalHarmonicsYlm {

constexpr uint32_t kL3TileN = 896U;
constexpr uint32_t kL3SLaneFull = kL3TileN >> 4U;
constexpr uint32_t kL3OutB = 16U * (2U * kL3SLaneFull + 1U) * 32U;
constexpr uint32_t kL3InB = kL3TileN * 3U * 4U + 256U;
constexpr uint32_t kL3VaBase = 0U;
constexpr uint32_t kL3VaTailBase = 320U;
constexpr uint32_t kL3ScBase = 576U;
constexpr uint32_t kL3SBase = 1600U;
constexpr uint32_t kL3InBase = 118400U;
constexpr uint32_t kL3OutBase = 129408U;

constexpr uint32_t L3SlotOff(uint32_t i)
{
    constexpr uint32_t kO[26] = {
        84352U, 49728U, 26944U, 88576U, 3520U, 76544U, 70784U, 20672U, 80320U,
        57152U, 40128U, 62336U, 44288U, 111104U, 66176U, 16960U, 30592U, 114752U,
        96512U, 35904U, 53568U, 106048U, 101056U, 8512U, 92480U, 12544U
    };
    return kO[i];
}
template <uint32_t IDX> struct L3Off { static constexpr uint32_t val = L3SlotOff(IDX); };

struct VecL3ConstVa {
    uint64_t fullIn0[4];
    uint64_t unpDst[12];
    uint64_t fullDst0[4];
    uint64_t pkSrc0[4];
    uint64_t pkSrc1[4];
};
constexpr VecL3ConstVa MakeVecL3ConstVa()
{
    VecL3ConstVa t{};
    constexpr uint32_t inBlk = kL3InBase >> 5U, outBlk = kL3OutBase >> 5U, unpP[3] = {16U, 17U, 18U};
    uint32_t tmp[16] = {};
    for (uint32_t g = 0U; g < 16U; ++g) {
        tmp[g] = inBlk + g * 21U;
    }
    Pack16To4U64(t.fullIn0, tmp);
    for (uint32_t p = 0U; p < 3U; ++p) {
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t col = p * 8U + j;
            const uint32_t db = (L3SlotOff(unpP[col % 3U]) >> 5U) + 2U * (col / 3U);
            tmp[2U * j] = db;
            tmp[2U * j + 1U] = db + 1U;
        }
        Pack16To4U64(t.unpDst + p * 4U, tmp);
    }
    for (uint32_t g = 0U; g < 8U; ++g) {
        tmp[2U * g] = outBlk + g * 113U;
        tmp[2U * g + 1U] = outBlk + (g + 8U) * 113U;
    }
    Pack16To4U64(t.fullDst0, tmp);
    uint32_t chOff[16] = {};
    for (uint32_t j = 0U; j < 16U; ++j) {
        chOff[j] = L3SlotOff(j);
    }
    FillTableSrcVa(t.pkSrc0, chOff, 1U);
    FillTableSrcVa(t.pkSrc1, chOff + 8U, 1U);
    return t;
}
struct VecL3ConstVaHolder { static constexpr VecL3ConstVa val = MakeVecL3ConstVa(); };

__aicore__ inline void VecL3FillDynVa(__ubuf__ uint64_t* vaBase, uint32_t outBaseB, uint32_t reps8, event_t evId)
{
    constexpr uint32_t inBlkBase = kL3InBase >> 5U;
    const uint32_t outBlkBase = outBaseB >> 5U;
    const uint32_t inStep = 3U * reps8;
    const uint32_t grpBlk = 16U * reps8 + 1U;
    #pragma clang loop unroll(full)
    for (uint32_t k = 0U; k < 4U; ++k) {
        const uint32_t g0 = 4U * k;
        const uint32_t h0 = 2U * k;
        vaBase[k] = Pack4U16Rt(inBlkBase + g0 * inStep, inBlkBase + (g0 + 1U) * inStep,
                               inBlkBase + (g0 + 2U) * inStep, inBlkBase + (g0 + 3U) * inStep);
        vaBase[24U + k] = Pack4U16Rt(outBlkBase + h0 * grpBlk, outBlkBase + (h0 + 8U) * grpBlk,
                                     outBlkBase + (h0 + 1U) * grpBlk, outBlkBase + (h0 + 9U) * grpBlk);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(evId);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evId);
    __ubuf__ int16_t* const v16 = reinterpret_cast<__ubuf__ int16_t*>(vaBase);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(v16 + 16U, v16, static_cast<int16_t>(1), 1U, 1U, 1U, 8U, 8U);
    vadds(v16 + 32U, v16, static_cast<int16_t>(2), 1U, 1U, 1U, 8U, 8U);
    vadds(v16 + 112U, v16 + 96U, static_cast<int16_t>(1), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void VecL3InitVa(__ubuf__ uint64_t* va, uint32_t firstReps8)
{
    constexpr VecL3ConstVa kC = VecL3ConstVaHolder::val;
    #pragma clang loop unroll(full)
    for (uint32_t k = 0U; k < 4U; ++k) {
        va[12U + k] = kC.unpDst[k];
        va[16U + k] = kC.unpDst[4U + k];
        va[20U + k] = kC.unpDst[8U + k];
        va[32U + k] = kC.pkSrc0[k];
        va[36U + k] = kC.pkSrc1[k];
    }
    if (__builtin_expect(firstReps8 == 7U, 1)) {
        #pragma clang loop unroll(full)
        for (uint32_t k = 0U; k < 4U; ++k) {
            va[k] = kC.fullIn0[k];
            va[24U + k] = kC.fullDst0[k];
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        __ubuf__ int16_t* const v16 = reinterpret_cast<__ubuf__ int16_t*>(va);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(v16 + 16U, v16, static_cast<int16_t>(1), 1U, 1U, 1U, 8U, 8U);
        vadds(v16 + 32U, v16, static_cast<int16_t>(2), 1U, 1U, 1U, 8U, 8U);
        vadds(v16 + 112U, v16 + 96U, static_cast<int16_t>(1), 1U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
    } else {
        VecL3FillDynVa(va, kL3OutBase, firstReps8, EVENT_ID0);
    }
}

__aicore__ inline void VecL3WavesLo(uint8_t reps, __ubuf__ uint64_t* va, __ubuf__ uint64_t* vaOut)
{
#define P3(idx) L3Off<idx>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    constexpr float kQ32s = cf.sc[3][2][1] / cf.sc[2][2][0];
    const bool needBarL3 = (reps < 14U);
    MulR(P3(19U), P3(16U), P3(16U), reps);
    MulR(P3(20U), P3(17U), P3(17U), reps);
    MulR(P3(25U), P3(18U), P3(18U), reps);
    pipe_barrier(PIPE_V);
    AddR(P3(21U), P3(19U), P3(20U), reps);
    AddsR(P3(22U), P3(25U), 1.0e-30f, reps);
    pipe_barrier(PIPE_V);
    AddR(P3(4U), P3(21U), P3(22U), reps);
    pipe_barrier(PIPE_V);
    SqrtR(P3(23U), P3(4U), reps);
    vld_va_reg(VA0, vaOut, L128);
    vld_va_reg(VA2, va + 32U, L128);
    vld_va_reg(VA4, vaOut + 4U, L128);
    vld_va_reg(VA6, va + 36U, L128);
    pipe_barrier(PIPE_V);
    DivBrcR(P3(24U), kL3SBase, P3(23U), reps);
    vld_va_reg(VA1, vaOut, H128);
    pipe_barrier(PIPE_V);
    MulR(P3(3U), P3(16U), P3(24U), reps);
    MulR(P3(1U), P3(17U), P3(24U), reps);
    MulR(P3(2U), P3(18U), P3(24U), reps);
    vld_va_reg(VA3, va + 32U, H128);
    if (__builtin_expect(needBarL3, 0)) {
        pipe_barrier(PIPE_V);
    }
    MulR(P3(19U), P3(3U), P3(3U), reps);
    MulR(P3(20U), P3(1U), P3(1U), reps);
    MulR(P3(10U), P3(3U), P3(1U), reps);
    MulR(P3(6U), P3(2U), P3(2U), reps);
    MulsR(P3(25U), P3(2U), cf.sc[2][1][1], reps);
    MulsR(P3(22U), P3(2U), kQ32s, reps);
    vld_va_reg(VA5, vaOut + 4U, H128);
    if (__builtin_expect(needBarL3, 0)) {
        pipe_barrier(PIPE_V);
    }
#undef P3
}

__aicore__ inline void VecL3WavesHi(uint8_t reps, __ubuf__ uint64_t* va)
{
#define P3(idx) L3Off<idx>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    const bool needBarL3 = (reps < 14U);
    SubR(P3(21U), P3(19U), P3(20U), reps);
    MulsR(P3(23U), P3(19U), 2.0f * cf.sc[3][3][0], reps);
    MulsR(P3(24U), P3(20U), -2.0f * cf.sc[3][3][0], reps);
    MulsR(P3(4U), P3(10U), 2.0f * cf.sc[2][2][0], reps);
    MulsR(P3(13U), P3(6U), cf.sc[2][0][2], reps);
    MulsR(P3(12U), P3(6U), cf.sc[3][0][3], reps);
    MulsR(P3(11U), P3(6U), cf.sc[3][1][2], reps);
    MulR(P3(5U), P3(25U), P3(1U), reps);
    MulR(P3(7U), P3(25U), P3(3U), reps);
    vld_va_reg(VA7, va + 36U, H128);
    if (__builtin_expect(needBarL3, 0)) {
        pipe_barrier(PIPE_V);
    }
    MulsR(P3(8U), P3(21U), cf.sc[2][2][0], reps);
    AxpyR(P3(23U), P3(21U), cf.sc[3][3][0], reps);
    AxpyR(P3(24U), P3(21U), cf.sc[3][3][0], reps);
    MulR(P3(10U), P3(22U), P3(4U), reps);
    AddsR(P3(6U), P3(13U), cf.sc[2][0][0], reps);
    AddsR(P3(19U), P3(12U), cf.sc[3][0][1], reps);
    AddsR(P3(25U), P3(11U), cf.sc[3][1][0], reps);
    pipe_barrier(PIPE_V);
#undef P3
}

__aicore__ inline void VecL3StoreTile(
    GM_ADDR outGm, uint32_t pos, uint32_t cur, uint32_t curRound, uint32_t sLane, uint32_t outBaseB)
{
    __gm__ float* const gmOutF = reinterpret_cast<__gm__ float*>(outGm);
    if (cur == curRound) {
        copy_ubuf_to_gm(gmOutF + static_cast<uint64_t>(pos) * 16ULL,
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(outBaseB)),
                        0, 16U, static_cast<uint16_t>(2U * sLane), 1U, 0U);
        return;
    }
    const uint32_t safeSLane = (sLane > 0U) ? sLane : 1U;
    const uint32_t fullG = cur / safeSLane;
    const uint32_t remD = cur - fullG * safeSLane;
    if (fullG > 0U) {
        copy_ubuf_to_gm(gmOutF + static_cast<uint64_t>(pos) * 16ULL,
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(outBaseB)),
                        0, static_cast<uint16_t>(fullG), static_cast<uint16_t>(2U * safeSLane), 1U, 0U);
    }
    if (remD > 0U) {
        RawStoreF32(outGm, static_cast<uint64_t>(pos + fullG * safeSLane) * 16ULL,
                    outBaseB + fullG * (2U * safeSLane + 1U) * 32U, remD * 16U);
    }
}

__aicore__ inline void VecL3PackAndStore(
    volatile __ubuf__ uint64_t* sc, __ubuf__ uint64_t* va, uint32_t pos, uint32_t cur,
    uint32_t curRound, uint32_t sLane, uint32_t outBaseB, bool isFirst, bool useAltOut, bool preloadNext)
{
#define P3(idx) L3Off<idx>::val
    const uint8_t reps = static_cast<uint8_t>(curRound >> 6U);
    const uint8_t rS = static_cast<uint8_t>(sLane);
    const uint16_t rs = (sLane > 1U) ? 2U : 0U;
    if (!isFirst && !useAltOut) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    scatter_vnchwconv_b32(VA0, VA2, rS, rs, rs);
    MulR(P3(12U), P3(19U), P3(2U), reps);
    if (preloadNext) {
        vld_va_reg(VA0, va + 12U, L128);
        vld_va_reg(VA2, va, L128);
    }
    MulR(P3(13U), P3(25U), P3(3U), reps);
    MulR(P3(11U), P3(25U), P3(1U), reps);
    if (preloadNext) {
        vld_va_reg(VA1, va + 12U, H128);
    }
    MulR(P3(14U), P3(22U), P3(8U), reps);
    MulR(P3(9U), P3(1U), P3(23U), reps);
    MulR(P3(15U), P3(3U), P3(24U), reps);
    if (preloadNext) {
        vld_va_reg(VA3, va, H128);
    }
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA4, VA6, rS, rs, rs);
    const event_t evStore = useAltOut ? EVENT_ID1 : EVENT_ID0;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evStore);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evStore);
    VecL3StoreTile(reinterpret_cast<GM_ADDR>(sc[1]), pos, cur, curRound, sLane, outBaseB);
#undef P3
}

__aicore__ inline void VecL3UnpackAndPrefetch(
    volatile __ubuf__ uint64_t* sc, __ubuf__ uint64_t* va, __ubuf__ uint64_t* vaIn,
    uint32_t pos, uint32_t dirEnd, uint32_t cur, uint32_t curRound, uint32_t reps8,
    bool unp1Preloaded, bool hasNext)
{
    const uint16_t dRS = (reps8 > 1U) ? 16U : 0U;
    const uint16_t sRS = (reps8 > 1U) ? 3U : 0U;
    const uint8_t r8 = static_cast<uint8_t>(reps8);
    if (!unp1Preloaded) {
        vld_va_reg(VA0, va + 12U, L128);
        vld_va_reg(VA2, vaIn, L128);
        vld_va_reg(VA1, va + 12U, H128);
        vld_va_reg(VA3, vaIn, H128);
    }
    vld_va_reg(VA4, va + 16U, L128);
    vld_va_reg(VA6, vaIn + 4U, L128);
    vld_va_reg(VA5, va + 16U, H128);
    vld_va_reg(VA7, vaIn + 4U, H128);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (cur < curRound) {
        PadInTailF32(kL3InBase, cur, curRound);
    }
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    scatter_vnchwconv_b32(VA4, VA6, r8, dRS, sRS);
    vld_va_reg(VA0, va + 20U, L128);
    vld_va_reg(VA2, vaIn + 8U, L128);
    vld_va_reg(VA1, va + 20U, H128);
    vld_va_reg(VA3, vaIn + 8U, H128);
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    pipe_barrier(PIPE_V);
    if (hasNext) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        const uint32_t nPos = pos + kL3TileN;
        const uint32_t nRem = dirEnd - nPos;
        RawLoadF32(kL3InBase, reinterpret_cast<GM_ADDR>(sc[0]),
                   static_cast<uint64_t>(nPos) * 3ULL, ((nRem < kL3TileN) ? nRem : kL3TileN) * 3U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
}

__aicore__ inline void VecL3RunTiles(
    volatile __ubuf__ uint64_t* sc, __ubuf__ uint64_t* va, __ubuf__ uint64_t* vaT,
    uint32_t dirBegin, uint32_t dirEnd, uint32_t firstReps8, bool lastUsesAltOut)
{
    bool unp1Preloaded = false;
    for (uint32_t pos = dirBegin; ; pos += kL3TileN) {
        const uint32_t rem = dirEnd - pos;
        const uint32_t cur = (rem < kL3TileN) ? rem : kL3TileN;
        const uint32_t curRound = (cur + 127U) & ~127U;
        const uint32_t sLane = curRound >> 4U;
        const uint32_t reps8 = sLane >> 3U;
        const bool hasNext = (rem > kL3TileN);
        const bool useTail = (reps8 != firstReps8);
        const bool useAltOut = (pos > dirBegin) && !hasNext && (reps8 == 1U);
        const uint32_t outBaseB = useAltOut ? kL3InBase : kL3OutBase;
        if (__builtin_expect(useTail, 0)) {
            VecL3FillDynVa(vaT, outBaseB, reps8, EVENT_ID2);
        }
        VecL3UnpackAndPrefetch(sc, va, useTail ? vaT : va, pos, dirEnd, cur, curRound, reps8, unp1Preloaded, hasNext);
        VecL3WavesLo(static_cast<uint8_t>(curRound >> 6U), va, useTail ? (vaT + 24U) : (va + 24U));
        VecL3WavesHi(static_cast<uint8_t>(curRound >> 6U), va);
        const bool preloadNext = (rem > 2U * kL3TileN) || (hasNext && ((((rem - kL3TileN) + 127U) >> 7U) == firstReps8));
        VecL3PackAndStore(sc, va, pos, cur, curRound, sLane, outBaseB, pos == dirBegin, useAltOut, preloadNext);
        unp1Preloaded = preloadNext;
        if (!hasNext) {
            break;
        }
        if (!(lastUsesAltOut && (rem <= 2U * kL3TileN))) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}

__aicore__ inline void EvalVecL3(
    GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8)
{
    icache_preload(3);
    uint32_t dirBegin = 0U, dirEnd = 0U;
    if (!SplitDirsFast(totalDirs, baseB8, remB8, dirBegin, dirEnd)) {
        return;
    }
    const uint32_t myDirs = dirEnd - dirBegin;
    const uint32_t cur0 = (myDirs < kL3TileN) ? myDirs : kL3TileN;
    RawLoadF32(kL3InBase, directionGm, static_cast<uint64_t>(dirBegin) * 3ULL, cur0 * 3U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    DupR(kL3SBase, cf.s1, 1U);
    DupR(L3Off<0U>::val, cf.sc[0][0][0], 14U);
    const uint32_t firstReps8 = ((cur0 + 127U) & ~127U) >> 7U;
    uint32_t lastCur = myDirs;
    while (lastCur > kL3TileN) {
        lastCur -= kL3TileN;
    }
    const bool lastUsesAltOut = (myDirs > kL3TileN) && ((((lastCur + 127U) & ~127U) >> 7U) == 1U);
    volatile __ubuf__ uint64_t* const sc = reinterpret_cast<volatile __ubuf__ uint64_t*>(kL3ScBase);
    sc[0] = reinterpret_cast<uint64_t>(directionGm);
    sc[1] = reinterpret_cast<uint64_t>(ylmGm);
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(kL3VaBase);
    VecL3InitVa(va, firstReps8);
    set_ctrl(get_ctrl() & ~((3ULL << 6U) | (1ULL << 56U)));
    VecL3RunTiles(sc, va, reinterpret_cast<__ubuf__ uint64_t*>(kL3VaTailBase),
                  dirBegin, dirEnd, firstReps8, lastUsesAltOut);
}

}  // namespace NsSphericalHarmonicsYlm

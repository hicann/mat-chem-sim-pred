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

#include "ylm_tables.h"

namespace NsSphericalHarmonicsYlm {

constexpr uint32_t kL4MaxR = 7U;
constexpr uint32_t kL4TileN = 896U;
constexpr uint32_t kL4StrideBlks = 114U;
constexpr uint32_t kL4YlmBaseBlk = 2800U;
constexpr uint32_t kL4InBaseBlk = 5650U;
constexpr uint32_t kL4InBase = kL4InBaseBlk << 5U;
constexpr uint32_t kL4VaBase = 191552U;
constexpr uint32_t kL4S1Base = 194240U;

constexpr uint32_t L4YOff(uint32_t ch) { return (kL4YlmBaseBlk + ch * kL4StrideBlks) << 5U; }
constexpr uint32_t L4TOff(uint32_t ti)
{
    constexpr uint32_t kTO[16] = {
        384U, 4416U, 8192U, 11840U, 15872U, 19456U, 23040U, 26880U,
        30464U, 34048U, 37632U, 41216U, 44800U, 48768U, 52736U, 56576U
    };
    return kTO[ti];
}
template <uint32_t CH> struct L4YConst { static constexpr uint32_t val = L4YOff(CH); };
template <uint32_t TI> struct L4TConst { static constexpr uint32_t val = L4TOff(TI); };

struct VecL4UnpVa { uint64_t in0[4]; uint64_t unpDst[12]; uint64_t outDst0[4]; };
constexpr VecL4UnpVa MakeVecL4UnpVa()
{
    VecL4UnpVa t{};
    uint32_t tmp[16] = {};
    for (uint32_t g = 0U; g < 16U; ++g) {
        tmp[g] = kL4InBaseBlk + g * (3U * kL4MaxR);
    }
    Pack16To4U64(t.in0, tmp);
    constexpr uint32_t kUnp[3] = {4U, 7U, 10U};
    for (uint32_t p = 0U; p < 3U; ++p) {
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t col = p * 8U + j;
            const uint32_t db = kL4YlmBaseBlk + kUnp[col % 3U] * kL4StrideBlks + 2U * (col / 3U);
            tmp[2U * j] = db;
            tmp[2U * j + 1U] = db + 1U;
        }
        Pack16To4U64(t.unpDst + p * 4U, tmp);
    }
    constexpr uint32_t kGrpBlk = 25U * kL4MaxR;
    for (uint32_t g = 0U; g < 8U; ++g) {
        tmp[2U * g] = g * kGrpBlk;
        tmp[2U * g + 1U] = (g + 8U) * kGrpBlk;
    }
    Pack16To4U64(t.outDst0, tmp);
    return t;
}
struct VecL4UnpVaHolder { static constexpr VecL4UnpVa val = MakeVecL4UnpVa(); };

struct VecL4OutSrcVa { uint64_t w[32U * 4U]; };
constexpr VecL4OutSrcVa MakeVecL4OutSrcVa()
{
    VecL4OutSrcVa t{};
    uint32_t tmp[16] = {};
    for (uint32_t b0 = 0U; b0 < 25U; ++b0) {
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t idx = 8U * b0 + j;
            const uint32_t sb = kL4YlmBaseBlk + (idx % 25U) * kL4StrideBlks + 2U * (idx / 25U);
            tmp[j] = sb;
            tmp[j + 8U] = sb + 1U;
        }
        Pack16To4U64(t.w + b0 * 4U, tmp);
    }
    return t;
}
static const __gm__ VecL4OutSrcVa kL4OutSrcTbl __attribute__((aligned(512))) = MakeVecL4OutSrcVa();

__aicore__ inline void BuildL4Dst25(__ubuf__ int16_t* va16)
{
    __ubuf__ int16_t* const d16 = va16 + 6U * 16U;
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(va16 + 16U, va16, static_cast<int16_t>(1), 1U, 1U, 1U, 8U, 8U);
    vadds(va16 + 32U, va16, static_cast<int16_t>(2), 1U, 1U, 1U, 8U, 8U);
    vadds(d16 + 16U, d16, static_cast<int16_t>(1), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(d16 + 32U, d16, static_cast<int16_t>(2), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    vadds(d16 + 64U, d16, static_cast<int16_t>(4), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_vector_mask(~0ULL, ~0ULL);
    vadds(d16 + 128U, d16, static_cast<int16_t>(8), 1U, 1U, 1U, 8U, 8U);
    vadds(d16 + 256U, d16, static_cast<int16_t>(16), 1U, 1U, 1U, 8U, 8U);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(d16 + 384U, d16, static_cast<int16_t>(24), 1U, 1U, 1U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void VecL4FillDynVa(__ubuf__ uint64_t* va, uint32_t rCur, event_t evId)
{
    const uint32_t inStep = 3U * rCur;
    const uint32_t grpBlk = 25U * rCur;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0U; k < 4U; ++k) {
        const uint32_t g0 = 4U * k;
        const uint32_t h0 = 2U * k;
        va[k] = Pack4U16Rt(kL4InBaseBlk + g0 * inStep, kL4InBaseBlk + (g0 + 1U) * inStep,
                           kL4InBaseBlk + (g0 + 2U) * inStep, kL4InBaseBlk + (g0 + 3U) * inStep);
        va[24U + k] = Pack4U16Rt(h0 * grpBlk, (h0 + 8U) * grpBlk, (h0 + 1U) * grpBlk, (h0 + 9U) * grpBlk);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(evId);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evId);
    BuildL4Dst25(reinterpret_cast<__ubuf__ int16_t*>(va));
}

__aicore__ inline void VecL4InitVa(__ubuf__ uint64_t* va, uint32_t firstR)
{
    constexpr VecL4UnpVa kU = VecL4UnpVaHolder::val;
    set_ctrl(get_ctrl() & ~((3ULL << 6U) | (1ULL << 56U)));
    #pragma clang loop unroll(full)
    for (uint32_t k = 0U; k < 4U; ++k) {
        va[12U + k] = kU.unpDst[k];
        va[16U + k] = kU.unpDst[4U + k];
        va[20U + k] = kU.unpDst[8U + k];
    }
    if (__builtin_expect(firstR == kL4MaxR, 1)) {
        #pragma clang loop unroll(full)
        for (uint32_t k = 0U; k < 4U; ++k) {
            va[k] = kU.in0[k];
            va[24U + k] = kU.outDst0[k];
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        BuildL4Dst25(reinterpret_cast<__ubuf__ int16_t*>(va));
    } else {
        VecL4FillDynVa(va, firstR, EVENT_ID0);
    }
}

__aicore__ inline void VecL4WavesLo(uint8_t reps, __ubuf__ uint64_t* va, bool isFirst)
{
#define Y4(ch) L4YConst<ch>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    const bool needBar = (reps < 14U);
    MulR(Y4(23U), Y4(4U), Y4(4U), reps);
    MulR(Y4(11U), Y4(7U), Y4(7U), reps);
    MulR(Y4(8U), Y4(10U), Y4(10U), reps);
    vld_va_reg(VA0, va + 24U, L128);
    vld_va_reg(VA4, va + 28U, L128);
    pipe_barrier(PIPE_V);
    AddR(Y4(16U), Y4(23U), Y4(11U), reps);
    AddsR(Y4(12U), Y4(8U), 1.0e-30f, reps);
    vld_va_reg(VA1, va + 24U, H128);
    pipe_barrier(PIPE_V);
    AddR(Y4(22U), Y4(16U), Y4(12U), reps);
    vld_va_reg(VA5, va + 28U, H128);
    pipe_barrier(PIPE_V);
    SqrtR(Y4(23U), Y4(22U), reps);
    pipe_barrier(PIPE_V);
    DivBrcR(Y4(11U), kL4S1Base, Y4(23U), reps);
    pipe_barrier(PIPE_V);
    MulR(Y4(3U), Y4(4U), Y4(11U), reps);
    MulR(Y4(1U), Y4(7U), Y4(11U), reps);
    MulR(Y4(2U), Y4(10U), Y4(11U), reps);
    if (isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    }
    vld_va_reg(VA2, va + 128U, L128);
    vld_va_reg(VA6, va + 132U, L128);
    if (__builtin_expect(needBar, 0)) {
        pipe_barrier(PIPE_V);
    }
    MulR(Y4(15U), Y4(3U), Y4(3U), reps);
    MulR(Y4(16U), Y4(3U), Y4(1U), reps);
    MulR(Y4(11U), Y4(1U), Y4(1U), reps);
    MulR(Y4(22U), Y4(2U), Y4(2U), reps);
    MulsR(Y4(23U), Y4(2U), cf.sc[2][1][1], reps);
    vld_va_reg(VA3, va + 128U, H128);
    if (__builtin_expect(needBar, 0)) {
        pipe_barrier(PIPE_V);
    }
#undef Y4
}

__aicore__ inline void VecL4WavesMid(uint8_t reps, __ubuf__ uint64_t* va)
{
#define Y4(ch) L4YConst<ch>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    constexpr float kC41_3 = cf.sc[4][1][3] / cf.sc[2][1][1];
    constexpr float kC42_2 = cf.sc[4][2][2] / cf.sc[2][2][0];
    MulR(Y4(6U), Y4(16U), Y4(16U), reps);
    MulsR(Y4(4U), Y4(16U), 2.0f * cf.sc[2][2][0], reps);
    MulsR(Y4(21U), Y4(15U), 3.0f, reps);
    SubR(Y4(20U), Y4(15U), Y4(11U), reps);
    MulsR(Y4(9U), Y4(11U), 3.0f, reps);
    MulsR(Y4(10U), Y4(22U), cf.sc[3][0][3], reps);
    MulsR(Y4(19U), Y4(22U), cf.sc[3][1][2], reps);
    MulsR(Y4(18U), Y4(22U), cf.sc[4][0][4], reps);
    MulsR(Y4(13U), Y4(22U), kC41_3, reps);
    MulsR(Y4(12U), Y4(22U), kC42_2, reps);
    MulR(Y4(5U), Y4(23U), Y4(1U), reps);
    MulR(Y4(7U), Y4(23U), Y4(3U), reps);
    vld_va_reg(VA7, va + 132U, H128);
    if (__builtin_expect(reps < 14U, 0)) {
        pipe_barrier(PIPE_V);
    }
#undef Y4
}

__aicore__ inline void VecL4WavesHi(uint8_t reps, bool isFirst)
{
#define Y4(ch) L4YConst<ch>::val
#define T4(ti) L4TConst<ti>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    constexpr float kC41_1 = cf.sc[4][1][1] / cf.sc[2][1][1];
    constexpr float kC43_u = cf.sc[4][3][1] / cf.sc[2][1][1];
    constexpr float kQ32s = cf.sc[3][2][1] / cf.sc[2][2][0];
    constexpr float kC42_0 = cf.sc[4][2][0] / cf.sc[2][2][0];
    MulsR(Y4(24U), Y4(6U), -4.0f * cf.sc[4][4][0], reps);
    MulsR(Y4(8U), Y4(20U), cf.sc[2][2][0], reps);
    if (!isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    SubR(T4(5U), Y4(21U), Y4(11U), reps);
    MulR(T4(7U), Y4(20U), Y4(20U), reps);
    MulR(T4(8U), Y4(20U), Y4(16U), reps);
    SubR(T4(6U), Y4(15U), Y4(9U), reps);
    AddsR(T4(0U), Y4(10U), cf.sc[3][0][1], reps);
    AddsR(T4(1U), Y4(19U), cf.sc[3][1][0], reps);
    AddsR(T4(2U), Y4(18U), -cf.sc[4][0][4] * cf.r2s, reps);
    AddsR(T4(3U), Y4(13U), kC41_1, reps);
    AddsR(T4(4U), Y4(12U), kC42_0, reps);
    MulsR(T4(11U), Y4(1U), cf.sc[3][3][0], reps);
    MulsR(T4(12U), Y4(3U), cf.sc[3][3][0], reps);
    MulsR(T4(13U), Y4(22U), cf.sc[2][0][2], reps);
    MulsR(T4(14U), Y4(2U), kQ32s, reps);
    AddsR(T4(15U), Y4(22U), -cf.r1s, reps);
    MulsR(T4(9U), Y4(5U), kC43_u, reps);
    MulsR(T4(10U), Y4(7U), kC43_u, reps);
    if (__builtin_expect(reps < 14U, 0)) {
        pipe_barrier(PIPE_V);
    }
#undef Y4
#undef T4
}

__aicore__ inline void VecL4WavesFinal(uint8_t reps)
{
#define Y4(ch) L4YConst<ch>::val
#define T4(ti) L4TConst<ti>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    AxpyR(Y4(24U), T4(7U), cf.sc[4][4][0], reps);
    MulsR(Y4(16U), T4(8U), 4.0f * cf.sc[4][4][0], reps);
    MulR(Y4(9U), T4(11U), T4(5U), reps);
    MulR(Y4(15U), T4(12U), T4(6U), reps);
    MulR(Y4(12U), T4(0U), Y4(2U), reps);
    MulR(Y4(13U), T4(1U), Y4(3U), reps);
    MulR(Y4(11U), T4(1U), Y4(1U), reps);
    MulR(Y4(19U), T4(3U), Y4(5U), reps);
    MulR(Y4(21U), T4(3U), Y4(7U), reps);
    MulR(Y4(18U), T4(4U), Y4(4U), reps);
    MulR(Y4(10U), T4(14U), Y4(4U), reps);
    MulR(Y4(14U), T4(14U), Y4(8U), reps);
    AddsR(Y4(6U), T4(13U), cf.sc[2][0][0], reps);
    MulR(Y4(20U), T4(15U), T4(2U), reps);
    MulR(Y4(22U), T4(4U), Y4(8U), reps);
    MulR(Y4(17U), T4(9U), T4(5U), reps);
    MulR(Y4(23U), T4(10U), T4(6U), reps);
    pipe_barrier(PIPE_V);
#undef Y4
#undef T4
}

__aicore__ inline void VecL4PackAndStore(
    GM_ADDR ylmGm, __ubuf__ uint64_t* va, uint32_t pos, uint32_t cur,
    uint32_t rCur, bool isFirst, bool hasNext)
{
    if (!isFirst) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }
    const uint8_t r8 = static_cast<uint8_t>(rCur);
    const uint16_t dRS = (rCur > 1U) ? 25U : 0U;
    const uint16_t sRS = (rCur > 1U) ? 16U : 0U;
    __ubuf__ uint64_t* vaD = va + 32U;
    __ubuf__ uint64_t* vaS = va + 136U;
    #pragma clang loop unroll(disable)
    for (uint32_t it = 0U; it < 11U; ++it) {
        scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
        vld_va_reg(VA0, vaD, L128);
        vld_va_reg(VA2, vaS, L128);
        vld_va_reg(VA1, vaD, H128);
        vld_va_reg(VA3, vaS, H128);
        scatter_vnchwconv_b32(VA4, VA6, r8, dRS, sRS);
        vld_va_reg(VA4, vaD + 4U, L128);
        vld_va_reg(VA6, vaS + 4U, L128);
        vld_va_reg(VA5, vaD + 4U, H128);
        vld_va_reg(VA7, vaS + 4U, H128);
        vaD += 8U;
        vaS += 8U;
    }
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    vld_va_reg(VA0, va + 120U, L128);
    vld_va_reg(VA2, va + 224U, L128);
    vld_va_reg(VA1, va + 120U, H128);
    vld_va_reg(VA3, va + 224U, H128);
    scatter_vnchwconv_b32(VA4, VA6, r8, dRS, sRS);
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    if (hasNext) {
        __gm__ uint8_t* const gmTile = reinterpret_cast<__gm__ uint8_t*>(
            reinterpret_cast<__gm__ float*>(ylmGm) + static_cast<uint64_t>(pos) * 25ULL);
        copy_ubuf_to_gm(gmTile, reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, 1880U, 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        copy_ubuf_to_gm(gmTile + 60160U, reinterpret_cast<__ubuf__ void*>(60160U), 0, 1U, 920U, 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    } else {
        RawStoreF32(ylmGm, static_cast<uint64_t>(pos) * 25ULL, 0U, cur * 25U);
    }
}

__aicore__ inline bool VecL4ProloguePad(uint32_t cur0Init, uint32_t firstR)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    const uint32_t cur0Round = firstR << 7U;
    DupR(kL4S1Base, cf.s1, 1U);
    DupR(L4YConst<0U>::val, cf.sc[0][0][0], static_cast<uint8_t>(firstR << 1U));
    const bool prePadded0 = ((cur0Init & 7U) == 0U) && (cur0Init < cur0Round);
    if (prePadded0) {
        const uint32_t validF = cur0Init * 3U;
        const uint32_t padF = cur0Round * 3U - validF;
        const uint32_t fullR = padF >> 6U;
        const uint32_t remF = padF & 63U;
        if (fullR > 0U) {
            DupR(kL4InBase + validF * 4U, 1.0f, static_cast<uint8_t>(fullR));
        }
        if (remF > 0U) {
            set_vector_mask(0ULL, (1ULL << remF) - 1ULL);
            DupR(kL4InBase + (validF + fullR * 64U) * 4U, 1.0f, 1U);
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
    return prePadded0;
}

__aicore__ inline void VecL4UnpackAndPrefetch(
    GM_ADDR directionGm, __ubuf__ uint64_t* va, uint32_t pos, uint32_t dirEnd,
    uint32_t cur, uint32_t rCur, bool skipPad, bool hasNext)
{
    vld_va_reg(VA0, va + 12U, L128);
    vld_va_reg(VA2, va, L128);
    vld_va_reg(VA4, va + 16U, L128);
    vld_va_reg(VA6, va + 4U, L128);
    vld_va_reg(VA1, va + 12U, H128);
    vld_va_reg(VA3, va, H128);
    vld_va_reg(VA5, va + 16U, H128);
    vld_va_reg(VA7, va + 4U, H128);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (cur < (rCur << 7U) && !skipPad) {
        PadInTailF32(kL4InBase, cur, rCur << 7U);
    }
    const uint8_t r8 = static_cast<uint8_t>(rCur);
    const uint16_t dRS = (rCur > 1U) ? 16U : 0U;
    const uint16_t sRS = (rCur > 1U) ? 3U : 0U;
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    scatter_vnchwconv_b32(VA4, VA6, r8, dRS, sRS);
    vld_va_reg(VA0, va + 20U, L128);
    vld_va_reg(VA2, va + 8U, L128);
    vld_va_reg(VA1, va + 20U, H128);
    vld_va_reg(VA3, va + 8U, H128);
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    pipe_barrier(PIPE_V);
    if (hasNext) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        const uint32_t nPos = pos + kL4TileN;
        const uint32_t nRem = dirEnd - nPos;
        RawLoadF32(kL4InBase, directionGm, static_cast<uint64_t>(nPos) * 3ULL,
                   ((nRem < kL4TileN) ? nRem : kL4TileN) * 3U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
}

__aicore__ inline void EvalVecL4(
    GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs, uint32_t baseB8, uint32_t remB8)
{
    uint32_t dirBegin = 0U, dirEnd = 0U;
    if (!SplitDirsFast(totalDirs, baseB8, remB8, dirBegin, dirEnd)) {
        return;
    }
    const uint32_t myDirs = dirEnd - dirBegin;
    const uint32_t cur0Init = (myDirs < kL4TileN) ? myDirs : kL4TileN;
    RawLoadF32(kL4InBase, directionGm, static_cast<uint64_t>(dirBegin) * 3ULL, cur0Init * 3U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawLoadTbl32B(kL4VaBase + 32U * 32U, kL4OutSrcTbl.w, 32U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    icache_preload(2);
    const uint32_t firstR = (((cur0Init + 127U) >> 7U) | 1U);
    const bool prePadded0 = VecL4ProloguePad(cur0Init, firstR);
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(kL4VaBase);
    VecL4InitVa(va, firstR);
    for (uint32_t pos = dirBegin; ; pos += kL4TileN) {
        const uint32_t rem = dirEnd - pos;
        const uint32_t cur = (rem < kL4TileN) ? rem : kL4TileN;
        const uint32_t rCur = (((cur + 127U) >> 7U) | 1U);
        const bool hasNext = (rem > kL4TileN);
        const bool isFirst = (pos == dirBegin);
        if (__builtin_expect(rCur != firstR, 0)) {
            VecL4FillDynVa(va, rCur, EVENT_ID2);
        }
        VecL4UnpackAndPrefetch(directionGm, va, pos, dirEnd, cur, rCur, isFirst && prePadded0, hasNext);
        const uint8_t reps = static_cast<uint8_t>(rCur << 1U);
        VecL4WavesLo(reps, va, isFirst);
        VecL4WavesMid(reps, va);
        VecL4WavesHi(reps, isFirst);
        VecL4WavesFinal(reps);
        VecL4PackAndStore(ylmGm, va, pos, cur, rCur, isFirst, hasNext);
        if (!hasNext) {
            break;
        }
    }
}

}  // namespace NsSphericalHarmonicsYlm

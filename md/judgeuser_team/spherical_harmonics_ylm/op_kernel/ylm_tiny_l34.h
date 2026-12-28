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

__aicore__ inline void WriteScalarL4Ext(__ubuf__ float* d, float px, float py, float pz)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    constexpr float k43DivK33 = cf.sc[4][3][1] / cf.sc[3][3][0];
    const float px2 = px * px, py2 = py * py, pz2 = pz * pz;
    const float c2 = px2 - py2, s2 = 2.0f * (px * py);
    const float q41 = pz * (cf.sc[4][1][3] * pz2 + cf.sc[4][1][1]);
    const float q42 = cf.sc[4][2][2] * pz2 + cf.sc[4][2][0];
    const float q43 = k43DivK33 * pz;
    const float s3 = py * (3.0f * px2 - py2), c3 = px * (px2 - 3.0f * py2);
    d[16] = (2.0f * cf.sc[4][4][0]) * (c2 * s2);
    d[17] = q43 * (cf.sc[3][3][0] * s3);
    d[18] = q42 * s2;
    d[19] = q41 * py;
    d[20] = (cf.sc[4][0][4] * pz2 + cf.sc[4][0][2]) * pz2 + cf.sc[4][0][0];
    d[21] = q41 * px;
    d[22] = q42 * c2;
    d[23] = q43 * (cf.sc[3][3][0] * c3);
    d[24] = cf.sc[4][4][0] * (c2 * c2 - s2 * s2);
}

template <bool WITH_L4>
static __aicore__ __attribute__((noinline)) void FixNearPoleAndStoreCold(
    GM_ADDR ylmGm, uint64_t outElemOff, uint32_t cur, uint32_t inBase)
{
    constexpr uint32_t kCh = WITH_L4 ? 25U : 16U;
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    __ubuf__ float* inF = UbF32(inBase);
    __ubuf__ float* outF = UbF32(0U);
    for (uint32_t t = 0U; t < cur; ++t) {
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (EvalNearPoleP1(inF[3U * t], inF[3U * t + 1U], inF[3U * t + 2U], px, py, pz)) {
            __ubuf__ float* d = outF + t * kCh;
            WriteScalarL3FromP1(d, px, py, pz, true);
            if constexpr (WITH_L4) {
                WriteScalarL4Ext(d, px, py, pz);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    RawStoreF32(ylmGm, outElemOff, 0U, cur * kCh);
}

static __aicore__ __attribute__((noinline)) void FixNearPoleAndStoreSmallL3Cold(
    GM_ADDR ylmGm, uint64_t outElemOff, uint32_t cur, uint32_t inBase)
{
    FixNearPoleAndStoreCold<false>(ylmGm, outElemOff, cur, inBase);
}

static __aicore__ __attribute__((noinline)) void FixNearPoleAndStoreSmallL4Cold(
    GM_ADDR ylmGm, uint64_t outElemOff, uint32_t cur, uint32_t inBase)
{
    FixNearPoleAndStoreCold<true>(ylmGm, outElemOff, cur, inBase);
}

__aicore__ inline void SmallL4WavesLo(uint64_t dirMask, __ubuf__ uint64_t* va)
{
#define S4S(slot) (kS4Base + (slot) * kS4S)
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    vmul(UbF32(S4S(35U)), UbF32(S4S(32U)), UbF32(S4S(32U)), 3U, 1U, 1U, 1U, 10U, 10U, 10U);
    MulR(S4S(38U), S4S(32U), S4S(33U), 1U);
    MulR(S4S(39U), S4S(32U), S4S(34U), 1U);
    MulR(S4S(40U), S4S(33U), S4S(34U), 1U);
    MulsR(S4S(75U), S4S(34U), cf.sc[3][2][1], 1U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vld_va_reg(VA0, va, L128);
    vld_va_reg(VA2, va + 16U, L128);
    vld_va_reg(VA4, va + 4U, L128);
    vld_va_reg(VA6, va + 20U, L128);
    pipe_barrier(PIPE_V);
    AddR(S4S(66U), S4S(35U), S4S(36U), 1U);
    SubR(S4S(41U), S4S(35U), S4S(36U), 1U);
    MulsR(S4S(42U), S4S(38U), 2.0f, 1U);
    AddsR(S4S(67U), S4S(37U), 1.0e-30f, 1U);
    vmuls(UbF32(S4S(76U)), UbF32(S4S(35U)), 3.0f, 2U, 1U, 1U, 10U, 10U);
    MulsR(kS4Np1Base, S4S(37U), 1.0e-4f, 1U);
    MulsR(kS4Np2Base, S4S(37U), 1.0e-12f, 1U);
    vld_va_reg(VA1, va, H128);
    pipe_barrier(PIPE_V);
    AddR(S4S(68U), S4S(66U), S4S(67U), 1U);
    vmuls(UbF32(S4S(43U)), UbF32(S4S(39U)), float(cf.sc[2][1][1]), 2U, 1U, 1U, 10U, 10U);
    SubR(S4S(78U), S4S(35U), S4S(77U), 1U);
    SubR(S4S(79U), S4S(76U), S4S(36U), 1U);
    SubR(S4S(80U), S4S(41U), S4S(42U), 1U);
    AddR(S4S(81U), S4S(41U), S4S(42U), 1U);
    SubR(kS4Np1Base, S4S(66U), kS4Np1Base, 1U);
    SubR(kS4Np2Base, S4S(66U), kS4Np2Base, 1U);
    vld_va_reg(VA3, va + 16U, H128);
    pipe_barrier(PIPE_V);
    DivR(S4S(69U), kS4S2Base, S4S(68U), 1U);
    set_vector_mask(0ULL, dirMask);
    MulR(kS4Np2Base, kS4Np1Base, kS4Np2Base, 1U);
    vld_va_reg(VA5, va + 4U, H128);
    pipe_barrier(PIPE_V);
#undef S4S
}

__aicore__ inline void SmallL4WavesHi(__ubuf__ uint64_t* va)
{
#define S4S(slot) (kS4Base + (slot) * kS4S)
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    constexpr float kC43S = cf.sc[4][3][1] / (cf.sc[3][3][0] * cf.sc[2][1][1]);
    vcmin(UbF32(kS4MinBase), UbF32(kS4Np2Base), 1U, 1U, 1U, 8U, ONLY_VALUE);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    set_vector_mask(~0ULL, ~0ULL);
    SqrtR(S4S(70U), S4S(69U), 1U);
    MulR(S4S(47U), S4S(37U), S4S(69U), 1U);
    vmul(UbF32(S4S(45U)), UbF32(S4S(78U)), UbF32(S4S(69U)), 2U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmul(UbF32(S4S(50U)), UbF32(S4S(80U)), UbF32(S4S(69U)), 2U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmul(UbF32(S4S(7U)), UbF32(S4S(41U)), UbF32(S4S(69U)), 4U, 1U, 1U, 1U, 10U, 10U, 0U);
    vld_va_reg(VA7, va + 20U, H128);
    pipe_barrier(PIPE_V);
    vmul(UbF32(S4S(29U)), UbF32(S4S(32U)), UbF32(S4S(70U)), 3U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmla(UbF32(S4S(0U)), UbF32(S4S(47U)), UbF32(S4S(54U)), 6U, 1U, 1U, 1U, 10U, 0U, 10U);
    AddsR(S4S(71U), S4S(47U), -cf.r1s, 1U);
    vmuls(UbF32(S4S(48U)), UbF32(S4S(45U)), float(cf.sc[3][3][0]), 2U, 1U, 1U, 10U, 10U);
    vmuls(UbF32(S4S(16U)), UbF32(S4S(7U)), float(cf.sc[2][2][0]), 2U, 1U, 1U, 10U, 10U);
    MulR(S4S(73U), S4S(50U), S4S(51U), 1U);
    MulR(S4S(72U), S4S(7U), S4S(8U), 1U);
    vmuls(UbF32(S4S(52U)), UbF32(S4S(9U)), float(kC43S), 2U, 1U, 1U, 10U, 10U);
    MulR(S4S(74U), S4S(75U), S4S(70U), 1U);
    pipe_barrier(PIPE_V);
    MulR(S4S(21U), S4S(1U), S4S(31U), 1U);
    vmul(UbF32(S4S(27U)), UbF32(S4S(29U)), UbF32(S4S(2U)), 2U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmul(UbF32(S4S(22U)), UbF32(S4S(7U)), UbF32(S4S(74U)), 2U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmul(UbF32(S4S(19U)), UbF32(S4S(29U)), UbF32(S4S(48U)), 2U, 1U, 1U, 1U, 10U, 10U, 10U);
    MulR(S4S(18U), S4S(71U), S4S(3U), 1U);
    vmul(UbF32(S4S(14U)), UbF32(S4S(9U)), UbF32(S4S(4U)), 2U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmul(UbF32(S4S(11U)), UbF32(S4S(7U)), UbF32(S4S(5U)), 2U, 1U, 1U, 1U, 10U, 10U, 0U);
    vmul(UbF32(S4S(25U)), UbF32(S4S(52U)), UbF32(S4S(48U)), 2U, 1U, 1U, 1U, 10U, 10U, 10U);
    MulsR(S4S(13U), S4S(73U), cf.sc[4][4][0], 1U);
    MulsR(S4S(24U), S4S(72U), 2.0f * cf.sc[4][4][0], 1U);
    pipe_barrier(PIPE_V);
#undef S4S
}

__aicore__ inline void SmallL4Prologue()
{
#define S4S(slot) (kS4Base + (slot) * kS4S)
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<4U>::val;
    constexpr float kC41_3 = cf.sc[4][1][3] / cf.sc[2][1][1];
    constexpr float kC41_1 = cf.sc[4][1][1] / cf.sc[2][1][1];
    DupR(kS4S2Base, cf.s1 * cf.s1, 1U);
    DupR(S4S(6U), cf.sc[0][0][0], 1U);
    vector_dup(UbF32(S4S(32U)), 1.0f, 3U, 1U, 1U, 10U, 10U);
    DupR(S4S(54U), cf.sc[2][0][2], 1U);
    DupR(S4S(55U), cf.sc[3][0][3], 1U);
    DupR(S4S(56U), cf.sc[3][1][2], 1U);
    DupR(S4S(57U), cf.sc[4][0][4], 1U);
    DupR(S4S(58U), kC41_3, 1U);
    DupR(S4S(59U), cf.sc[4][2][2], 1U);
    DupR(S4S(0U), cf.sc[2][0][0], 1U);
    DupR(S4S(1U), cf.sc[3][0][1], 1U);
    DupR(S4S(2U), cf.sc[3][1][0], 1U);
    DupR(S4S(3U), -cf.sc[4][0][4] * cf.r2s, 1U);
    DupR(S4S(4U), kC41_1, 1U);
    DupR(S4S(5U), cf.sc[4][2][0], 1U);
    BuildMask3Small(kS4Mask3Base);
    pipe_barrier(PIPE_V);
#undef S4S
}

__aicore__ inline void SmallL4PackAndStore(__ubuf__ uint64_t* va, __ubuf__ uint32_t* msk68U,
                                          GM_ADDR ylmGm, uint32_t totalDirs)
{
    const uint8_t r16 = static_cast<uint8_t>((totalDirs + 15U) >> 4U);
    const uint16_t dRS = (r16 > 1U) ? 68U : 0U;
    const uint16_t sRS = (r16 > 1U) ? 2U : 0U;
    scatter_vnchwconv_b32(VA0, VA2, r16, dRS, sRS);
    scatter_vnchwconv_b32(VA4, VA6, r16, dRS, sRS);
    vld_va_reg(VA0, va + 8U, L128);
    vld_va_reg(VA2, va + 24U, L128);
    vld_va_reg(VA4, va + 12U, L128);
    vld_va_reg(VA6, va + 28U, L128);
    vld_va_reg(VA1, va + 8U, H128);
    vld_va_reg(VA3, va + 24U, H128);
    vld_va_reg(VA5, va + 12U, H128);
    vld_va_reg(VA7, va + 28U, H128);
    scatter_vnchwconv_b32(VA0, VA2, r16, dRS, sRS);
    scatter_vnchwconv_b32(VA4, VA6, r16, dRS, sRS);
    pipe_barrier(PIPE_V);
    const uint32_t q16 = totalDirs >> 4U;
    const uint32_t rem16 = totalDirs & 15U;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(q16 * 544U + rem16 * 32U + ((rem16 > 8U) ? 16U : 0U)));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(0U),
              reinterpret_cast<__ubuf__ uint32_t*>(kS4Tmp32Base), msk68U, 1U, 1U, 0U, 8U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    RawStoreF32(ylmGm, 0ULL, 0U, totalDirs * 25U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void EvalSmallL4Fast(GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs)
{
    __builtin_assume(totalDirs >= 1U && totalDirs <= 64U);
    RawLoadF32(kS4InBase, directionGm, 0ULL, totalDirs * 3U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawLoadTbl32B(kS4TblBase, kSmallL4FastTbl.va, 17U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    SmallL4Prologue();
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(kS4TblBase);
    __ubuf__ uint32_t* const msk68U = reinterpret_cast<__ubuf__ uint32_t*>(kS4TblBase + 256U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    UnpackXYZMask3(kS4Base + 32U * kS4S, kS4Base + 33U * kS4S, kS4Base + 34U * kS4S,
                   kS4InBase, kS4Mask3Base, totalDirs);
    SmallL4WavesLo((totalDirs >= 64U) ? ~0ULL : ((1ULL << totalDirs) - 1ULL), va);
    SmallL4WavesHi(va);
    SmallL4PackAndStore(va, msk68U, ylmGm, totalDirs);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    if (__builtin_expect(*UbF32(kS4MinBase) < 0.0f, 0)) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        FixNearPoleAndStoreSmallL4Cold(ylmGm, 0ULL, totalDirs, kS4InBase);
    }
}

__aicore__ inline void Tiny16L3WavesLo(uint64_t dirMask)
{
#define T3B(s) (3072U + (s) * 64U)
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    MulR(T3B(28U), T3B(24U), T3B(24U), 1U);
    set_vector_mask(0ULL, 0xFFFFULL);
    MulR(T3B(32U), T3B(24U), T3B(25U), 1U);
    MulR(T3B(33U), T3B(25U), T3B(26U), 1U);
    MulR(T3B(34U), T3B(24U), T3B(26U), 1U);
    MulsR(T3B(54U), T3B(26U), cf.sc[3][2][1], 1U);
    pipe_barrier(PIPE_V);
    AddR(T3B(47U), T3B(28U), T3B(29U), 1U);
    SubR(T3B(36U), T3B(28U), T3B(29U), 1U);
    MulsR(T3B(37U), T3B(32U), 2.0f, 1U);
    AddsR(T3B(48U), T3B(30U), 1.0e-30f, 1U);
    vmuls(UbF32(T3B(55U)), UbF32(T3B(28U)), 3.0f, 2U, 1U, 1U, 2U, 2U);
    MulsR(T3B(52U), T3B(30U), 1.0e-4f, 1U);
    MulsR(T3B(53U), T3B(30U), 1.0e-12f, 1U);
    pipe_barrier(PIPE_V);
    AddR(T3B(49U), T3B(47U), T3B(48U), 1U);
    vmuls(UbF32(T3B(38U)), UbF32(T3B(33U)), float(cf.sc[2][1][1]), 2U, 1U, 1U, 2U, 2U);
    SubR(T3B(57U), T3B(28U), T3B(56U), 1U);
    SubR(T3B(58U), T3B(55U), T3B(29U), 1U);
    SubR(T3B(52U), T3B(47U), T3B(52U), 1U);
    SubR(T3B(53U), T3B(47U), T3B(53U), 1U);
    pipe_barrier(PIPE_V);
    DivR(T3B(50U), 2048U, T3B(49U), 1U);
    set_vector_mask(0ULL, dirMask);
    MulR(T3B(53U), T3B(52U), T3B(53U), 1U);
    pipe_barrier(PIPE_V);
#undef T3B
}

__aicore__ inline void Tiny16L3WavesHi(__ubuf__ uint64_t* va)
{
#define T3B(s) (3072U + (s) * 64U)
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    vcmin(UbF32(1792U), UbF32(T3B(53U)), 1U, 1U, 1U, 8U, ONLY_VALUE);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    set_vector_mask(0ULL, 0xFFFFULL);
    SqrtR(T3B(51U), T3B(50U), 1U);
    MulR(T3B(42U), T3B(30U), T3B(50U), 1U);
    vmul(UbF32(T3B(40U)), UbF32(T3B(57U)), UbF32(T3B(50U)), 2U, 1U, 1U, 1U, 2U, 2U, 0U);
    vmul(UbF32(T3B(5U)), UbF32(T3B(36U)), UbF32(T3B(50U)), 4U, 1U, 1U, 1U, 2U, 2U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vld_va_reg(VA0, va, L128);
    vld_va_reg(VA2, va + 8U, L128);
    vld_va_reg(VA4, va + 4U, L128);
    vld_va_reg(VA6, va + 12U, L128);
    pipe_barrier(PIPE_V);
    vmul(UbF32(T3B(0U)), UbF32(T3B(24U)), UbF32(T3B(51U)), 3U, 1U, 1U, 1U, 2U, 2U, 0U);
    vmla(UbF32(T3B(12U)), UbF32(T3B(42U)), UbF32(2304U + 128U), 3U, 1U, 1U, 1U, 2U, 0U, 2U);
    vmuls(UbF32(T3B(44U)), UbF32(T3B(40U)), float(cf.sc[3][3][0]), 2U, 1U, 1U, 2U, 2U);
    vmuls(UbF32(T3B(10U)), UbF32(T3B(5U)), float(cf.sc[2][2][0]), 2U, 1U, 1U, 2U, 2U);
    MulR(T3B(46U), T3B(54U), T3B(51U), 1U);
    vld_va_reg(VA1, va, H128);
    vld_va_reg(VA3, va + 8U, H128);
    pipe_barrier(PIPE_V);
    MulR(T3B(22U), T3B(13U), T3B(2U), 1U);
    vmul(UbF32(T3B(20U)), UbF32(T3B(0U)), UbF32(T3B(14U)), 2U, 1U, 1U, 1U, 2U, 2U, 0U);
    vmul(UbF32(T3B(18U)), UbF32(T3B(5U)), UbF32(T3B(46U)), 2U, 1U, 1U, 1U, 2U, 2U, 0U);
    vmul(UbF32(T3B(16U)), UbF32(T3B(0U)), UbF32(T3B(44U)), 2U, 1U, 1U, 1U, 2U, 2U, 2U);
    vld_va_reg(VA5, va + 4U, H128);
    vld_va_reg(VA7, va + 12U, H128);
    pipe_barrier(PIPE_V);
#undef T3B
}

__aicore__ inline void EvalTiny16L3(GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs)
{
    __builtin_assume(totalDirs >= 3U && totalDirs <= 16U);
    constexpr uint32_t kInBase = 1024U, kMask3Base = 1536U, kS2Base = 2048U, kTblBase = 2304U;
    RawLoadF32(kInBase, directionGm, 0ULL, totalDirs * 3U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawLoadTbl32B(kTblBase, kTiny16L3Tbl.va, 4U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    DupR(kS2Base, cf.s1 * cf.s1, 1U);
    DupR(3072U + 24U * 64U, 1.0f, 1U);
    set_vector_mask(0ULL, 0xFFFFULL);
    DupR(kTblBase + 128U, cf.sc[2][0][2], 1U);
    DupR(kTblBase + 192U, cf.sc[3][0][3], 1U);
    DupR(kTblBase + 256U, cf.sc[3][1][2], 1U);
    DupR(3072U + 12U * 64U, cf.sc[2][0][0], 1U);
    DupR(3072U + 13U * 64U, cf.sc[3][0][1], 1U);
    DupR(3072U + 14U * 64U, cf.sc[3][1][0], 1U);
    DupR(3072U + 15U * 64U, cf.sc[0][0][0], 1U);
    BuildMask3Small(kMask3Base);
    pipe_barrier(PIPE_V);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    UnpackXYZMask3(3072U + 24U * 64U, 3072U + 25U * 64U, 3072U + 26U * 64U, kInBase, kMask3Base, totalDirs);
    Tiny16L3WavesLo((totalDirs >= 16U) ? 0xFFFFULL : ((1ULL << totalDirs) - 1ULL));
    Tiny16L3WavesHi(reinterpret_cast<__ubuf__ uint64_t*>(kTblBase));
    set_vector_mask(~0ULL, ~0ULL);
    scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
    scatter_vnchwconv_b32(VA4, VA6, 1U, 0U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    if (__builtin_expect(*UbF32(1792U) < 0.0f, 0)) {
        pipe_barrier(PIPE_V);
        FixNearPoleAndStoreSmallL3Cold(ylmGm, 0ULL, totalDirs, kInBase);
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ylmGm), reinterpret_cast<__ubuf__ void*>(0U),
                    0, 1U, static_cast<uint16_t>(totalDirs << 1U), 0U, 0U);
}

}  // namespace NsSphericalHarmonicsYlm

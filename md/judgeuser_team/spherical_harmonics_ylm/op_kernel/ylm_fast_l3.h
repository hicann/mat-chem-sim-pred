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

constexpr uint32_t kF3InBase = 20480U;
constexpr uint32_t kF3Mask3Base = 24832U;
constexpr uint32_t kF3VaBase = 25088U;
constexpr uint32_t kF3S2Base = 28032U;

constexpr uint32_t F3SlotOff(uint32_t i)
{
    constexpr uint32_t kO[47] = {
        75136U, 79936U, 40640U, 49984U, 45312U, 46848U, 56256U, 33408U,
        59520U, 99328U, 43776U, 54784U, 68864U, 78272U, 76736U, 65728U,
        90752U, 30848U, 105472U, 39040U, 28288U, 73600U, 102400U, 86080U,
        35968U, 70528U, 61312U, 58240U, 32128U, 29568U, 64384U, 67456U,
        72064U, 51712U, 95552U, 53056U, 34688U, 83008U, 89152U, 37312U,
        92416U, 62592U, 87616U, 48448U, 42176U, 84544U, 81472U
    };
    return kO[i];
}
template <uint32_t IDX> struct F3Off { static constexpr uint32_t val = F3SlotOff(IDX); };

struct FastL3ConstVa { uint64_t w[16]; };
constexpr FastL3ConstVa MakeFastL3ConstVa()
{
    FastL3ConstVa t{};
    uint32_t chOff[16] = {};
    for (uint32_t i = 0U; i < 16U; ++i) {
        chOff[i] = F3SlotOff(i);
    }
    FillInterleavedDstVa(t.w, 0U);
    FillTableSrcVa(t.w + 8U, chOff, 2U);
    return t;
}
static const __gm__ FastL3ConstVa kFastL3Va __attribute__((aligned(512))) = MakeFastL3ConstVa();

__aicore__ inline void FastL3WavesLo(uint8_t reps, __ubuf__ uint64_t* va)
{
#define F3(idx) F3Off<idx>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    constexpr float kQ32s = cf.sc[3][2][1] / cf.sc[2][2][0];
    MulR(F3(19U), F3(16U), F3(16U), reps);
    MulR(F3(20U), F3(17U), F3(17U), reps);
    MulR(F3(21U), F3(18U), F3(18U), reps);
    MulR(F3(22U), F3(16U), F3(17U), reps);
    MulR(F3(23U), F3(17U), F3(18U), reps);
    MulR(F3(24U), F3(16U), F3(18U), reps);
    MulsR(F3(27U), F3(18U), kQ32s, reps);
    pipe_barrier(PIPE_V);
    AddR(F3(25U), F3(19U), F3(20U), reps);
    SubR(F3(26U), F3(19U), F3(20U), reps);
    AddsR(F3(28U), F3(21U), 1.0e-30f, reps);
    MulsR(F3(35U), F3(19U), 3.0f, reps);
    MulsR(F3(36U), F3(20U), 3.0f, reps);
    pipe_barrier(PIPE_V);
    AddR(F3(29U), F3(25U), F3(28U), reps);
    MulsR(F3(30U), F3(23U), cf.sc[2][1][1], reps);
    MulsR(F3(31U), F3(24U), cf.sc[2][1][1], reps);
    SubR(F3(39U), F3(35U), F3(20U), reps);
    SubR(F3(40U), F3(19U), F3(36U), reps);
    pipe_barrier(PIPE_V);
    DivBrcR(F3(32U), kF3S2Base, F3(29U), reps);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vld_va_reg(VA0, va, L128);
    vld_va_reg(VA2, va + 8U, L128);
    vld_va_reg(VA4, va + 4U, L128);
    vld_va_reg(VA6, va + 12U, L128);
    pipe_barrier(PIPE_V);
#undef F3
}

__aicore__ inline void FastL3WavesHi(uint8_t reps, __ubuf__ uint64_t* va)
{
#define F3(idx) F3Off<idx>::val
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    SqrtR(F3(33U), F3(32U), reps);
    MulR(F3(34U), F3(21U), F3(32U), reps);
    MulR(F3(37U), F3(26U), F3(32U), reps);
    MulR(F3(38U), F3(22U), F3(32U), reps);
    MulR(F3(41U), F3(39U), F3(32U), reps);
    MulR(F3(42U), F3(40U), F3(32U), reps);
    MulR(F3(5U), F3(30U), F3(32U), reps);
    MulR(F3(7U), F3(31U), F3(32U), reps);
    vld_va_reg(VA1, va, H128);
    vld_va_reg(VA3, va + 8U, H128);
    pipe_barrier(PIPE_V);
    MulR(F3(3U), F3(16U), F3(33U), reps);
    MulR(F3(1U), F3(17U), F3(33U), reps);
    MulR(F3(2U), F3(18U), F3(33U), reps);
    MulR(F3(46U), F3(27U), F3(33U), reps);
    AxpyR(F3(6U), F3(34U), cf.sc[2][0][2], reps);
    AxpyR(F3(44U), F3(34U), cf.sc[3][0][3], reps);
    AxpyR(F3(45U), F3(34U), cf.sc[3][1][2], reps);
    MulsR(F3(43U), F3(41U), cf.sc[3][3][0], reps);
    MulsR(F3(40U), F3(42U), cf.sc[3][3][0], reps);
    MulsR(F3(4U), F3(38U), 2.0f * cf.sc[2][2][0], reps);
    MulsR(F3(8U), F3(37U), cf.sc[2][2][0], reps);
    vld_va_reg(VA5, va + 4U, H128);
    pipe_barrier(PIPE_V);
    MulR(F3(12U), F3(44U), F3(2U), reps);
    MulR(F3(13U), F3(45U), F3(3U), reps);
    MulR(F3(11U), F3(45U), F3(1U), reps);
    MulR(F3(14U), F3(46U), F3(8U), reps);
    MulR(F3(10U), F3(46U), F3(4U), reps);
    MulR(F3(9U), F3(1U), F3(43U), reps);
    MulR(F3(15U), F3(3U), F3(40U), reps);
    vld_va_reg(VA7, va + 12U, H128);
    pipe_barrier(PIPE_V);
#undef F3
}

__aicore__ inline void EvalFastL3(GM_ADDR directionGm, GM_ADDR ylmGm, uint64_t packedMeta)
{
    const uint32_t totalDirs = static_cast<uint32_t>(packedMeta);
    const uint32_t chunk = static_cast<uint32_t>(packedMeta >> 32U);
    __builtin_assume(totalDirs >= 65U && totalDirs <= 320U);
    const uint32_t dirBegin = static_cast<uint32_t>(get_block_idx()) * chunk;
    if (dirBegin >= totalDirs) {
        return;
    }
    const uint32_t rem = totalDirs - dirBegin;
    const uint32_t cur = (rem < chunk) ? rem : chunk;
    RawLoadF32(kF3InBase, directionGm, static_cast<uint64_t>(dirBegin) * 3ULL, cur * 3U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawLoadTbl32B(kF3VaBase, kFastL3Va.w, 4U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    const uint8_t reps = static_cast<uint8_t>((cur + 63U) >> 6U);
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    DupR(kF3S2Base, cf.s1 * cf.s1, 1U);
    DupR(F3Off<0U>::val, cf.sc[0][0][0], reps);
    DupR(F3Off<6U>::val, cf.sc[2][0][0], reps);
    DupR(F3Off<44U>::val, cf.sc[3][0][1], reps);
    DupR(F3Off<45U>::val, cf.sc[3][1][0], reps);
    if ((cur & 63U) != 0U) {
        const uint32_t lastOff = (static_cast<uint32_t>(reps) - 1U) * 256U;
        DupR(F3Off<16U>::val + lastOff, 1.0f, 1U);
        DupR(F3Off<17U>::val + lastOff, 1.0f, 1U);
        DupR(F3Off<18U>::val + lastOff, 1.0f, 1U);
    }
    BuildMask3Small(kF3Mask3Base);
    pipe_barrier(PIPE_V);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    UnpackXYZMask3(F3Off<16U>::val, F3Off<17U>::val, F3Off<18U>::val, kF3InBase, kF3Mask3Base, cur);
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(kF3VaBase);
    FastL3WavesLo(reps, va);
    FastL3WavesHi(reps, va);
    const uint8_t r16 = static_cast<uint8_t>((cur + 15U) >> 4U);
    const uint16_t dRS = (r16 > 1U) ? 32U : 0U;
    const uint16_t sRS = (r16 > 1U) ? 2U : 0U;
    scatter_vnchwconv_b32(VA0, VA2, r16, dRS, sRS);
    scatter_vnchwconv_b32(VA4, VA6, r16, dRS, sRS);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(ylmGm) + static_cast<uint64_t>(dirBegin) * 16ULL,
                    reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, static_cast<uint16_t>(cur << 1U), 0U, 0U);
}

__aicore__ inline void EvalScalarL3Tiny2(GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs)
{
    dc_preload(reinterpret_cast<__gm__ unsigned long*>(directionGm), 0);
    __builtin_assume(totalDirs >= 1U && totalDirs <= 2U);
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    const __gm__ float* const in0 = reinterpret_cast<const __gm__ float*>(directionGm);
    const __gm__ float* const in1 = in0 + ((totalDirs > 1U) ? 3U : 0U);
    __ubuf__ float* const d = UbF32(0U);
    const float dx0 = in0[0], dy0 = in0[1], dz0 = in0[2];
    const float dx1 = in1[0], dy1 = in1[1], dz1 = in1[2];
    const float rxy2_0 = dx0 * dx0 + dy0 * dy0, dz2_0 = dz0 * dz0;
    const float rxy2_1 = dx1 * dx1 + dy1 * dy1, dz2_1 = dz1 * dz1;
    const float sc0 = cf.s1 / __builtin_cce_sqrtf(rxy2_0 + dz2_0 + 1.0e-30f);
    const float sc1 = cf.s1 / __builtin_cce_sqrtf(rxy2_1 + dz2_1 + 1.0e-30f);
    WriteScalarL3FromP1(d, dx0 * sc0, dy0 * sc0, dz0 * sc0, true);
    WriteScalarL3FromP1(d + 16U, dx1 * sc1, dy1 * sc1, dz1 * sc1, true);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ylmGm), reinterpret_cast<__ubuf__ void*>(0U),
                    0, 1U, static_cast<uint16_t>(totalDirs << 1U), 0U, 0U);
    const bool anyNp = ((rxy2_0 - 1.0e-4f * dz2_0) * (rxy2_0 - 1.0e-12f * dz2_0) < 0.0f) ||
                       ((rxy2_1 - 1.0e-4f * dz2_1) * (rxy2_1 - 1.0e-12f * dz2_1) < 0.0f);
    if (__builtin_expect(!anyNp, 1)) {
        return;
    }
    for (uint32_t t = 0U; t < totalDirs; ++t) {
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (EvalNearPoleP1(in0[3U * t], in0[3U * t + 1U], in0[3U * t + 2U], px, py, pz)) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            WriteScalarL3FromP1(d, px, py, pz, true);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(ylmGm) + static_cast<uint64_t>(t) * 16ULL,
                            reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, 2U, 0U, 0U);
        }
    }
}

}  // namespace NsSphericalHarmonicsYlm

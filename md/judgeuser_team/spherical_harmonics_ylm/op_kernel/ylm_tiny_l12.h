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

__aicore__ inline void Tiny16L1Compute(uint32_t kTblBase, uint32_t kS1Base, uint32_t kVXYZ, uint32_t kVSQ)
{
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kTblBase));
    MulR(kVSQ, kVXYZ, kVXYZ, 1U);
    vld_va_reg(VA0, va + 0U, L128);
    vld_va_reg(VA2, va + 4U, L128);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    AddR(kVSQ, kVSQ, kVSQ + 64U, 1U);
    AddsR(kVSQ + 128U, kVSQ + 128U, 2.5243549e-29f, 1U);
    vld_va_reg(VA1, va + 0U, H128);
    pipe_barrier(PIPE_V);
    AddR(kVSQ, kVSQ, kVSQ + 128U, 1U);
    vld_va_reg(VA3, va + 4U, H128);
    pipe_barrier(PIPE_V);
    SqrtR(kVSQ, kVSQ, 1U);
    pipe_barrier(PIPE_V);
    DivR(kVSQ, kS1Base, kVSQ, 1U);
    pipe_barrier(PIPE_V);
    vmul(UbF32(kVXYZ), UbF32(kVXYZ), UbF32(kVSQ), 3U, 1U, 1U, 1U, 2U, 2U, 0U);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
}

template <bool ALIGNED32>
__aicore__ inline void EvalTiny16L1(GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs)
{
    constexpr uint32_t kInBase = 512U;
    constexpr uint32_t kTblBase = 1024U;
    constexpr uint32_t kS1Base = kTblBase + 256U;
    constexpr uint32_t kVXYZ = kTblBase + 384U;
    constexpr uint32_t kVSQ = 2176U;
    const uint32_t cnt3 = totalDirs * 3U;
    if constexpr (ALIGNED32) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kInBase),
                        reinterpret_cast<__gm__ void*>(directionGm), 0, 1U, static_cast<uint16_t>(cnt3 >> 3U), 0U, 0U);
    } else {
        RawLoadF32(kInBase, directionGm, 0ULL, cnt3);
    }
    RawLoadTbl32B(kTblBase, kTiny16L1Tbl.va, 20U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ uint32_t* const inU = reinterpret_cast<__ubuf__ uint32_t*>(kInBase);
    __ubuf__ uint32_t* const mU = reinterpret_cast<__ubuf__ uint32_t*>(kTblBase + 64U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt3));
    for (uint32_t ch = 0U; ch < 6U; ++ch) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kVXYZ + (ch << 5U))),
                  inU, mU + (ch << 3U), 1U, 1U, 0U, 8U, 0U);
    }
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    Tiny16L1Compute(kTblBase, kS1Base, kVXYZ, kVSQ);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (ALIGNED32) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ylmGm), reinterpret_cast<__ubuf__ void*>(0U),
                        0, 1U, static_cast<uint16_t>(totalDirs >> 1U), 0U, 0U);
    } else {
        RawStoreF32(ylmGm, 0ULL, 0U, totalDirs << 2U);
    }
}

__aicore__ inline void FastL1Waves(uint8_t reps, uint32_t reps8, __ubuf__ uint64_t* va)
{
#define F1(idx) F1Off<idx>::val
    const uint16_t dRS = (reps8 > 1U) ? 16U : 0U;
    const uint16_t sRS = (reps8 > 1U) ? 3U : 0U;
    const uint8_t r8 = static_cast<uint8_t>(reps8);
    vld_va_reg(VA0, va + 12U, L128);
    vld_va_reg(VA2, va, L128);
    vld_va_reg(VA4, va + 16U, L128);
    vld_va_reg(VA6, va + 4U, L128);
    vld_va_reg(VA1, va + 12U, H128);
    vld_va_reg(VA3, va, H128);
    vld_va_reg(VA5, va + 16U, H128);
    vld_va_reg(VA7, va + 4U, H128);
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    scatter_vnchwconv_b32(VA4, VA6, r8, dRS, sRS);
    vld_va_reg(VA0, va + 20U, L128);
    vld_va_reg(VA2, va + 8U, L128);
    vld_va_reg(VA1, va + 20U, H128);
    vld_va_reg(VA3, va + 8U, H128);
    scatter_vnchwconv_b32(VA0, VA2, r8, dRS, sRS);
    pipe_barrier(PIPE_V);
    MulR(F1(4U), F1(3U), F1(3U), reps);
    MulR(F1(5U), F1(1U), F1(1U), reps);
    MulR(F1(6U), F1(2U), F1(2U), reps);
    pipe_barrier(PIPE_V);
    AddR(F1(4U), F1(4U), F1(5U), reps);
    AddsR(F1(6U), F1(6U), 1.0e-30f, reps);
    vld_va_reg(VA0, va + 24U, L128);
    vld_va_reg(VA2, va + 28U, L128);
    pipe_barrier(PIPE_V);
    AddR(F1(4U), F1(4U), F1(6U), reps);
    vld_va_reg(VA1, va + 24U, H128);
    pipe_barrier(PIPE_V);
    SqrtR(F1(4U), F1(4U), reps);
    vld_va_reg(VA3, va + 28U, H128);
    pipe_barrier(PIPE_V);
    DivBrcR(F1(4U), kF1S1Base, F1(4U), reps);
    pipe_barrier(PIPE_V);
    MulR(F1(3U), F1(3U), F1(4U), reps);
    MulR(F1(1U), F1(1U), F1(4U), reps);
    MulR(F1(2U), F1(2U), F1(4U), reps);
    pipe_barrier(PIPE_V);
#undef F1
}

__aicore__ inline void EvalFastL1(GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs)
{
    const uint32_t curRound = (totalDirs + 127U) & ~127U;
    const uint32_t sLane = curRound >> 4U;
    const uint32_t reps8 = sLane >> 3U;
    const uint8_t reps = static_cast<uint8_t>(curRound >> 6U);
    RawLoadF32(kF1InBase, directionGm, 0ULL, totalDirs * 3U);
    RawLoadTbl32B(kF1VaBase, kVaFastL1.w + (reps8 - 1U) * 32U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<1U>::val;
    DupR(kF1S1Base, cf.s1, 1U);
    DupR(F1Off<0U>::val, cf.sp[0][0][0], reps);
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(kF1VaBase);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (__builtin_expect(totalDirs < curRound, 0)) {
        PadInTailF32(kF1InBase, totalDirs, curRound);
    }
    FastL1Waves(reps, reps8, va);
    const uint8_t r2 = static_cast<uint8_t>(sLane >> 1U);
    scatter_vnchwconv_b32(VA0, VA2, r2, (r2 > 1U) ? 1U : 0U, (r2 > 1U) ? 4U : 0U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    RawStoreF32(ylmGm, 0ULL, 0U, totalDirs * 4U);
}

__aicore__ inline void Tiny16L2Waves(uint32_t kVaBase, uint32_t kS2Base)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<2U>::val;
    constexpr uint32_t kB = kTiny16L2Base;
    constexpr uint32_t kVP1 = kB, kVB = kB + 5U * 64U, kVY48 = kB + 10U * 64U, kVY6 = kB + 12U * 64U;
    constexpr uint32_t kVXYZ = kB + 16U * 64U, kVSQ = kB + 21U * 64U, kVCR = kB + 26U * 64U, kVA = kB + 31U * 64U;
    constexpr uint32_t kVRXY = kB + 36U * 64U, kVDZ2E = kB + 37U * 64U, kVR2 = kB + 38U * 64U;
    constexpr uint32_t kVINVR2 = kB + 40U * 64U, kVINVR = kB + 41U * 64U, kVPZ2 = kB + 42U * 64U;
    __ubuf__ uint64_t* const va = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kVaBase));
    MulR(kVSQ, kVXYZ, kVXYZ, 1U);
    set_vector_mask(0ULL, 0xFFFFULL);
    MulR(kVCR, kVXYZ, kVXYZ + 64U, 1U);
    MulR(kVCR + 64U, kVXYZ + 64U, kVXYZ + 128U, 1U);
    MulR(kVCR + 128U, kVXYZ, kVXYZ + 128U, 1U);
    pipe_barrier(PIPE_V);
    AddR(kVRXY, kVSQ, kVSQ + 64U, 1U);
    SubR(kVA, kVSQ, kVSQ + 64U, 1U);
    MulsR(kVA + 64U, kVCR, 2.0f, 1U);
    AddsR(kVDZ2E, kVSQ + 128U, 1.0e-30f, 1U);
    pipe_barrier(PIPE_V);
    AddR(kVR2, kVRXY, kVDZ2E, 1U);
    vmuls(UbF32(kVA + 128U), UbF32(kVCR + 64U), float(cf.sc[2][1][1]), 2U, 1U, 1U, 2U, 2U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vld_va_reg(VA0, va, L128);
    vld_va_reg(VA2, va + 8U, L128);
    vld_va_reg(VA4, va + 4U, L128);
    vld_va_reg(VA6, va + 12U, L128);
    pipe_barrier(PIPE_V);
    DivR(kVINVR2, kS2Base, kVR2, 1U);
    vld_va_reg(VA1, va, H128);
    vld_va_reg(VA3, va + 8U, H128);
    pipe_barrier(PIPE_V);
    SqrtR(kVINVR, kVINVR2, 1U);
    MulR(kVPZ2, kVSQ + 128U, kVINVR2, 1U);
    vmul(UbF32(kVB), UbF32(kVA), UbF32(kVINVR2), 4U, 1U, 1U, 1U, 2U, 2U, 0U);
    vld_va_reg(VA5, va + 4U, H128);
    pipe_barrier(PIPE_V);
    vmul(UbF32(kVP1), UbF32(kVXYZ), UbF32(kVINVR), 3U, 1U, 1U, 1U, 2U, 2U, 0U);
    vmuls(UbF32(kVY48), UbF32(kVB), float(cf.sc[2][2][0]), 2U, 1U, 1U, 2U, 2U);
    AxpyR(kVY6, kVPZ2, cf.sc[2][0][2], 1U);
    vld_va_reg(VA7, va + 12U, H128);
    pipe_barrier(PIPE_V);
}

template <bool ALIGNED32>
__aicore__ inline void EvalTiny16L2(GM_ADDR directionGm, GM_ADDR ylmGm, uint32_t totalDirs)
{
    constexpr uint32_t kInBase = 1664U, kMask9Base = 1920U, kMask3Base = 2176U;
    constexpr uint32_t kVaBase = 2432U, kS2Base = 2560U;
    const uint32_t cnt3 = totalDirs * 3U;
    if constexpr (ALIGNED32) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kInBase),
                        reinterpret_cast<__gm__ void*>(directionGm), 0, 1U, static_cast<uint16_t>(cnt3 >> 3U), 0U, 0U);
    } else {
        RawLoadF32(kInBase, directionGm, 0ULL, cnt3);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawLoadTbl32B(kVaBase, kTiny16L2Tbl.va, 4U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<2U>::val;
    DupR(kS2Base, cf.s1 * cf.s1, 1U);
    DupR(kTiny16L2Base + 16U * 64U, 1.0f, 1U);
    DupI32R(kMask9Base, 0x01FF01FF, 1U);
    set_vector_mask(0ULL, 0xFFFFULL);
    DupR(kTiny16L2Base + 15U * 64U, cf.sc[0][0][0], 1U);
    DupR(kTiny16L2Base + 12U * 64U, cf.sc[2][0][0], 1U);
    BuildMask3Small(kMask3Base);
    pipe_barrier(PIPE_V);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    UnpackXYZMask3(kTiny16L2Base + 16U * 64U, kTiny16L2Base + 17U * 64U,
                   kTiny16L2Base + 18U * 64U, kInBase, kMask3Base, cnt3 / 3U);
    Tiny16L2Waves(kVaBase, kS2Base);
    set_vector_mask(~0ULL, ~0ULL);
    scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
    scatter_vnchwconv_b32(VA4, VA6, 1U, 0U, 0U);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(totalDirs) * 16ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(0U),
              reinterpret_cast<__ubuf__ uint32_t*>(kTiny16L2TmpBase),
              reinterpret_cast<__ubuf__ uint32_t*>(kMask9Base), 1U, 1U, 0U, 8U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    RawStoreF32(ylmGm, 0ULL, 0U, totalDirs * 9U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

}  // namespace NsSphericalHarmonicsYlm

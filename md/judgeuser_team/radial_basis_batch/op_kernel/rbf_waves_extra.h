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

namespace NsRadialBasis {

__aicore__ inline __ubuf__ float* RbfUbC(uint32_t idx)
{
    return reinterpret_cast<__ubuf__ float*>(kGenOffConst + idx * kGenConstStr * 4U);
}

__aicore__ inline __ubuf__ float* RbfUbP(uint32_t idx)
{
    return reinterpret_cast<__ubuf__ float*>(kGenOffPlanes + idx * kGenPlaneByte);
}

__aicore__ inline __ubuf__ float* RbfUbS(uint32_t idx)
{
    return reinterpret_cast<__ubuf__ float*>(kGenOffS0E + idx * 1280U);
}

template <uint32_t MAX_NB, bool LOAD_VA>
__aicore__ inline void P5FromW3Lo(uint8_t reps)
{
    auto* ps0 = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* ps1 = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(4U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps2, ps0, ps0, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), ps0, RbfUbC(13U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(15U), ps0, RbfUbC(17U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(19U), ps0, RbfUbC(21U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(23U), ps0, RbfUbC(25U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), RbfUbC(15U), ps2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(19U), RbfUbC(23U), ps2, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(0U), RbfUbP(4U), RbfUbC(14U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps1, ps0, RbfUbC(19U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(4U), ps0, RbfUbC(19U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(5U), ps0, RbfUbC(19U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (LOAD_VA) {
        auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        vld_va_reg(VA0, vaBase, L128);
        vld_va_reg(VA2, vaBase + 4U, L128);
    }
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(1U), RbfUbC(4U), RbfUbP(0U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps3, ps1, RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(6U), ps1, RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(7U), ps1, RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(8U), ps1, RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(RbfUbP(6U), RbfUbP(0U), 0.0f, reps, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(4U), RbfUbP(0U), -1.0f, reps, 1U, 1U, 8U, 8U);
    if constexpr (LOAD_VA && MAX_NB > 8U) {
        auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
        vld_va_reg(VA4, vaBase + 8U, L128);
        vld_va_reg(VA6, vaBase + 12U, L128);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t MAX_NB, bool LOAD_VA>
__aicore__ inline void P5FromW3HiStage2(uint8_t reps, uint32_t uNb)
{
    if constexpr (MAX_NB > 8U) {
        vmla(RbfUbP(8U), RbfUbC(9U), RbfUbP(4U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vmla(RbfUbP(12U), RbfUbC(12U), RbfUbP(4U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vmla(RbfUbP(9U), RbfUbC(9U), RbfUbP(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vmla(RbfUbP(10U), RbfUbC(9U), RbfUbP(6U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vmla(RbfUbP(11U), RbfUbC(9U), RbfUbP(7U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        if (MAX_NB == 16U || uNb > 13U) {
            vmla(RbfUbP(13U), RbfUbC(12U), RbfUbP(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
            vmla(RbfUbP(14U), RbfUbC(12U), RbfUbP(6U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(RbfUbP(15U), RbfUbC(12U), RbfUbP(7U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
    (void)reps;
    (void)uNb;
    (void)LOAD_VA;
}

template <uint32_t MAX_NB, bool LOAD_VA>
__aicore__ inline void P5FromW3Hi(uint8_t reps, uint32_t uNb)
{
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    vmul(RbfUbP(2U), RbfUbC(7U), RbfUbP(0U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(3U), RbfUbC(6U), RbfUbP(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(9U), ps3, RbfUbC(8U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(10U), ps3, RbfUbC(8U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (MAX_NB > 8U) {
        vmul(ps2, ps3, RbfUbC(8U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vmla(RbfUbC(11U), ps3, RbfUbC(8U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    if constexpr (LOAD_VA) {
        auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
        vld_va_reg(VA1, vaBase, H128);
        vld_va_reg(VA3, vaBase + 4U, H128);
    }
    pipe_barrier(PIPE_V);
    vmla(RbfUbP(4U), RbfUbC(6U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(5U), RbfUbC(10U), RbfUbP(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(6U), RbfUbC(9U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(7U), RbfUbC(9U), RbfUbP(3U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (MAX_NB > 8U) {
        vmla(RbfUbC(12U), ps2, RbfUbC(11U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
        vmuls(RbfUbP(8U), RbfUbP(0U), -1.0f, reps, 1U, 1U, 8U, 8U);
        vmuls(RbfUbP(9U), RbfUbP(1U), -1.0f, reps, 1U, 1U, 8U, 8U);
        vmuls(RbfUbP(10U), RbfUbP(2U), -1.0f, reps, 1U, 1U, 8U, 8U);
        vmuls(RbfUbP(11U), RbfUbP(3U), -1.0f, reps, 1U, 1U, 8U, 8U);
        vadds(RbfUbP(12U), RbfUbP(2U), 0.0f, reps, 1U, 1U, 8U, 8U);
        if (MAX_NB == 16U || uNb > 13U) {
            vadds(RbfUbP(13U), RbfUbP(1U), 0.0f, reps, 1U, 1U, 8U, 8U);
            vadds(RbfUbP(14U), RbfUbP(0U), 0.0f, reps, 1U, 1U, 8U, 8U);
        }
        if constexpr (LOAD_VA) {
            auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
            vld_va_reg(VA5, vaBase + 8U, H128);
            vld_va_reg(VA7, vaBase + 12U, H128);
        }
    }
    pipe_barrier(PIPE_V);
    P5FromW3HiStage2<MAX_NB, LOAD_VA>(reps, uNb);
}

template <uint32_t MAX_NB, bool LOAD_VA = true>
__aicore__ inline void RawWaveCompressedP5Compute(
    __ubuf__ float* pBase, __ubuf__ float* ubDPtr, __ubuf__ int32_t* ubIdxPtr,
    uint8_t reps, uint32_t uNb, float r_c, float r_min)
{
    __ubuf__ float* p0 = pBase;
    __ubuf__ float* p3 = pBase + 3U * kGenPlaneStr;
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(kGenOffS4E);
    vmins(p0, ubDPtr, r_c, reps, 1U, 1U, 8U, 8U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(p3), ubIdxPtr, 31, reps, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmaxs(p0, p0, r_min, reps, 1U, 1U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(p3), reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbC(0U), p0, RbfUbC(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(2U), p0, RbfUbC(3U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbC(0U), RbfUbC(0U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(reinterpret_cast<__ubuf__ float*>(kGenOffS0E), RbfUbC(2U), RbfUbC(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(2U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbC(0U)), posMskPtr, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    P5FromW3Lo<MAX_NB, LOAD_VA>(reps);
    P5FromW3Hi<MAX_NB, LOAD_VA>(reps, uNb);
}

__aicore__ inline void P5DeferredMaskAndFinishNb8(__ubuf__ int32_t* ubIdxPtr)
{
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(kGenOffS4E);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vmul(RbfUbP(2U), RbfUbC(7U), RbfUbP(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(3U), RbfUbC(6U), RbfUbP(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(9U), ps3, RbfUbC(8U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(10U), ps3, RbfUbC(8U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(ps2), ubIdxPtr, 31, 1U, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmla(RbfUbP(4U), RbfUbC(6U), RbfUbP(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(5U), RbfUbC(10U), RbfUbP(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(6U), RbfUbC(9U), RbfUbP(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(7U), RbfUbC(9U), RbfUbP(3U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(ps2), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    for (uint32_t i = 0U; i < 8U; ++i) {
        vand(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(i)),
             reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(i)), posMskPtr, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void P5DeferredWaves1To8(__ubuf__ float* ubDPtr, float r_c, float r_min)
{
    auto* ps0 = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* ps1 = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    vmins(RbfUbP(0U), ubDPtr, r_c, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmaxs(RbfUbP(0U), RbfUbP(0U), r_min, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbC(0U), RbfUbP(0U), RbfUbC(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(2U), RbfUbP(0U), RbfUbC(3U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbC(0U), RbfUbC(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps0, RbfUbC(2U), RbfUbC(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(4U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps2, ps0, ps0, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), ps0, RbfUbC(13U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(15U), ps0, RbfUbC(17U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(19U), ps0, RbfUbC(21U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(23U), ps0, RbfUbC(25U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbC(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), RbfUbC(15U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(19U), RbfUbC(23U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(0U), RbfUbP(4U), RbfUbC(14U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps1, ps0, RbfUbC(19U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(4U), ps0, RbfUbC(19U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(5U), ps0, RbfUbC(19U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(1U), RbfUbC(4U), RbfUbP(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps3, ps1, RbfUbC(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(6U), ps1, RbfUbC(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(7U), ps1, RbfUbC(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(8U), ps1, RbfUbC(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(RbfUbP(6U), RbfUbP(0U), 0.0f, 1U, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(4U), RbfUbP(0U), -1.0f, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void P4Nb8WavesLo(__ubuf__ float* ubDPtr, __ubuf__ int32_t* ubIdxPtr,
                                    uint8_t reps, float r_c, float r_min)
{
    vmins(RbfUbP(0U), ubDPtr, r_c, reps, 1U, 1U, 8U, 8U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(RbfUbP(3U)), ubIdxPtr, 31, reps, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmaxs(RbfUbP(0U), RbfUbP(0U), r_min, reps, 1U, 1U, 8U, 8U);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbS(4U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(3U)), reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbC(0U), RbfUbP(0U), RbfUbC(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(2U), RbfUbP(0U), RbfUbC(3U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbC(0U), RbfUbC(0U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbS(1U), RbfUbC(2U), RbfUbC(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(2U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbC(0U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbS(4U)), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(12U), RbfUbC(2U), RbfUbC(13U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), RbfUbC(2U), RbfUbC(15U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(16U), RbfUbC(2U), RbfUbC(17U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(18U), RbfUbC(2U), RbfUbC(19U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(20U), RbfUbC(2U), RbfUbC(21U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(22U), RbfUbC(2U), RbfUbC(23U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(2U), RbfUbP(2U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbS(3U), RbfUbS(1U), RbfUbS(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(12U), RbfUbC(14U), RbfUbS(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(16U), RbfUbC(24U), RbfUbS(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(18U), RbfUbC(20U), RbfUbS(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(22U), RbfUbP(5U), RbfUbS(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RawWaveCompressedP4Nb8Compute(
    __ubuf__ float* pBase, __ubuf__ float* ubDPtr, __ubuf__ int32_t* ubIdxPtr,
    uint8_t reps, float r_c, float r_min)
{
    (void)pBase;
    P4Nb8WavesLo(ubDPtr, ubIdxPtr, reps, r_c, r_min);
    vmul(RbfUbP(4U), RbfUbP(2U), RbfUbP(4U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(12U), RbfUbC(16U), RbfUbS(3U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(18U), RbfUbC(22U), RbfUbS(3U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vector_dup(RbfUbC(4U), 2.0f, reps, 1U, 1U, 8U, 8U);
    vector_dup(RbfUbC(5U), 4.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(0U), RbfUbP(4U), RbfUbC(12U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbS(0U), RbfUbS(1U), RbfUbC(18U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(4U), RbfUbS(1U), RbfUbC(18U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(5U), RbfUbS(1U), RbfUbC(18U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vector_dup(RbfUbC(6U), 2.0f, reps, 1U, 1U, 8U, 8U);
    vector_dup(RbfUbC(7U), 3.0f, reps, 1U, 1U, 8U, 8U);
    vector_dup(RbfUbC(8U), 4.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(1U), RbfUbC(4U), RbfUbP(0U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbS(3U), RbfUbS(0U), RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(6U), RbfUbS(0U), RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(7U), RbfUbS(0U), RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(8U), RbfUbS(0U), RbfUbC(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(RbfUbP(6U), RbfUbP(0U), 0.0f, reps, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(4U), RbfUbP(0U), -1.0f, reps, 1U, 1U, 8U, 8U);
    vector_dup(RbfUbC(9U), 2.0f, reps, 1U, 1U, 8U, 8U);
    vector_dup(RbfUbC(10U), 3.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(2U), RbfUbC(7U), RbfUbP(0U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(3U), RbfUbC(6U), RbfUbP(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(9U), RbfUbS(3U), RbfUbC(8U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(10U), RbfUbS(3U), RbfUbC(8U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbP(4U), RbfUbC(6U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(5U), RbfUbC(10U), RbfUbP(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(6U), RbfUbC(9U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(7U), RbfUbC(9U), RbfUbP(3U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

}  // namespace NsRadialBasis

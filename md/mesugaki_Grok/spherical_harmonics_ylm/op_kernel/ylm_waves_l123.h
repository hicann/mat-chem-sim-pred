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

#include <cstdint>
#include "kernel_operator.h"
#include "ylm_common.h"

#ifdef __DAV_C220_VEC__

namespace ylm_v14 {

template <uint32_t LMAX>
struct YlmCoeffs2 {
    static constexpr float N1 = NormAt<LMAX>(1u);
    static constexpr float C22_ORIG = 3.0f * NormAt<LMAX>(5u);
    static constexpr float C21 = (6.0f * NormAt<LMAX>(5u)) / N1;
    static constexpr float C22 = C22_ORIG / N1;
    static constexpr float K21 = (3.0f * NormAt<LMAX>(4u)) / (N1 * N1);
    static constexpr float N3 = NormAt<LMAX>(3u) / N1;
};

template <uint32_t LMAX>
struct YlmCoeffs3 : YlmCoeffs2<LMAX> {
    using Base = YlmCoeffs2<LMAX>;
    static constexpr float K30 = NormAt<LMAX>(6u) / (Base::N1 * Base::N1);
    static constexpr float K31 = (1.5f * NormAt<LMAX>(7u)) / (Base::N1 * Base::N1);
    static constexpr float K32 = (15.0f * NormAt<LMAX>(8u)) / (Base::C22_ORIG * Base::N1);
    static constexpr float K33P = (30.0f * NormAt<LMAX>(9u)) / (Base::N1 * Base::N1);
};

struct YlmCoeffs4 : YlmCoeffs3<4u> {
    using Base = YlmCoeffs3<4u>;
    static constexpr float C33_ORIG = 15.0f * NormAt<4u>(9u);
    static constexpr float C44_ORIG = 105.0f * NormAt<4u>(14u);
    static constexpr float N10 = NormAt<4u>(10u) / (Base::N1 * Base::N1);
    static constexpr float K41_2 = (7.5f * NormAt<4u>(11u)) / (Base::N1 * Base::N1 * Base::N1);
    static constexpr float K42_2 = (15.0f * NormAt<4u>(12u)) / (Base::C22_ORIG * Base::N1);
    static constexpr float K43 = (105.0f * NormAt<4u>(13u)) / (C33_ORIG * Base::N1);
    static constexpr float K44 = C44_ORIG / (Base::C22_ORIG * Base::C22_ORIG);
    static constexpr float K44_2 = 2.0f * K44;
};

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void AmaxNormalize(uint8_t reps)
{
    vabs(UbF32<P::AMAX_T0>(), UbF32<P::IN_X>(), reps, 1, 1, 8, 8);
    vabs(UbF32<P::AMAX_T1>(), UbF32<P::IN_Y>(), reps, 1, 1, 8, 8);
    vabs(UbF32<P::AMAX_T2>(), UbF32<P::IN_Z>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32<P::AMAX_T0>(), UbF32<P::AMAX_T0>(), UbF32<P::AMAX_T1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32<P::AMAX_T0>(), UbF32<P::AMAX_T0>(), UbF32<P::AMAX_T2>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(UbF32<P::IN_X>(), UbF32<P::IN_X>(), UbF32<P::AMAX_T0>(), reps, 1, 1, 1, 8, 8, 8);
    vdiv(UbF32<P::IN_Y>(), UbF32<P::IN_Y>(), UbF32<P::AMAX_T0>(), reps, 1, 1, 1, 8, 8, 8);
    vdiv(UbF32<P::IN_Z>(), UbF32<P::IN_Z>(), UbF32<P::AMAX_T0>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void ComputeWavesL1(uint8_t reps)
{
    vmul(UbF32<P::X2>(), UbF32<P::IN_X>(), UbF32<P::IN_X>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y2>(), UbF32<P::IN_Y>(), UbF32<P::IN_Y>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Z2>(), UbF32<P::IN_Z>(), UbF32<P::IN_Z>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32<P::RHO2>(), UbF32<P::X2>(), UbF32<P::Y2>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32<P::R2>(), UbF32<P::RHO2>(), UbF32<P::Z2>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK) {
        float r2Min = R2_MIN_FAST;
        float r2Max = R2_MAX_FAST;
        vcmpvs_ge(UbU8<P::CMP_GE>(), UbF32<P::R2>(), r2Min, reps, 1, 1, 8, 8);
        vcmpvs_le(UbU8<P::CMP_LE>(), UbF32<P::R2>(), r2Max, reps, 1, 1, 8, 8);
    }
    vsqrt(UbF32<P::SQRT_R2>(), UbF32<P::R2>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK) {
        vand(UbU16<P::CMP_AND>(), UbU16<P::CMP_GE>(), UbU16<P::CMP_LE>(), 1, 1, 1, 1, 8, 8, 8);
    }
    vdiv(UbF32<P::K1>(), UbF32<P::N1_BUF>(), UbF32<P::SQRT_R2>(), reps, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
    vmul(UbF32<P::Y1>(), UbF32<P::IN_Y>(), UbF32<P::K1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y2O>(), UbF32<P::IN_Z>(), UbF32<P::K1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y3>(), UbF32<P::IN_X>(), UbF32<P::K1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK && P::VA_AFTER_W6 != 0u) {
        LoadSrcVA<P>(0u);
        LoadDstVA<P>();
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void WavesW1W2Quad(uint8_t reps)
{
    float c21 = YlmCoeffs2<P::LMAX>::C21;
    vmul(UbF32<P::X2>(), UbF32<P::IN_X>(), UbF32<P::IN_X>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y2>(), UbF32<P::IN_Y>(), UbF32<P::IN_Y>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Z2>(), UbF32<P::IN_Z>(), UbF32<P::IN_Z>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::XY>(), UbF32<P::IN_X>(), UbF32<P::IN_Y>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32<P::RHO2>(), UbF32<P::X2>(), UbF32<P::Y2>(), reps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32<P::DX2>(), UbF32<P::X2>(), UbF32<P::Y2>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::C21_XY>(), UbF32<P::XY>(), c21, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void WavesW3W4Core(uint8_t reps)
{
    float c22 = YlmCoeffs2<P::LMAX>::C22;
    vadd(UbF32<P::R2>(), UbF32<P::RHO2>(), UbF32<P::Z2>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::C22_DX2>(), UbF32<P::DX2>(), c22, reps, 1, 1, 8, 8);
    if constexpr (P::LMAX >= 3u) {
        vaxpy(UbF32<P::X2>(), UbF32<P::DX2>(), 0.5f, reps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (CHK) {
        float r2Min = R2_MIN_FAST;
        float r2Max = R2_MAX_FAST;
        vcmpvs_ge(UbU8<P::CMP_GE>(), UbF32<P::R2>(), r2Min, reps, 1, 1, 8, 8);
        vcmpvs_le(UbU8<P::CMP_LE>(), UbF32<P::R2>(), r2Max, reps, 1, 1, 8, 8);
    }
    vsqrt(UbF32<P::SQRT_R2>(), UbF32<P::R2>(), reps, 1, 1, 8, 8);
    vdiv(UbF32<P::INV_R2>(), UbF32<P::N1_BUF>(), UbF32<P::R2>(), reps, 1, 1, 1, 8, 0, 8);
    vaxpy(UbF32<P::Z2>(), UbF32<P::RHO2>(), -0.5f, reps, 1, 1, 8, 8);
    if constexpr (P::LMAX >= 3u) {
        vsub(UbF32<P::C3B>(), UbF32<P::X2>(), UbF32<P::RHO2>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void WavesL2Late(uint8_t reps)
{
    float k21 = YlmCoeffs2<2u>::K21;
    float n3 = YlmCoeffs2<2u>::N3;
    if constexpr (CHK) {
        vand(UbU16<P::CMP_AND>(), UbU16<P::CMP_GE>(), UbU16<P::CMP_LE>(), 1, 1, 1, 1, 8, 8, 8);
    }
    vmul(UbF32<P::INV_R>(), UbF32<P::SQRT_R2>(), UbF32<P::INV_R2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y4>(), UbF32<P::INV_R2>(), UbF32<P::C21_XY>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y8>(), UbF32<P::INV_R2>(), UbF32<P::C22_DX2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y6>(), UbF32<P::INV_R2>(), UbF32<P::Z2>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
    vmul(UbF32<P::Y2O>(), UbF32<P::IN_Z>(), UbF32<P::INV_R>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y3>(), UbF32<P::IN_X>(), UbF32<P::INV_R>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::Y6>(), UbF32<P::Y6>(), n3, reps, 1, 1, 8, 8);
    vmul(UbF32<P::Y1>(), UbF32<P::IN_Y>(), UbF32<P::INV_R>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<P::S21>(), UbF32<P::Y2O>(), k21, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK && P::VA_AFTER_W7 != 0u) {
        LoadSrcVA<P>(0u);
        LoadDstVA<P>();
    }
    vmul(UbF32<P::Y5>(), UbF32<P::S21>(), UbF32<P::Y1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y7>(), UbF32<P::S21>(), UbF32<P::Y3>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void ComputeWavesL2(uint8_t reps)
{
    WavesW1W2Quad<P>(reps);
    WavesW3W4Core<P, CHK>(reps);
    WavesL2Late<P, CHK>(reps);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void WavesW5L34(uint8_t reps)
{
    float k33p = YlmCoeffs3<P::LMAX>::K33P;
    float k31 = YlmCoeffs3<P::LMAX>::K31;
    if constexpr (CHK) {
        vand(UbU16<P::CMP_AND>(), UbU16<P::CMP_GE>(), UbU16<P::CMP_LE>(), 1, 1, 1, 1, 8, 8, 8);
    }
    vmul(UbF32<P::INV_R>(), UbF32<P::SQRT_R2>(), UbF32<P::INV_R2>(), reps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32<P::P30>(), UbF32<P::Z2>(), UbF32<P::RHO2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y4>(), UbF32<P::INV_R2>(), UbF32<P::C21_XY>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y8>(), UbF32<P::INV_R2>(), UbF32<P::C22_DX2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y6>(), UbF32<P::INV_R2>(), UbF32<P::Z2>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::A33>(), UbF32<P::INV_R2>(), k33p, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::A31_BASE>(), UbF32<P::INV_R2>(), k31, reps, 1, 1, 8, 8);
    if constexpr (P::LMAX == 4u) {
        float k42_2 = YlmCoeffs4::K42_2;
        vmuls(UbF32<P::A42_BASE>(), UbF32<P::INV_R2>(), k42_2, reps, 1, 1, 8, 8);
        vmul(UbF32<P::RHO2N>(), UbF32<P::INV_R2>(), UbF32<P::RHO2>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (CHK) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void WavesW6L34(uint8_t reps)
{
    float n3 = YlmCoeffs3<P::LMAX>::N3;
    vmul(UbF32<P::Y2O>(), UbF32<P::IN_Z>(), UbF32<P::INV_R>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y3>(), UbF32<P::IN_X>(), UbF32<P::INV_R>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::Y6>(), UbF32<P::Y6>(), n3, reps, 1, 1, 8, 8);
    vmul(UbF32<P::T3A>(), UbF32<P::A33>(), UbF32<P::X2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::T3B>(), UbF32<P::A33>(), UbF32<P::C3B>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::P30N>(), UbF32<P::INV_R2>(), UbF32<P::P30>(), reps, 1, 1, 1, 8, 8, 8);
    vaxpy(UbF32<P::RHO2>(), UbF32<P::Z2>(), 4.0f, reps, 1, 1, 8, 8);
    if constexpr (P::LMAX == 4u) {
        vmul(UbF32<P::RHO2N2>(), UbF32<P::RHO2N>(), UbF32<P::RHO2N>(), reps, 1, 1, 1, 8, 8, 8);
        vmul(UbF32<P::Y8SQ>(), UbF32<P::Y8>(), UbF32<P::Y8>(), reps, 1, 1, 1, 8, 8, 8);
        vmul(UbF32<P::Y4SQ>(), UbF32<P::Y4>(), UbF32<P::Y4>(), reps, 1, 1, 1, 8, 8, 8);
        vmul(UbF32<P::Y4Y8>(), UbF32<P::Y4>(), UbF32<P::Y8>(), reps, 1, 1, 1, 8, 8, 8);
    }
    vmul(UbF32<P::Y1>(), UbF32<P::IN_Y>(), UbF32<P::INV_R>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void WavesW8L3Core(uint8_t reps)
{
    vmul(UbF32<P::Y5>(), UbF32<P::S21>(), UbF32<P::Y1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y7>(), UbF32<P::S21>(), UbF32<P::Y3>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y10>(), UbF32<P::S32>(), UbF32<P::Y4>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y14>(), UbF32<P::S32>(), UbF32<P::Y8>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y11>(), UbF32<P::A31>(), UbF32<P::Y1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y13>(), UbF32<P::A31>(), UbF32<P::Y3>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y12>(), UbF32<P::S30>(), UbF32<P::Y2O>(), reps, 1, 1, 1, 8, 8, 8);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void WavesW7W8L3(uint8_t reps)
{
    float k30 = YlmCoeffs3<3u>::K30;
    float k21 = YlmCoeffs3<3u>::K21;
    float k32 = YlmCoeffs3<3u>::K32;
    vmul(UbF32<P::Y9>(), UbF32<P::T3A>(), UbF32<P::Y1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y15>(), UbF32<P::T3B>(), UbF32<P::Y3>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::A31>(), UbF32<P::A31_BASE>(), UbF32<P::RHO2>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::S30>(), UbF32<P::P30N>(), k30, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::S21>(), UbF32<P::Y2O>(), k21, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::S32>(), UbF32<P::Y2O>(), k32, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (CHK && P::VA_AFTER_W7 != 0u) {
        LoadSrcVA<P>(0u);
        LoadDstVA<P>();
    }
    WavesW8L3Core<P>(reps);
    pipe_barrier(PIPE_V);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void ComputeWavesL3(uint8_t reps)
{
    WavesW1W2Quad<P>(reps);
    WavesW3W4Core<P, CHK>(reps);
    WavesW5L34<P, CHK>(reps);
    WavesW6L34<P>(reps);
    WavesW7W8L3<P, CHK>(reps);
}

}  // namespace ylm_v14

#endif  // __DAV_C220_VEC__

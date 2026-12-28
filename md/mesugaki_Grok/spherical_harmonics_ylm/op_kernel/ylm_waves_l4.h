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
#include "ylm_waves_l123.h"

#ifdef __DAV_C220_VEC__

namespace ylm_v14 {

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void WavesW7L4(uint8_t reps)
{
    float k30 = YlmCoeffs4::K30;
    float k21 = YlmCoeffs4::K21;
    float k32 = YlmCoeffs4::K32;
    float k43 = YlmCoeffs4::K43;
    float k41_2 = YlmCoeffs4::K41_2;
    float k44_2 = YlmCoeffs4::K44_2;
    vmul(UbF32<P::Y9>(), UbF32<P::T3A>(), UbF32<P::Y1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y15>(), UbF32<P::T3B>(), UbF32<P::Y3>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::A31>(), UbF32<P::A31_BASE>(), UbF32<P::RHO2>(), reps, 1, 1, 1, 8, 8, 8);
    vsub(UbF32<P::P42>(), UbF32<P::RHO2>(), UbF32<P::Z2>(), reps, 1, 1, 1, 8, 8, 8);
    vaxpy(UbF32<P::RHO2N>(), UbF32<P::P30N>(), 1.3333333730697632f, reps, 1, 1, 8, 8);
    vmul(UbF32<P::P30N2>(), UbF32<P::P30N>(), UbF32<P::P30N>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::S30>(), UbF32<P::P30N>(), k30, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::S21>(), UbF32<P::Y2O>(), k21, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::S32>(), UbF32<P::Y2O>(), k32, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::S43>(), UbF32<P::Y2O>(), k43, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::S41>(), UbF32<P::Y2O>(), k41_2, reps, 1, 1, 8, 8);
    vmuls(UbF32<P::Y16>(), UbF32<P::Y4Y8>(), k44_2, reps, 1, 1, 8, 8);
    vsub(UbF32<P::Y8M4>(), UbF32<P::Y8SQ>(), UbF32<P::Y4SQ>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void WavesW8W9L4(uint8_t reps)
{
    float k44 = YlmCoeffs4::K44;
    float n10 = YlmCoeffs4::N10;
    WavesW8L3Core<P>(reps);
    vmul(UbF32<P::Y17>(), UbF32<P::S43>(), UbF32<P::Y9>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y23>(), UbF32<P::S43>(), UbF32<P::Y15>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::A42>(), UbF32<P::A42_BASE>(), UbF32<P::P42>(), reps, 1, 1, 1, 8, 8, 8);
    vaxpy(UbF32<P::P30N2>(), UbF32<P::RHO2N2>(), -1.875f, reps, 1, 1, 8, 8);
    vmul(UbF32<P::A41>(), UbF32<P::RHO2N>(), UbF32<P::S41>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::Y24>(), UbF32<P::Y8M4>(), k44, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32<P::Y18>(), UbF32<P::A42>(), UbF32<P::Y4>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y22>(), UbF32<P::A42>(), UbF32<P::Y8>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y19>(), UbF32<P::A41>(), UbF32<P::Y1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<P::Y21>(), UbF32<P::A41>(), UbF32<P::Y3>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<P::Y20>(), UbF32<P::P30N2>(), n10, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void ComputeWavesL4(uint8_t reps)
{
    WavesW1W2Quad<P>(reps);
    WavesW3W4Core<P, CHK>(reps);
    WavesW5L34<P, CHK>(reps);
    WavesW6L34<P>(reps);
    WavesW7L4<P>(reps);
    WavesW8W9L4<P>(reps);
}

}  // namespace ylm_v14

#endif  // __DAV_C220_VEC__

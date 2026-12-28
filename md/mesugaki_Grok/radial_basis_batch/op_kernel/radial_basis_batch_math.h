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

#include "radial_basis_batch_common.h"

#ifdef __DAV_C220_VEC__
namespace radial_opt {

struct DeltaTinyCoeffs {
    float sp1, sp0, sq1, sq0, cp1, cp0, cq1, cq0;
};

static __aicore__ __attribute__((always_inline)) inline void MakeDeltaTinyCoeffs(
    float invH2, DeltaTinyCoeffs& c) {
    float invH4 = invH2 * invH2;
    c.sp1 = SP1_U_F * invH2;
    c.sp0 = SP0_U_F * invH4;
    c.sq1 = SQ1_U_F * invH2;
    c.sq0 = SQ0_U_F * invH4;
    c.cp1 = CP1_U_F * invH2;
    c.cp0 = CP0_U_F * invH4;
    c.cq1 = CQ1_U_F * invH2;
    c.cq0 = CQ0_U_F * invH4;
}

template <bool USE_SCALAR_MASK, bool CLAMP_DONE, uint32_t R_IN, uint32_t CMP_OFF>
static __aicore__ __attribute__((always_inline)) inline void ClampAndSetCmpMask(
    float rc, bool allValid, uint8_t reps) {
    if constexpr (!CLAMP_DONE) {
        if (!allValid) {
            vmins(UbF32<R_IN>(), UbF32<R_IN>(), rc, reps, 1, 1, 8, 8);
            if constexpr (!USE_SCALAR_MASK) {
                set_cmpmask(UbU32<CMP_OFF>());
            }
            pipe_barrier(PIPE_V);
        }
    }
}

template <bool USE_SCALAR_MASK, uint32_t DST_OFF, uint32_t ZERO_B>
static __aicore__ __attribute__((always_inline)) inline void ApplyValidZeroMask(
    bool allValid, uint8_t reps, uint64_t validBits, uint64_t allMask) {
    if (!allValid) {
        if constexpr (!USE_SCALAR_MASK) {
            vsel(UbF32<DST_OFF>(), UbF32<DST_OFF>(), UbF32<ZERO_B>(),
                 reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        } else if (validBits != allMask) {
            set_vector_mask(0ULL, ~validBits);
            vector_dup(UbF32<DST_OFF>(), 0.0f, 1, 1, 1, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
}

template <bool COMPUTE_Q1, uint32_t R_IN, uint32_t F0, uint32_t F1, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void DeltaTinyPowersAndEnv(
    float rc, float rmin, float neg4d, bool isP5, uint8_t reps) {
    vadds(UbF32<O0>(), UbF32<R_IN>(), -rmin, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<R_IN>(), -rc, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<F0>(), UbF32<O0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F1>(), UbF32<O1>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<O0>(), UbF32<F0>(), UbF32<F0>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmuls(UbF32<O2>(), UbF32<F0>(), neg4d, reps, 1, 1, 8, 8);
    }
    if (__builtin_expect(isP5, 1)) {
        vmul(UbF32<E4>(), UbF32<F1>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O3, uint32_t O4, uint32_t O5>
static __aicore__ __attribute__((always_inline)) inline void DeltaTinyEvalQuadratics(
    float envScale, DeltaTinyCoeffs& c, bool isP5, uint8_t reps) {
    vadds(UbF32<O3>(), UbF32<O0>(), c.sp0, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<O0>(), c.sq0, reps, 1, 1, 8, 8);
    vadds(UbF32<O4>(), UbF32<O0>(), c.cp0, reps, 1, 1, 8, 8);
    vadds(UbF32<O5>(), UbF32<O0>(), c.cq0, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vaxpy(UbF32<O3>(), UbF32<F0>(), c.sp1, reps, 1, 1, 8, 8);
    vaxpy(UbF32<O1>(), UbF32<F0>(), c.sq1, reps, 1, 1, 8, 8);
    vaxpy(UbF32<O4>(), UbF32<F0>(), c.cp1, reps, 1, 1, 8, 8);
    vaxpy(UbF32<O5>(), UbF32<F0>(), c.cq1, reps, 1, 1, 8, 8);
    if (__builtin_expect(isP5, 1)) {
        vmul(UbF32<O0>(), UbF32<E4>(), UbF32<F1>(), reps, 1, 1, 1, 8, 8, 8);
    } else {
        vmul(UbF32<O0>(), UbF32<F1>(), UbF32<F1>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vmul(UbF32<F2>(), UbF32<O3>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F3>(), UbF32<O4>(), UbF32<O5>(), reps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<F0>(), UbF32<O0>(), envScale, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool COMPUTE_Q1, bool USE_SCALAR_MASK, bool CLAMP_DONE, bool TAIL_BARRIER,
          uint32_t R_IN, uint32_t CMP_OFF, uint32_t ZERO_B,
          uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O2, uint32_t O3, uint32_t O4, uint32_t O5>
static __aicore__ __attribute__((always_inline)) inline void ComputeBaseMathDeltaTiny(
    float rc, float rmin, float envScale, float neg4d, DeltaTinyCoeffs& c,
    bool isP5, bool allValid, uint8_t reps,
    uint64_t validBits = ~0ULL, uint64_t allMask = ~0ULL) {
    ClampAndSetCmpMask<USE_SCALAR_MASK, CLAMP_DONE, R_IN, CMP_OFF>(rc, allValid, reps);
    DeltaTinyPowersAndEnv<COMPUTE_Q1, R_IN, F0, F1, E4, O0, O1, O2>(rc, rmin, neg4d, isP5, reps);
    DeltaTinyEvalQuadratics<F0, F1, F2, F3, E4, O0, O1, O3, O4, O5>(envScale, c, isP5, reps);

    vmul(UbF32<O0>(), UbF32<F2>(), UbF32<F3>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmul(UbF32<O1>(), UbF32<F2>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    }
    ApplyValidZeroMask<USE_SCALAR_MASK, F0, ZERO_B>(allValid, reps, validBits, allMask);
    pipe_barrier(PIPE_V);

    vmul(UbF32<F0>(), UbF32<F0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmul(UbF32<E4>(), UbF32<O2>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    }
    if constexpr (TAIL_BARRIER) {
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t R_IN, uint32_t F0, uint32_t F1, uint32_t O0, uint32_t O1>
static __aicore__ __attribute__((always_inline)) inline void AlphaPrepInputsF32(
    float negRmin, float halfOmega, float envA, float envB, uint8_t reps) {
    vadds(UbF32<O0>(), UbF32<R_IN>(), negRmin, reps, 1, 1, 8, 8);
    vmuls(UbF32<O1>(), UbF32<R_IN>(), envA, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmuls(UbF32<F0>(), UbF32<O0>(), halfOmega, reps, 1, 1, 8, 8);
    vadds(UbF32<F1>(), UbF32<O1>(), envB, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t R_IN, uint32_t ONE16_OFF, uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3,
          uint32_t O0, uint32_t O1>
static __aicore__ __attribute__((always_inline)) inline void AlphaPrepInputsF16(
    float negRmin, float halfOmega, float envA, uint8_t reps) {
    uint8_t reps16 = static_cast<uint8_t>((reps + 1u) >> 1);
    vadds(UbF32<O0>(), UbF32<R_IN>(), negRmin, reps, 1, 1, 8, 8);
    vmuls(UbF32<O1>(), UbF32<R_IN>(), envA, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vconv_f322f16(UbF16<F2>(), UbF32<O0>(), reps, 1, 1, 4, 8);
    vconv_f322f16(UbF16<F3>(), UbF32<O1>(), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vsub(UbF16<F3>(), UbF16<ONE16_OFF>(), UbF16<F3>(), reps16, 1, 1, 1, 8, 0, 8);
    vconv_f162f32(UbF32<O0>(), UbF16<F2>(), reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    vmuls(UbF32<F0>(), UbF32<O0>(), halfOmega, reps, 1, 1, 8, 8);
    vconv_f162f32(UbF32<F1>(), UbF16<F3>(), reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
}

template <bool COMPUTE_Q1, uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O2, uint32_t O3, uint32_t O4>
static __aicore__ __attribute__((always_inline)) inline void AlphaEvalQuarticAndEnvPower(
    bool isP5, uint8_t reps) {
    vmul(UbF32<O0>(), UbF32<F0>(), UbF32<F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<O1>(), UbF32<F1>(), UbF32<F1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<F0>(), UbF32<O0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmuls(UbF32<O2>(), UbF32<O0>(), NEG4_S2_F, reps, 1, 1, 8, 8);
    }
    if (__builtin_expect(isP5, 1)) {
        vmul(UbF32<E4>(), UbF32<O1>(), UbF32<F1>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vadds(UbF32<F2>(), UbF32<F0>(), SQ0_U_F, reps, 1, 1, 8, 8);
    vadds(UbF32<F3>(), UbF32<F0>(), CQ0_U_F, reps, 1, 1, 8, 8);
    vadds(UbF32<O3>(), UbF32<F0>(), SP0_U_F, reps, 1, 1, 8, 8);
    vadds(UbF32<O4>(), UbF32<F0>(), CP0_U_F, reps, 1, 1, 8, 8);
    vadds(UbF32<F1>(), UbF32<O0>(), 0.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vaxpy(UbF32<O3>(), UbF32<F1>(), SP1_U_F, reps, 1, 1, 8, 8);
    vaxpy(UbF32<F2>(), UbF32<O0>(), SQ1_U_F, reps, 1, 1, 8, 8);
    vaxpy(UbF32<O4>(), UbF32<F1>(), CP1_U_F, reps, 1, 1, 8, 8);
    vaxpy(UbF32<F3>(), UbF32<O0>(), CQ1_U_F, reps, 1, 1, 8, 8);
    if (__builtin_expect(isP5, 1)) {
        vmul(UbF32<F0>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    } else {
        vmul(UbF32<F0>(), UbF32<O1>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <bool COMPUTE_Q1, bool USE_SCALAR_MASK, uint32_t ZERO_B,
          uint32_t F0, uint32_t F2, uint32_t F3, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O2, uint32_t O3, uint32_t O4>
static __aicore__ __attribute__((always_inline)) inline void AlphaFinalizeF32(
    bool allValid, uint8_t reps, uint64_t validBits, uint64_t allMask) {
    vmul(UbF32<O0>(), UbF32<O3>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F2>(), UbF32<O4>(), UbF32<F3>(), reps, 1, 1, 1, 8, 8, 8);
    ApplyValidZeroMask<USE_SCALAR_MASK, F0, ZERO_B>(allValid, reps, validBits, allMask);
    pipe_barrier(PIPE_V);

    vmul(UbF32<O1>(), UbF32<O0>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmul(UbF32<F3>(), UbF32<O0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vmul(UbF32<F0>(), UbF32<F0>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmul(UbF32<E4>(), UbF32<O2>(), UbF32<F3>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <bool COMPUTE_Q1, bool USE_SCALAR_MASK, uint32_t ZERO_B,
          uint32_t F0, uint32_t F2, uint32_t F3, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O2, uint32_t O3, uint32_t O4, uint32_t O5>
static __aicore__ __attribute__((always_inline)) inline void AlphaFinalizeF16(
    float envB, bool allValid, uint8_t reps, uint64_t validBits, uint64_t allMask) {
    vmul(UbF32<O0>(), UbF32<O3>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F2>(), UbF32<O4>(), UbF32<F3>(), reps, 1, 1, 1, 8, 8, 8);
    vconv_f322f16(UbF16<O5>(), UbF32<F0>(), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<O1>(), UbF32<O0>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmul(UbF32<F3>(), UbF32<O0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    }
    vconv_f162f32(UbF32<F0>(), UbF16<O5>(), reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    vmuls(UbF32<F0>(), UbF32<F0>(), envB, reps, 1, 1, 8, 8);
    if constexpr (COMPUTE_Q1) {
        vmul(UbF32<E4>(), UbF32<O2>(), UbF32<F3>(), reps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if (!allValid) {
        ApplyValidZeroMask<USE_SCALAR_MASK, F0, ZERO_B>(false, reps, validBits, allMask);
        pipe_barrier(PIPE_V);
    }
    vmul(UbF32<F0>(), UbF32<F0>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool IS_FP16, bool COMPUTE_Q1, bool USE_SCALAR_MASK, bool CLAMP_DONE,
          uint32_t R_IN, uint32_t CMP_OFF, uint32_t ZERO_B, uint32_t ONE16_OFF,
          uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3, uint32_t E4,
          uint32_t O0, uint32_t O1, uint32_t O2, uint32_t O3, uint32_t O4, uint32_t O5>
static __aicore__ __attribute__((always_inline)) inline void ComputeBaseMathAlpha(
    float rc, float rmin, float halfOmega, float envA, float envB,
    bool isP5, bool allValid, uint8_t reps,
    uint64_t validBits = ~0ULL, uint64_t allMask = ~0ULL) {
    float negRmin = -rmin;
    ClampAndSetCmpMask<USE_SCALAR_MASK, CLAMP_DONE, R_IN, CMP_OFF>(rc, allValid, reps);
    if constexpr (!IS_FP16) {
        AlphaPrepInputsF32<R_IN, F0, F1, O0, O1>(negRmin, halfOmega, envA, envB, reps);
    } else {
        AlphaPrepInputsF16<R_IN, ONE16_OFF, F0, F1, F2, F3, O0, O1>(negRmin, halfOmega, envA, reps);
    }
    AlphaEvalQuarticAndEnvPower<COMPUTE_Q1, F0, F1, F2, F3, E4, O0, O1, O2, O3, O4>(isP5, reps);
    if constexpr (!IS_FP16) {
        AlphaFinalizeF32<COMPUTE_Q1, USE_SCALAR_MASK, ZERO_B, F0, F2, F3, E4, O0, O1, O2, O3, O4>(
            allValid, reps, validBits, allMask);
    } else {
        AlphaFinalizeF16<COMPUTE_Q1, USE_SCALAR_MASK, ZERO_B, F0, F2, F3, E4, O0, O1, O2, O3, O4, O5>(
            envB, allValid, reps, validBits, allMask);
    }
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__

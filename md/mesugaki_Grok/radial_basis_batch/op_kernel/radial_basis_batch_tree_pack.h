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

template <uint32_t F0BASE, uint32_t F8BASE, uint32_t STEP>
struct Split16Off {
    static constexpr uint32_t F0  = F0BASE + 0u * STEP;
    static constexpr uint32_t F1  = F0BASE + 1u * STEP;
    static constexpr uint32_t F2  = F0BASE + 2u * STEP;
    static constexpr uint32_t F3  = F0BASE + 3u * STEP;
    static constexpr uint32_t F4  = F0BASE + 4u * STEP;
    static constexpr uint32_t F5  = F0BASE + 5u * STEP;
    static constexpr uint32_t F6  = F0BASE + 6u * STEP;
    static constexpr uint32_t F7  = F0BASE + 7u * STEP;
    static constexpr uint32_t F8  = F8BASE + 0u * STEP;
    static constexpr uint32_t F9  = F8BASE + 1u * STEP;
    static constexpr uint32_t F10 = F8BASE + 2u * STEP;
    static constexpr uint32_t F11 = F8BASE + 3u * STEP;
    static constexpr uint32_t F12 = F8BASE + 4u * STEP;
    static constexpr uint32_t F13 = F8BASE + 5u * STEP;
    static constexpr uint32_t F14 = F8BASE + 6u * STEP;
    static constexpr uint32_t F15 = F8BASE + 7u * STEP;
};

template <uint32_t F0, uint32_t F1, uint32_t F2, uint32_t F3,
          uint32_t F4, uint32_t F5, uint32_t F6, uint32_t F7,
          uint32_t E4, uint32_t O0, uint32_t O1>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeExact8Fast(uint8_t reps) {
    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<F1>(), UbF32<O0>(), UbF32<F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<E4>(), UbF32<O0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(UbF32<O0>(), UbF32<E4>(), -2.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<E4>(), -1.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<F2>(), UbF32<O1>(), UbF32<F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F3>(), UbF32<O0>(), UbF32<F1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<E4>(), UbF32<O0>(), UbF32<O0>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(UbF32<O0>(), UbF32<E4>(), -2.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<E4>(), -1.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<F4>(), UbF32<O0>(), UbF32<F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F5>(), UbF32<O1>(), UbF32<F1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F6>(), UbF32<O0>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<F7>(), UbF32<O0>(), UbF32<F3>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(UbF32<F4>(), UbF32<F4>(), UbF32<F2>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<F6>(), UbF32<F6>(), UbF32<F0>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename S, uint32_t E4, uint32_t O0, uint32_t O1, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeExact16Low8(uint8_t reps) {
    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<E4>(), 4.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<S::F1>(), UbF32<O0>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<E4>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<E4>(), 4.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O2>(), UbF32<E4>(), 3.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<S::F2>(), UbF32<O2>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F3>(), UbF32<O0>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<E4>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O1>(), UbF32<E4>(), 4.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O2>(), UbF32<E4>(), 3.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<S::F4>(), UbF32<O0>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F5>(), UbF32<O2>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F6>(), UbF32<O0>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F7>(), UbF32<O0>(), UbF32<S::F3>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<E4>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(UbF32<S::F4>(), UbF32<S::F4>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<S::F6>(), UbF32<S::F6>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    vadds(UbF32<O2>(), UbF32<E4>(), 3.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename S, uint32_t O0, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeExact16High8(uint8_t reps) {
    vmul(UbF32<S::F8>(),  UbF32<O0>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F9>(),  UbF32<O0>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F10>(), UbF32<O0>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F11>(), UbF32<O2>(), UbF32<S::F3>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F12>(), UbF32<O0>(), UbF32<S::F4>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F13>(), UbF32<O0>(), UbF32<S::F5>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F14>(), UbF32<O0>(), UbF32<S::F6>(), reps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<S::F15>(), UbF32<O0>(), UbF32<S::F7>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(UbF32<S::F8>(),  UbF32<S::F8>(),  UbF32<S::F6>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<S::F9>(),  UbF32<S::F9>(),  UbF32<S::F5>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<S::F10>(), UbF32<S::F10>(), UbF32<S::F4>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<S::F12>(), UbF32<S::F12>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<S::F13>(), UbF32<S::F13>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<S::F14>(), UbF32<S::F14>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t F0BASE, uint32_t F8BASE, uint32_t STEP, uint32_t E4, uint32_t O0, uint32_t O1, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeExact16Split(uint8_t reps) {
    using S = Split16Off<F0BASE, F8BASE, STEP>;
    ExpandTreeExact16Low8<S, E4, O0, O1, O2>(reps);
    ExpandTreeExact16High8<S, O0, O2>(reps);
}

template <typename S, uint32_t E4, uint32_t O0, uint32_t O1, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeGenTo4(uint32_t nb, uint8_t reps) {
    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    if (nb >= 3u) vadds(UbF32<O1>(), UbF32<E4>(), 4.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<S::F1>(), UbF32<O0>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 3u) vmul(UbF32<E4>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (nb == 2u) return;

    vadds(UbF32<O2>(), UbF32<E4>(), 3.0f, reps, 1, 1, 8, 8);
    if (nb >= 4u) vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    if (nb >= 5u) vadds(UbF32<O1>(), UbF32<E4>(), 4.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<S::F2>(), UbF32<O2>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 4u) vmul(UbF32<S::F3>(), UbF32<O0>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 5u) vmul(UbF32<E4>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename S, uint32_t E4, uint32_t O0, uint32_t O1, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeGenTo8(uint32_t nb, uint8_t reps) {
    vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    if (nb >= 6u) vadds(UbF32<O2>(), UbF32<E4>(), 3.0f, reps, 1, 1, 8, 8);
    if (nb >= 9u) vadds(UbF32<O1>(), UbF32<E4>(), 4.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<S::F4>(), UbF32<O0>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 6u) vmul(UbF32<S::F5>(), UbF32<O2>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 7u) vmul(UbF32<S::F6>(), UbF32<O0>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 8u) vmul(UbF32<S::F7>(), UbF32<O0>(), UbF32<S::F3>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 9u) vmul(UbF32<E4>(), UbF32<E4>(), UbF32<O1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(UbF32<S::F4>(), UbF32<S::F4>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 7u) vadd(UbF32<S::F6>(), UbF32<S::F6>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 9u) vadds(UbF32<O0>(), UbF32<E4>(), 2.0f, reps, 1, 1, 8, 8);
    if (nb >= 12u) vadds(UbF32<O2>(), UbF32<E4>(), 3.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename S, uint32_t O0, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeGenHigh8(uint32_t nb, uint8_t reps) {
    vmul(UbF32<S::F8>(), UbF32<O0>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 10u) vmul(UbF32<S::F9>(),  UbF32<O0>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 11u) vmul(UbF32<S::F10>(), UbF32<O0>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 12u) vmul(UbF32<S::F11>(), UbF32<O2>(), UbF32<S::F3>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 13u) vmul(UbF32<S::F12>(), UbF32<O0>(), UbF32<S::F4>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 14u) vmul(UbF32<S::F13>(), UbF32<O0>(), UbF32<S::F5>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 15u) vmul(UbF32<S::F14>(), UbF32<O0>(), UbF32<S::F6>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 16u) vmul(UbF32<S::F15>(), UbF32<O0>(), UbF32<S::F7>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(UbF32<S::F8>(),  UbF32<S::F8>(),  UbF32<S::F6>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 10u) vadd(UbF32<S::F9>(),  UbF32<S::F9>(),  UbF32<S::F5>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 11u) vadd(UbF32<S::F10>(), UbF32<S::F10>(), UbF32<S::F4>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 13u) vadd(UbF32<S::F12>(), UbF32<S::F12>(), UbF32<S::F2>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 14u) vadd(UbF32<S::F13>(), UbF32<S::F13>(), UbF32<S::F1>(), reps, 1, 1, 1, 8, 8, 8);
    if (nb >= 15u) vadd(UbF32<S::F14>(), UbF32<S::F14>(), UbF32<S::F0>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t F0BASE, uint32_t F8BASE, uint32_t STEP, uint32_t E4, uint32_t O0, uint32_t O1, uint32_t O2>
static __aicore__ __attribute__((always_inline)) inline void ExpandTreeGenSplit(uint32_t nb, uint8_t reps) {
    if (nb <= 1u) return;
    using S = Split16Off<F0BASE, F8BASE, STEP>;
    ExpandTreeGenTo4<S, E4, O0, O1, O2>(nb, reps);
    if (nb <= 4u) return;
    ExpandTreeGenTo8<S, E4, O0, O1, O2>(nb, reps);
    if (nb <= 8u) return;
    ExpandTreeGenHigh8<S, O0, O2>(nb, reps);
}

template <bool IS_FP16, uint32_t F0, uint32_t TMP_TR, uint32_t PACK_M, uint32_t OUT_OFF>
static __aicore__ __attribute__((always_inline)) inline void ReducePackedRows(uint64_t elemCount) {
    set_mask_count();
    set_vector_mask(0ULL, elemCount);
    if constexpr (!IS_FP16) {
        vreducev2(UbU32<OUT_OFF>(), UbU32<TMP_TR>(), UbU32<PACK_M>(), 1, 1, 0, 8, 0);
    } else {
        vreducev2(UbU32<F0>(), UbU32<TMP_TR>(), UbU32<PACK_M>(), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

template <uint32_t F0, uint32_t F8, uint32_t STEP, uint32_t TMP_TR, uint32_t HSTEP>
static __aicore__ __attribute__((always_inline)) inline void ConvertSplit16F32ToF16(uint8_t reps) {
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        vconv_f322f16(reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(TMP_TR + k * HSTEP)),
                      reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(F0 + k * STEP)),
                      reps, 1, 1, 4, 8);
        vconv_f322f16(reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(TMP_TR + (8u + k) * HSTEP)),
                      reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(F8 + k * STEP)),
                      reps, 1, 1, 4, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ScatterVnchwB32Slot(
    uint32_t outSlotTag, uint8_t trReps, uint16_t ds, uint16_t ss) {
    if (outSlotTag == 0u) scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
    else scatter_vnchwconv_b32(VA4, VA0, trReps, ds, ss);
    pipe_barrier(PIPE_V);
}

template <bool IS_FP16, uint32_t F0, uint32_t TMP_TR, uint32_t PACK_M, uint32_t OUT_OFF>
static __aicore__ __attribute__((always_inline)) inline void PackAndConvertNbLe8(
    uint32_t rows, uint32_t nb, uint32_t outSlotTag) {
    uint8_t trReps = static_cast<uint8_t>((rows + 15u) >> 4);
    uint16_t ds = (trReps == 1u) ? 0u : 16u;
    uint16_t ss = (trReps == 1u) ? 0u : 2u;
    if constexpr (!IS_FP16) {
        if (nb == 8u) {
            ScatterVnchwB32Slot(outSlotTag, trReps, ds, ss);
            return;
        }
    }
    scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
    pipe_barrier(PIPE_V);
    if (nb < 8u) {
        ReducePackedRows<IS_FP16, F0, TMP_TR, PACK_M, OUT_OFF>(static_cast<uint64_t>(rows * 8u));
    }
    if constexpr (IS_FP16) {
        uint8_t cvtReps = static_cast<uint8_t>((rows * nb + 63u) >> 6);
        if (nb == 8u) vconv_f322f16(UbF16<OUT_OFF>(), UbF32<TMP_TR>(), cvtReps, 1, 1, 4, 8);
        else vconv_f322f16(UbF16<OUT_OFF>(), UbF32<F0>(), cvtReps, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
}

template <bool IS_FP16, uint32_t F0, uint32_t F8, uint32_t STEP,
          uint32_t TMP_TR, uint32_t PACK_M, uint32_t OUT_OFF>
static __aicore__ __attribute__((always_inline)) inline void PackAndConvertNbGt8(
    uint32_t rows, uint32_t nb, uint32_t outSlotTag) {
    if constexpr (IS_FP16) {
        if (nb == 16u) {
            uint8_t reps = static_cast<uint8_t>((rows + 63u) >> 6);
            ConvertSplit16F32ToF16<F0, F8, STEP, TMP_TR, (STEP >> 1)>(reps);
            uint8_t trReps = static_cast<uint8_t>((rows + 15u) >> 4);
            uint16_t ds = (trReps == 1u) ? 0u : 16u;
            uint16_t ss = (trReps == 1u) ? 0u : 1u;
            if (outSlotTag == 0u) scatter_vnchwconv_b16(VA2, VA0, trReps, ds, ss);
            else scatter_vnchwconv_b16(VA4, VA0, trReps, ds, ss);
            pipe_barrier(PIPE_V);
            return;
        }
    }
    uint8_t trReps = static_cast<uint8_t>((rows + 7u) >> 3);
    uint16_t ds = (trReps == 1u) ? 0u : 16u;
    uint16_t ss = (trReps == 1u) ? 0u : 1u;
    if constexpr (!IS_FP16) {
        if (nb == 16u) {
            ScatterVnchwB32Slot(outSlotTag, trReps, ds, ss);
            return;
        }
    }
    scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
    pipe_barrier(PIPE_V);
    if (nb < 16u) {
        ReducePackedRows<IS_FP16, F0, TMP_TR, PACK_M, OUT_OFF>(static_cast<uint64_t>(rows * 16u));
    }
    if constexpr (IS_FP16) {
        uint8_t cvtReps = static_cast<uint8_t>((rows * nb + 63u) >> 6);
        vconv_f322f16(UbF16<OUT_OFF>(), UbF32<F0>(), cvtReps, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
}

template <bool IS_FP16, uint32_t F0, uint32_t F8, uint32_t STEP,
          uint32_t TMP_TR, uint32_t PACK_M, uint32_t OUT_OFF>
static __aicore__ __attribute__((always_inline)) inline void PackAndConvertGen(
    uint32_t rows, uint32_t nb, uint32_t outSlotTag) {
    if (nb == 1u) {
        if constexpr (IS_FP16) {
            uint8_t cvtReps = static_cast<uint8_t>((rows + 63u) >> 6);
            vconv_f322f16(UbF16<OUT_OFF>(), UbF32<F0>(), cvtReps, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
        }
        return;
    }
    if (nb <= 8u) {
        PackAndConvertNbLe8<IS_FP16, F0, TMP_TR, PACK_M, OUT_OFF>(rows, nb, outSlotTag);
    } else {
        PackAndConvertNbGt8<IS_FP16, F0, F8, STEP, TMP_TR, PACK_M, OUT_OFF>(rows, nb, outSlotTag);
    }
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__

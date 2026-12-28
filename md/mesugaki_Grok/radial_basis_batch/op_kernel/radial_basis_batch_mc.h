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

#include "radial_basis_batch_tiny.h"

#ifdef __DAV_C220_VEC__
namespace radial_opt {

template <bool ALIGNED, uint32_t NB>
static __aicore__ __attribute__((always_inline)) inline void RunMc64F32Fixed(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d, uint32_t cid) {
    uint32_t totalRows = meta & 0xFFFFFFu;
    uint32_t startRow = cid << 6;
    if (startRow >= totalRows) return;
    uint32_t rem = totalRows - startRow;
    uint32_t rows = (rem > 64u) ? 64u : rem;
    bool isP5 = ((meta >> 29) & 1u) != 0u;
    constexpr uint32_t OUT_SHIFT = (NB == 8u) ? 5u : 6u;
    using M = Map64;
    RunBranchlessF32FixedCore<ALIGNED, NB, M, M::F1, M::F2, M::F3, M::M_VALID>(
        dGm + (static_cast<uint64_t>(startRow) << 2),
        idxGm + (static_cast<uint64_t>(startRow) << 2),
        outGm + (static_cast<uint64_t>(startRow) << OUT_SHIFT),
        rows, 1, isP5, rc, rmin, invH2, envScale, neg4d);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunMc64F32Nb8(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d, uint32_t cid) {
    RunMc64F32Fixed<ALIGNED, 8u>(dGm, idxGm, outGm, meta, rc, rmin, invH2, envScale, neg4d, cid);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunMc64F32Nb16(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d, uint32_t cid) {
    RunMc64F32Fixed<ALIGNED, 16u>(dGm, idxGm, outGm, meta, rc, rmin, invH2, envScale, neg4d, cid);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunMc512F32Nb16(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t p0, uint32_t baseUnits, float rc, float rmin, float invH2, float envScale, float neg4d, uint32_t cid) {
    uint32_t totalRows = static_cast<uint32_t>(p0);
    uint32_t usedCores = static_cast<uint32_t>((p0 >> 40) & 255ULL);
    uint32_t extraCores = static_cast<uint32_t>((p0 >> 48) & 255ULL);
    uint64_t startRow = 0ULL;
    uint64_t myRows64 = 0ULL;
    if (!ComputeCoreSlicePacked(totalRows, usedCores, baseUnits, extraCores, cid, startRow, myRows64)) return;
    uint32_t rows = static_cast<uint32_t>(myRows64);
    uint8_t reps = static_cast<uint8_t>((rows + 63u) >> 6);
    bool isP5 = ((p0 >> 37) & 1ULL) != 0ULL;
    using M = Map512Stag32;
    RunBranchlessF32FixedCore<ALIGNED, 16u, M, M::SE0, M::SE1, M::SE2, M::M_VALID0>(
        dGm + (startRow << 2), idxGm + (startRow << 2), outGm + (startRow << 6),
        rows, reps, isP5, rc, rmin, invH2, envScale, neg4d);
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline void Stage0Mc64F16(float rc, float rmin) {
    vconv_f162f32(UbF32<M::F0>(), UbF16<M::D0>(), 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8<M::M_D>(), UbF32<M::F0>(), rc, 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M::M_I>(), UbI32<M::I0>(), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
    vmaxs(UbF32<M::R0>(), UbF32<M::F0>(), rmin, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vnot(UbU16<M::M_I>(), UbU16<M::M_I>(), 1, 1, 1, 8, 8);
    vmins(UbF32<M::R0>(), UbF32<M::R0>(), rc, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<M::M_VALID>(), UbU16<M::M_D>(), UbU16<M::M_I>(), 1, 1, 1, 1, 8, 8, 8);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunMc64F16Nb16(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float halfOmega, float envA, float envB, uint32_t cid) {
    uint32_t totalRows = meta & 0xFFFFFFu;
    uint32_t startRow = cid << 6;
    if (startRow >= totalRows) return;
    uint32_t rem = totalRows - startRow;
    uint32_t rows = (rem > 64u) ? 64u : rem;
    using M = Map64;

    LoadB16<M::D0, ALIGNED>(dGm + (static_cast<uint64_t>(startRow) << 1), rows << 1);
    LoadB32<M::I0, ALIGNED>(idxGm + (static_cast<uint64_t>(startRow) << 2), rows << 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbF16<M::C_ONE16>(), static_cast<half>(1.0f), 1, 1, 1, 8, 8);
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M::M_VALID), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    LoadVa01Src16SplitExact<M::TMP_TR, M::TMP_TR + 1024u, 128u>();
    LoadVa23Dst16<M::OUT0>();
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<M::CMP0>());
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Stage0Mc64F16<M>(rc, rmin);
    bool isP5 = ((meta >> 29) & 1u) != 0u;
    ComputeBaseMathAlpha<true, true, false, true, M::R0, M::CMP0, M::ZERO_B, M::C_ONE16,
                         M::F0, M::F1, M::F2, M::F3, M::E4,
                         M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, halfOmega, envA, envB, isP5, false, 1);
    ExpandTreeExact16Split<M::F0, M::F8, M::STEP, M::E4, M::O0, M::O1, M::O2>(1);
    ConvertSplit16F32ToF16<M::F0, M::F8, M::STEP, M::TMP_TR, 128u>(1);
    uint8_t trReps = static_cast<uint8_t>((rows + 15u) >> 4);
    uint16_t ds = (trReps == 1u) ? 0u : 16u;
    uint16_t ss = (trReps == 1u) ? 0u : 1u;
    scatter_vnchwconv_b16(VA2, VA0, trReps, ds, ss);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreB16<M::OUT0, ALIGNED>(outGm + (static_cast<uint64_t>(startRow) << 5), rows << 5);
}

static __aicore__ __attribute__((always_inline)) inline void RunMc64F32Gen(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d, uint32_t cid) {
    uint32_t totalRows = meta & 0xFFFFFFu;
    uint32_t startRow = cid << 6;
    if (startRow >= totalRows) return;
    uint32_t rem = totalRows - startRow;
    uint32_t rows = (rem > 64u) ? 64u : rem;
    uint32_t nb = (meta >> 24) & 31u;
    uint32_t outBytes = (rows * nb) << 2;
    using M = Map64;

    LoadB32<M::D0, false>(dGm + (static_cast<uint64_t>(startRow) << 2), rows << 2);
    LoadB32<M::I0, false>(idxGm + (static_cast<uint64_t>(startRow) << 2), rows << 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    bool isP5 = ((meta >> 29) & 1u) != 0u;
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M::M_VALID), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    DeltaTinyCoeffs dc;
    MakeDeltaTinyCoeffs(invH2, dc);
    SetupGenVaAndPackMask<false, false, M>(nb, 1);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<M::CMP0>());
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Stage0BranchlessF32<M::D0, M::I0, M::R0, M::M_D, M::M_I, M::M_VALID>(rc, rmin, 1);
    ComputeBaseMathDeltaTiny<true, false, true, true, M::R0, M::CMP0, M::ZERO_B,
                             M::F0, M::F1, M::F2, M::F3, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, envScale, neg4d, dc, isP5, false, 1);
    bool directF0 = (nb == 1u);
    if (!directF0) {
        ExpandTreeGenSplit<M::F0, M::F8, M::STEP, M::E4, M::O0, M::O1, M::O2>(nb, 1);
        PackAndConvertGen<false, M::F0, M::F8, M::STEP, M::TMP_TR, M::PACK_M, M::OUT0>(rows, nb, 0u);
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    uint64_t outElemOff = static_cast<uint64_t>(startRow) * static_cast<uint64_t>(nb);
    if (directF0) StoreB32<M::F0, false>(outGm + (outElemOff << 2), outBytes);
    else StoreB32<M::OUT0, false>(outGm + (outElemOff << 2), outBytes);
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline void Stage0TinyGenF16(
    float rc, float rmin, uint8_t reps) {
    vconv_f162f32(UbF32<M::R0>(), UbF16<M::D0>(), reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8<M::M_D>(), UbF32<M::R0>(), rc, reps, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M::M_I>(), UbI32<M::I0>(), static_cast<int32_t>(-1), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vnot(UbU16<M::M_I>(), UbU16<M::M_I>(), 1, 1, 1, 8, 8);
    vmaxs(UbF32<M::R0>(), UbF32<M::R0>(), rmin, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<M::M_VALID0>(), UbU16<M::M_D>(), UbU16<M::M_I>(), 1, 1, 1, 1, 8, 8, 8);
    vmins(UbF32<M::R0>(), UbF32<M::R0>(), rc, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool IS_FP16, typename M>
static __aicore__ __attribute__((always_inline)) inline void StoreTinyGenOut(
    GM_ADDR outGm, uint64_t startRow, uint32_t nb, uint32_t outBytes, bool directF0) {
    uint64_t outElemOff = startRow * static_cast<uint64_t>(nb);
    if constexpr (IS_FP16) {
        StoreB16<M::OUT0, false>(outGm + (outElemOff << 1), outBytes);
    } else if (directF0) {
        StoreB32<M::F0, false>(outGm + (outElemOff << 2), outBytes);
    } else {
        StoreB32<M::OUT0, false>(outGm + (outElemOff << 2), outBytes);
    }
}

template <bool IS_FP16, typename M>
static __aicore__ __attribute__((always_inline)) inline void SetupTinyGenUbConst(
    uint32_t rows, uint32_t nb) {
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (IS_FP16) {
        vector_dup(UbF16<M::C_ONE16>(), static_cast<half>(1.0f), 1, 1, 1, 8, 8);
    }
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M::M_VALID0), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    SetupGenVaAndPackMask<IS_FP16, false, M>(nb, (rows <= 64u) ? 1 : 4);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<M::CMP0>());
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void RunTinyGen(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t p0, uint32_t baseUnits, float rc, float rmin, float halfOmega, float envA, float envB, uint32_t cid) {
    uint64_t startRow = 0ULL;
    uint64_t myRows64 = 0ULL;
    if (!ComputeCoreSlicePacked(static_cast<uint32_t>(p0), static_cast<uint32_t>((p0 >> 40) & 255ULL),
                                baseUnits, static_cast<uint32_t>((p0 >> 48) & 255ULL), cid, startRow, myRows64)) {
        return;
    }

    uint32_t rows = static_cast<uint32_t>(myRows64);
    uint32_t nb = static_cast<uint32_t>((p0 >> 32) & 31ULL);
    uint8_t reps = static_cast<uint8_t>((rows + 63u) >> 6);
    uint32_t dBytes = IS_FP16 ? (rows << 1) : (rows << 2);
    uint32_t outBytes = IS_FP16 ? ((rows * nb) << 1) : ((rows * nb) << 2);
    using M = Map512;

    if constexpr (IS_FP16) LoadB16<M::D0, false>(dGm + (startRow << 1), dBytes);
    else LoadB32<M::D0, false>(dGm + (startRow << 2), dBytes);
    LoadB32<M::I0, false>(idxGm + (startRow << 2), rows << 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    SetupTinyGenUbConst<IS_FP16, M>(rows, nb);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if constexpr (IS_FP16) Stage0TinyGenF16<M>(rc, rmin, reps);
    else Stage0BranchlessF32<M::D0, M::I0, M::R0, M::M_D, M::M_I, M::M_VALID0>(rc, rmin, reps);

    bool isP5 = ((p0 >> 37) & 1ULL) != 0ULL;
    ComputeBaseMathAlpha<IS_FP16, true, false, true, M::R0, M::CMP0, M::ZERO_B, M::C_ONE16,
                         M::F0, M::F1, M::F2, M::F3, M::E4,
                         M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, halfOmega, envA, envB, isP5, false, reps);
    bool directF0 = (!IS_FP16 && nb == 1u);
    if (!directF0) {
        ExpandTreeGenSplit<M::F0, M::F8, M::STEP, M::E4, M::O0, M::O1, M::O2>(nb, reps);
        PackAndConvertGen<IS_FP16, M::F0, M::F8, M::STEP, M::TMP_TR, M::PACK_M, M::OUT0>(rows, nb, 0u);
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreTinyGenOut<IS_FP16, M>(outGm, startRow, nb, outBytes, directF0);
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__

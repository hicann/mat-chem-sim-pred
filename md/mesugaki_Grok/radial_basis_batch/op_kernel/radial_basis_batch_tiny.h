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

#include "radial_basis_batch_math.h"
#include "radial_basis_batch_tree_pack.h"

#ifdef __DAV_C220_VEC__
namespace radial_opt {

template <uint32_t D0, uint32_t I0, uint32_t R0, uint32_t M_D, uint32_t M_I, uint32_t M_VALID>
static __aicore__ __attribute__((always_inline)) inline void Stage0BranchlessF32(
    float rc, float rmin, uint8_t reps) {
    vcmpvs_lt(UbU8<M_D>(), UbF32<D0>(), rc, reps, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M_I>(), UbI32<I0>(), static_cast<int32_t>(-1), reps, 1, 1, 8, 8);
    vmaxs(UbF32<R0>(), UbF32<D0>(), rmin, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vnot(UbU16<M_I>(), UbU16<M_I>(), 1, 1, 1, 8, 8);
    vmins(UbF32<R0>(), UbF32<R0>(), rc, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<M_VALID>(), UbU16<M_D>(), UbU16<M_I>(), 1, 1, 1, 1, 8, 8, 8);
}

template <bool IS_FP16, bool DUAL_OUT, typename M>
static __aicore__ __attribute__((always_inline)) inline void SetupGenVaDst8(uint32_t nb) {
    LoadVa01Src8Gen<M::F0, M::STEP>(nb);
    if (!IS_FP16 && nb == 8u) {
        LoadVa23Dst8<M::OUT0>();
        if constexpr (DUAL_OUT) {
            LoadVa45Dst8<M::OUT1>();
        }
    } else {
        LoadVa23Dst8<M::TMP_TR>();
    }
}

template <bool IS_FP16, bool DUAL_OUT, typename M>
static __aicore__ __attribute__((always_inline)) inline void SetupGenVaDst16(uint32_t nb) {
    if (IS_FP16 && nb == 16u) {
        LoadVa01Src16SplitExact<M::TMP_TR, M::TMP_TR + 8192u, 1024u>();
        LoadVa23Dst16<M::OUT0>();
        if constexpr (DUAL_OUT) {
            LoadVa45Dst16<M::OUT1>();
        }
        return;
    }
    LoadVa01Src16Split<M::F0, M::F8, M::STEP>(nb);
    if (!IS_FP16 && nb == 16u) {
        LoadVa23Dst16<M::OUT0>();
        if constexpr (DUAL_OUT) {
            LoadVa45Dst16<M::OUT1>();
        }
    } else {
        LoadVa23Dst16<M::TMP_TR>();
    }
}

template <bool IS_FP16, bool DUAL_OUT, typename M>
static __aicore__ __attribute__((always_inline)) inline void SetupGenVaAndPackMask(
    uint32_t nb, uint8_t packReps) {
    if (nb > 1u && nb != 8u && nb != 16u) {
        InitPackMask<M::PACK_M>(nb, packReps);
    }
    if (nb >= 2u && nb <= 8u) {
        SetupGenVaDst8<IS_FP16, DUAL_OUT, M>(nb);
    } else if (nb >= 9u) {
        SetupGenVaDst16<IS_FP16, DUAL_OUT, M>(nb);
    }
}

template <uint32_t NB, typename M>
static __aicore__ __attribute__((always_inline)) inline void ExpandAndTransposeF32Fixed(
    uint32_t rows, uint8_t reps) {
    if constexpr (NB == 8u) {
        ExpandTreeExact8Fast<M::F0, M::F1, M::F2, M::F3, M::O2, M::O3, M::O4, M::O5,
                             M::E4, M::O0, M::O1>(reps);
        uint8_t trReps = static_cast<uint8_t>((rows + 15u) >> 4);
        uint16_t ds = (trReps == 1u) ? 0u : 16u;
        uint16_t ss = (trReps == 1u) ? 0u : 2u;
        scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
    } else {
        ExpandTreeExact16Split<M::F0, M::F8, M::STEP, M::E4, M::O0, M::O1, M::O2>(reps);
        uint8_t trReps = static_cast<uint8_t>((rows + 7u) >> 3);
        uint16_t ds = (trReps == 1u) ? 0u : 16u;
        uint16_t ss = (trReps == 1u) ? 0u : 1u;
        scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
    }
}

template <bool ALIGNED, uint32_t NB, typename M, uint32_t F1_OFF, uint32_t F2_OFF, uint32_t F3_OFF,
          uint32_t M_VALID_OFF>
static __aicore__ __attribute__((always_inline)) inline void RunBranchlessF32FixedCore(
    GM_ADDR dSrc, GM_ADDR iSrc, GM_ADDR outDst, uint32_t rows, uint8_t reps, bool isP5,
    float rc, float rmin, float invH2, float envScale, float neg4d) {
    uint32_t inBytes = rows << 2;
    uint32_t outBytes = (NB == 8u) ? (rows << 5) : (rows << 6);
    LoadB32<M::D0, ALIGNED>(dSrc, inBytes);
    LoadB32<M::I0, ALIGNED>(iSrc, inBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M_VALID_OFF), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    DeltaTinyCoeffs dc;
    MakeDeltaTinyCoeffs(invH2, dc);
    if constexpr (NB == 8u) {
        LoadVa01Src8Exact<M::F0, M::F1, M::F2, M::F3, M::O2, M::O3, M::O4, M::O5>();
        LoadVa23Dst8<M::OUT0>();
    } else {
        LoadVa01Src16SplitExact<M::F0, M::F8, M::STEP>();
        LoadVa23Dst16<M::OUT0>();
    }
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<M::CMP0>());
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Stage0BranchlessF32<M::D0, M::I0, M::R0, M::M_D, M::M_I, M_VALID_OFF>(rc, rmin, reps);
    ComputeBaseMathDeltaTiny<true, false, true, true, M::R0, M::CMP0, M::ZERO_B,
                             M::F0, F1_OFF, F2_OFF, F3_OFF, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, envScale, neg4d, dc, isP5, false, reps);
    ExpandAndTransposeF32Fixed<NB, M>(rows, reps);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreB32<M::OUT0, ALIGNED>(outDst, outBytes);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunTiny1_64_F32_Nb1(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d) {
    uint32_t rows = meta & 0xFFFFFFu;
    uint32_t nbytes = rows << 2;
    using M = Map64;
    LoadB32<M::D0, ALIGNED>(dGm, nbytes);
    LoadB32<M::I0, ALIGNED>(idxGm, nbytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M::M_VALID), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    DeltaTinyCoeffs dc;
    MakeDeltaTinyCoeffs(invH2, dc);
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<M::CMP0>());
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Stage0BranchlessF32<M::D0, M::I0, M::R0, M::M_D, M::M_I, M::M_VALID>(rc, rmin, 1);
    bool isP5 = ((meta >> 29) & 1u) != 0u;
    ComputeBaseMathDeltaTiny<false, false, true, false, M::R0, M::CMP0, M::ZERO_B,
                             M::F0, M::F1, M::F2, M::F3, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, envScale, neg4d, dc, isP5, false, 1);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreB32<M::F0, ALIGNED>(outGm, nbytes);
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline void ComputeTinyNb2NonZero(
    uint32_t rows, float rc, float rmin, float invH2, float envScale, float neg4d,
    bool isP5, uint64_t validBits, uint64_t allMask) {
    DeltaTinyCoeffs dc;
    MakeDeltaTinyCoeffs(invH2, dc);
    LoadVa01Src2Exact<M::F0, M::F1>();
    LoadVa23Dst8<M::TMP_TR>();
    vector_dup(UbU32<M::PACK_M>(), 0x03030303u, 1, 1, 1, 8, 8);
    ComputeBaseMathDeltaTiny<true, true, false, true, M::R0, 0u, 0u,
                             M::F0, M::F1, M::F2, M::F3, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, envScale, neg4d, dc, isP5, (validBits == allMask), 1, validBits, allMask);
    vadds(UbF32<M::O0>(), UbF32<M::E4>(), 2.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32<M::F1>(), UbF32<M::O0>(), UbF32<M::F0>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint8_t trReps = static_cast<uint8_t>((rows + 15u) >> 4);
    uint16_t ds = (trReps == 1u) ? 0u : 16u;
    uint16_t ss = (trReps == 1u) ? 0u : 2u;
    scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(rows << 3));
    vreducev2(UbU32<M::OUT0>(), UbU32<M::TMP_TR>(), UbU32<M::PACK_M>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline void PrepTinyNb2LimitBuf(
    float lim1, uint8_t zReps) {
    set_mask_norm();
    set_vector_mask(0ULL, 0x5555555555555555ULL);
    vector_dup(UbF32<M::OUT0>(), lim1, zReps, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
    vector_dup(UbF32<M::OUT0>(), lim1 + lim1, zReps, 1, 1, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunTiny1_64_F32_Nb2(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d, float lim1) {
    uint32_t rows = meta & 0xFFFFFFu;
    uint32_t inBytes = rows << 2;
    uint32_t outBytes = rows << 3;
    using M = Map64;
    LoadB32<M::D0, ALIGNED>(dGm, inBytes);
    LoadB32<M::I0, ALIGNED>(idxGm, inBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint8_t zReps = static_cast<uint8_t>(((rows << 1) + 63u) >> 6);
    PrepTinyNb2LimitBuf<M>(lim1, zReps);

    uint64_t allMask = (rows >= 64u) ? ~0ULL : ((1ULL << rows) - 1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vcmpvs_le(UbU8<M::M_LIM>(), UbF32<M::D0>(), rmin + 1.2e-7f, 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M::M_I>(), UbI32<M::I0>(), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t mlim = UbVolU64<M::M_LIM>()[0];
    uint64_t mi = UbVolU64<M::M_I>()[0];

    if (__builtin_expect(((mlim & ~mi) & allMask) == allMask, 1)) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        StoreB32<M::OUT0, ALIGNED>(outGm, outBytes);
        return;
    }

    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    vcmpvs_lt(UbU8<M::M_D>(), UbF32<M::D0>(), rc - 2.0e-6f, 1, 1, 1, 8, 8);
    vmaxs(UbF32<M::R0>(), UbF32<M::D0>(), rmin, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    uint64_t validBits = (UbVolU64<M::M_D>()[0] & ~mi) & allMask;
    if (validBits == 0ULL) {
        vector_dup(UbF32<M::OUT0>(), 0.0f, zReps, 1, 1, 8, 8);
    } else {
        bool isP5 = ((meta >> 29) & 1u) != 0u;
        ComputeTinyNb2NonZero<M>(rows, rc, rmin, invH2, envScale, neg4d, isP5, validBits, allMask);
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreB32<M::OUT0, ALIGNED>(outGm, outBytes);
}

template <typename M>
static __aicore__ __attribute__((always_inline)) inline void ComputeTinyNb8NonZero(
    uint32_t rows, float rc, float rmin, float invH2, float envScale, float neg4d,
    bool isP5, uint64_t validBits, uint64_t allMask) {
    DeltaTinyCoeffs dc;
    MakeDeltaTinyCoeffs(invH2, dc);
    pipe_barrier(PIPE_V);
    ComputeBaseMathDeltaTiny<true, true, false, true, M::R0, 0u, 0u,
                             M::F0, M::F1, M::F2, M::F3, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
        rc, rmin, envScale, neg4d, dc, isP5, (validBits == allMask), 1, validBits, allMask);
    LoadVa01Src8Exact<M::F0, M::F1, M::F2, M::F3, M::O2, M::O3, M::O4, M::O5>();
    LoadVa23Dst8<M::OUT0>();
    ExpandTreeExact8Fast<M::F0, M::F1, M::F2, M::F3, M::O2, M::O3, M::O4, M::O5,
                         M::E4, M::O0, M::O1>(1);
    uint8_t trReps = static_cast<uint8_t>((rows + 15u) >> 4);
    uint16_t ds = (trReps == 1u) ? 0u : 16u;
    uint16_t ss = (trReps == 1u) ? 0u : 2u;
    scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunTiny1_64_F32_Nb8(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d) {
    uint32_t rows = meta & 0xFFFFFFu;
    uint32_t inBytes = rows << 2;
    uint32_t outBytes = rows << 5;
    using M = Map64;
    LoadB32<M::D0, ALIGNED>(dGm, inBytes);
    LoadB32<M::I0, ALIGNED>(idxGm, inBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    uint8_t zReps = static_cast<uint8_t>(((rows << 3) + 63u) >> 6);
    vector_dup(UbF32<M::OUT0>(), 0.0f, zReps, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    uint64_t allMask = (rows >= 64u) ? ~0ULL : ((1ULL << rows) - 1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    vcmpvs_lt(UbU8<M::M_D>(), UbF32<M::D0>(), rc - 2.0e-6f, 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M::M_I>(), UbI32<M::I0>(), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vmaxs(UbF32<M::R0>(), UbF32<M::D0>(), rmin, 1, 1, 1, 8, 8);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t validBits = (UbVolU64<M::M_D>()[0] & ~UbVolU64<M::M_I>()[0]) & allMask;

    if (validBits == 0ULL) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        StoreB32<M::OUT0, ALIGNED>(outGm, outBytes);
        return;
    }

    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    bool isP5 = ((meta >> 29) & 1u) != 0u;
    ComputeTinyNb8NonZero<M>(rows, rc, rmin, invH2, envScale, neg4d, isP5, validBits, allMask);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreB32<M::OUT0, ALIGNED>(outGm, outBytes);
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunTiny1_64_F32_Nb16(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint32_t meta, float rc, float rmin, float invH2, float envScale, float neg4d) {
    uint32_t rows = meta & 0xFFFFFFu;
    bool isP5 = ((meta >> 29) & 1u) != 0u;
    using M = Map64;
    RunBranchlessF32FixedCore<ALIGNED, 16u, M, M::F1, M::F2, M::F3, M::M_VALID>(
        dGm, idxGm, outGm, rows, 1, isP5, rc, rmin, invH2, envScale, neg4d);
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__

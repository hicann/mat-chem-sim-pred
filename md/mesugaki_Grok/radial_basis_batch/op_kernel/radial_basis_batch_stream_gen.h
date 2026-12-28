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

template <bool IS_FP16, uint32_t D_OFF, uint32_t I_OFF, uint32_t R_OFF, uint32_t MV_OFF,
          uint32_t M_ALL1, uint32_t M_ALL0, event_t MTE2_EV>
static __aicore__ __attribute__((always_inline)) inline void Stage0StreamGen(
    uint32_t rows, float rc, float rmin) {
    using M = Map512;
    uint8_t reps = static_cast<uint8_t>((rows + 63u) >> 6);
    if constexpr (IS_FP16) {
        vconv_f162f32(UbF32<R_OFF>(), UbF16<D_OFF>(), reps, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vcmpvs_lt(UbU8<M::M_D>(), UbF32<R_OFF>(), rc, reps, 1, 1, 8, 8);
        vcmpvs_eq(UbU8<M::M_I>(), UbI32<I_OFF>(), static_cast<int32_t>(-1), reps, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, MTE2_EV);
        pipe_barrier(PIPE_V);
        vnot(UbU16<M::M_I>(), UbU16<M::M_I>(), 1, 1, 1, 8, 8);
        vmaxs(UbF32<R_OFF>(), UbF32<R_OFF>(), rmin, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16<MV_OFF>(), UbU16<M::M_D>(), UbU16<M::M_I>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        vcmpvs_lt(UbU8<M::M_D>(), UbF32<D_OFF>(), rc, reps, 1, 1, 8, 8);
        vcmpvs_eq(UbU8<M::M_I>(), UbI32<I_OFF>(), static_cast<int32_t>(-1), reps, 1, 1, 8, 8);
        vmaxs(UbF32<R_OFF>(), UbF32<D_OFF>(), rmin, reps, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, MTE2_EV);
        pipe_barrier(PIPE_V);
        vnot(UbU16<M::M_I>(), UbU16<M::M_I>(), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16<MV_OFF>(), UbU16<M::M_D>(), UbU16<M::M_I>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vcmpvs_eq(UbU8<M_ALL1>(), UbI32<MV_OFF>(), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M_ALL0>(), UbI32<MV_OFF>(), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool IS_FP16, uint32_t D_OFF, uint32_t I_OFF, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void LoadStreamGenTile(
    GM_ADDR& dPtr, GM_ADDR& iPtr, uint32_t rows) {
    uint32_t dBytes = IS_FP16 ? (rows << 1) : (rows << 2);
    wait_flag(PIPE_V, PIPE_MTE2, EV);
    if constexpr (IS_FP16) {
        LoadB16<D_OFF, false>(dPtr, dBytes);
    } else {
        LoadB32<D_OFF, false>(dPtr, dBytes);
    }
    LoadB32<I_OFF, false>(iPtr, rows << 2);
    set_flag(PIPE_MTE2, PIPE_V, EV);
    dPtr += dBytes;
    iPtr += (rows << 2);
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void SetupStreamGenUbConst(uint32_t nb) {
    using M = Map512;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (IS_FP16) {
        vector_dup(UbF16<M::C_ONE16>(), static_cast<half>(1.0f), 1, 1, 1, 8, 8);
    }
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M::M_VALID0), 1, 1, 1, 8, 0);
    vector_dup(UbU32<M::CMP1>(), static_cast<uint32_t>(M::M_VALID1), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    SetupGenVaAndPackMask<IS_FP16, true, M>(nb, 4);
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void StreamGenPrefetchAndStage0Next(
    uint32_t cur, uint32_t nxtRows, uint32_t nextNxtRows,
    float rc, float rmin, GM_ADDR& dPtr, GM_ADDR& iPtr) {
    using M = Map512;
    if (nextNxtRows > 0u) {
        if (cur == 0u) {
            LoadStreamGenTile<IS_FP16, M::D0, M::I0, EVENT_ID0>(dPtr, iPtr, nextNxtRows);
        } else {
            LoadStreamGenTile<IS_FP16, M::D1, M::I1, EVENT_ID1>(dPtr, iPtr, nextNxtRows);
        }
    }
    if (nxtRows > 0u) {
        if (cur == 0u) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            Stage0StreamGen<IS_FP16, M::D1, M::I1, M::R1, M::M_VALID1, M::M_ALL1_1, M::M_ALL0_1, EVENT_ID1>(
                nxtRows, rc, rmin);
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            Stage0StreamGen<IS_FP16, M::D0, M::I0, M::R0, M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0, EVENT_ID0>(
                nxtRows, rc, rmin);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
    }
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void StreamGenComputeCur(
    uint32_t cur, uint32_t cls, uint8_t reps, uint32_t nb, bool isP5,
    float rc, float rmin, float halfOmega, float envA, float envB) {
    using M = Map512;
    if (cls == 0u) return;
    if (cur == 0u) {
        ComputeBaseMathAlpha<IS_FP16, true, false, false, M::R0, M::CMP0, M::ZERO_B, M::C_ONE16,
                             M::F0, M::F1, M::F2, M::F3, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
            rc, rmin, halfOmega, envA, envB, isP5, (cls == 2u), reps);
    } else {
        ComputeBaseMathAlpha<IS_FP16, true, false, false, M::R1, M::CMP1, M::ZERO_B, M::C_ONE16,
                             M::F0, M::F1, M::F2, M::F3, M::E4,
                             M::O0, M::O1, M::O2, M::O3, M::O4, M::O5>(
            rc, rmin, halfOmega, envA, envB, isP5, (cls == 2u), reps);
    }
    ExpandTreeGenSplit<M::F0, M::F8, M::STEP, M::E4, M::O0, M::O1, M::O2>(nb, reps);
}

template <bool IS_FP16, uint32_t OUT_OFF, uint32_t SLOT_TAG, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void StreamGenEmitOutSlot(
    GM_ADDR& outPtr, uint32_t curRows, uint8_t reps, uint32_t nb, uint32_t cls) {
    using M = Map512;
    uint32_t outElems = curRows * nb;
    uint32_t outBytes = IS_FP16 ? (outElems << 1) : (outElems << 2);
    wait_flag(PIPE_MTE3, PIPE_V, EV);
    if (cls == 0u) {
        if constexpr (IS_FP16) {
            vector_dup(UbU16<OUT_OFF>(), static_cast<uint16_t>(0u),
                       static_cast<uint8_t>((outElems + 127u) >> 7), 1, 1, 8, 8);
        } else {
            vector_dup(UbF32<OUT_OFF>(), 0.0f,
                       static_cast<uint8_t>((outElems + 63u) >> 6), 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
    } else if (!IS_FP16 && nb == 1u) {
        vadds(UbF32<OUT_OFF>(), UbF32<M::F0>(), 0.0f, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        PackAndConvertGen<IS_FP16, M::F0, M::F8, M::STEP, M::TMP_TR, M::PACK_M, OUT_OFF>(
            curRows, nb, SLOT_TAG);
    }
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    if constexpr (IS_FP16) {
        StoreB16<OUT_OFF, false>(outPtr, outBytes);
    } else {
        StoreB32<OUT_OFF, false>(outPtr, outBytes);
    }
    set_flag(PIPE_MTE3, PIPE_V, EV);
    outPtr += outBytes;
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void StreamGenPrefetchPrologue(
    uint64_t remRows, GM_ADDR& dPtr, GM_ADDR& iPtr,
    uint32_t& curRows, uint32_t& nxtRows, uint64_t& remAfterNxt) {
    using M = Map512;
    remAfterNxt = remRows;
    curRows = TakeNextTileRows(remAfterNxt, 512u);
    LoadStreamGenTile<IS_FP16, M::D0, M::I0, EVENT_ID0>(dPtr, iPtr, curRows);
    nxtRows = TakeNextTileRows(remAfterNxt, 512u);
    if (nxtRows > 0u) {
        LoadStreamGenTile<IS_FP16, M::D1, M::I1, EVENT_ID1>(dPtr, iPtr, nxtRows);
    }
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void StreamGenStep(
    uint32_t cur, uint32_t cls, uint32_t curRows, uint32_t nxtRows, uint32_t nextNxtRows,
    uint32_t nb, bool isP5, float rc, float rmin, float halfOmega, float envA, float envB,
    GM_ADDR& dPtr, GM_ADDR& iPtr, GM_ADDR& outPtr) {
    using M = Map512;
    StreamGenPrefetchAndStage0Next<IS_FP16>(cur, nxtRows, nextNxtRows, rc, rmin, dPtr, iPtr);
    uint8_t reps = static_cast<uint8_t>((curRows + 63u) >> 6);
    StreamGenComputeCur<IS_FP16>(cur, cls, reps, nb, isP5, rc, rmin, halfOmega, envA, envB);
    if (cur == 0u) {
        StreamGenEmitOutSlot<IS_FP16, M::OUT0, 0u, EVENT_ID0>(outPtr, curRows, reps, nb, cls);
    } else {
        StreamGenEmitOutSlot<IS_FP16, M::OUT1, 1u, EVENT_ID1>(outPtr, curRows, reps, nb, cls);
    }
}

template <bool IS_FP16>
static __aicore__ __attribute__((always_inline)) inline void RunStreamGen(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t p0, uint32_t baseUnits, float rc, float rmin, float halfOmega, float envA, float envB, uint32_t cid) {
    uint64_t startRow = 0ULL;
    uint64_t remRows = 0ULL;
    if (!InitStreamSliceAndCache(p0, baseUnits, cid, dGm, idxGm, outGm, startRow, remRows)) return;

    using M = Map512;
    const uint32_t nb = static_cast<uint32_t>((p0 >> 32) & 31ULL);
    const bool isP5 = ((p0 >> 37) & 1ULL) != 0ULL;
    GM_ADDR dPtr = dGm + (IS_FP16 ? (startRow << 1) : (startRow << 2));
    GM_ADDR iPtr = idxGm + (startRow << 2);
    GM_ADDR outPtr = outGm + (IS_FP16 ? ((startRow * nb) << 1) : ((startRow * nb) << 2));
    InitStreamPipeFlags();

    uint32_t curRows = 0u;
    uint32_t nxtRows = 0u;
    uint64_t remAfterNxt = 0ULL;
    StreamGenPrefetchPrologue<IS_FP16>(remRows, dPtr, iPtr, curRows, nxtRows, remAfterNxt);

    SetupStreamGenUbConst<IS_FP16>(nb);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Stage0StreamGen<IS_FP16, M::D0, M::I0, M::R0, M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0, EVENT_ID0>(curRows, rc, rmin);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t cls = ClassifyValidFast<M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0>(curRows);

    uint32_t cur = 0u;
    while (true) {
        uint32_t nextNxtRows = TakeNextTileRows(remAfterNxt, 512u);
        StreamGenStep<IS_FP16>(cur, cls, curRows, nxtRows, nextNxtRows, nb, isP5,
                               rc, rmin, halfOmega, envA, envB, dPtr, iPtr, outPtr);
        if (!AdvanceStreamTileState<M>(cur, cls, curRows, nxtRows, nextNxtRows)) break;
    }
    DrainStreamPipes();
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__

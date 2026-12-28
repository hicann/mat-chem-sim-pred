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

struct PolyCoeffsD {
    DeltaTinyCoeffs poly;
    float rc, rmin, negRmin;
    float negLamInvRc, lam, neg4d;
    bool isP5;
};

static __aicore__ __attribute__((always_inline)) inline void InitPolyCoeffsD(
    uint64_t p0, float rc, float rmin, float invH2, float negLamInvRc, float lam, float neg4d,
    PolyCoeffsD& c) {
    MakeDeltaTinyCoeffs(invH2, c.poly);
    c.rc = rc;
    c.rmin = rmin;
    c.negRmin = -rmin;
    c.negLamInvRc = negLamInvRc;
    c.lam = lam;
    c.neg4d = neg4d;
    c.isP5 = ((p0 >> 37) & 1ULL) != 0ULL;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SelectNb8FirstTileCap(uint64_t remRows) {
    constexpr uint32_t TILE_ROWS = 1536u;
    uint32_t tailRows = static_cast<uint32_t>(remRows % static_cast<uint64_t>(TILE_ROWS));
    uint32_t firstCap = TILE_ROWS;
    if (remRows > static_cast<uint64_t>(TILE_ROWS) && remRows <= 32768ULL) {
        if (tailRows >= 384u) {
            firstCap = ((tailRows >> 1) + 63u) & ~63u;
        } else if (tailRows == 0u) {
            firstCap = 512u;
        }
    }
    return firstCap;
}

template <bool ALIGNED, uint32_t D_OFF, uint32_t I_OFF, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void LoadStreamNb8Tile(
    GM_ADDR& dPtr, GM_ADDR& iPtr, uint32_t rows) {
    wait_flag(PIPE_V, PIPE_MTE2, EV);
    LoadB32<D_OFF, ALIGNED>(dPtr, rows << 2);
    LoadB32<I_OFF, ALIGNED>(iPtr, rows << 2);
    set_flag(PIPE_MTE2, PIPE_V, EV);
    dPtr += (rows << 2);
    iPtr += (rows << 2);
}

template <uint32_t D_OFF, uint32_t I_OFF, uint32_t MV_OFF, uint32_t M_ALL1, uint32_t M_ALL0>
static __aicore__ __attribute__((always_inline)) inline void Stage0StreamNb8Delta(
    uint32_t rows, float rc, float rmin) {
    using M = Map1536Nb8;
    uint8_t reps = static_cast<uint8_t>((rows + 63u) >> 6);
    vcmpvs_lt(UbU8<M::M_D>(), UbF32<D_OFF>(), rc, reps, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M::M_I>(), UbI32<I_OFF>(), static_cast<int32_t>(-1), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vnot(UbU16<M::M_I>(), UbU16<M::M_I>(), 1, 1, 1, 8, 8);
    vmaxs(UbF32<D_OFF>(), UbF32<D_OFF>(), rmin, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<MV_OFF>(), UbU16<M::M_D>(), UbU16<M::M_I>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8<M_ALL1>(), UbI32<MV_OFF>(), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<M_ALL0>(), UbI32<MV_OFF>(), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool ALIGNED, uint32_t D_CUR, uint32_t I_CUR, event_t EV_CUR,
          uint32_t D_NXT, uint32_t I_NXT, event_t EV_NXT>
static __aicore__ __attribute__((always_inline)) inline void FusedNb8DeltaBars34(
    PolyCoeffsD& c, bool allValid, uint8_t curReps, uint8_t nxtReps,
    uint32_t nxtRows, uint32_t nextNxtRows, GM_ADDR& dPtr, GM_ADDR& iPtr) {
    using M = Map1536Nb8;
    if (nxtRows > 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EV_NXT);
    }
    if (!allValid) {
        vmins(UbF32<D_CUR>(), UbF32<D_CUR>(), c.rc, curReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    vadds(UbF32<M::O0>(), UbF32<D_CUR>(), c.negRmin, curReps, 1, 1, 8, 8);
    vmuls(UbF32<M::O1>(), UbF32<D_CUR>(), c.negLamInvRc, curReps, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE2, EV_CUR);
    if (nxtRows > 0u) {
        vcmpvs_lt(UbU8<M::M_D>(), UbF32<D_NXT>(), c.rc, nxtReps, 1, 1, 8, 8);
        vcmpvs_eq(UbU8<M::M_I>(), UbI32<I_NXT>(), static_cast<int32_t>(-1), nxtReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    if (nextNxtRows > 0u) {
        LoadStreamNb8Tile<ALIGNED, D_CUR, I_CUR, EV_CUR>(dPtr, iPtr, nextNxtRows);
    }

    vmul(UbF32<M::F0>(), UbF32<M::O0>(), UbF32<M::O0>(), curReps, 1, 1, 1, 8, 8, 8);
    vadds(UbF32<M::SE0>(), UbF32<M::O1>(), c.lam, curReps, 1, 1, 8, 8);
    if (nxtRows > 0u) {
        vnot(UbU16<M::M_I>(), UbU16<M::M_I>(), 1, 1, 1, 8, 8);
        vmaxs(UbF32<D_NXT>(), UbF32<D_NXT>(), c.rmin, nxtReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t MV_NXT, uint32_t ALL1_NXT, uint32_t ALL0_NXT, event_t EV_NXT>
static __aicore__ __attribute__((always_inline)) inline void FusedNb8DeltaBars56(
    PolyCoeffsD& c, uint8_t curReps, uint32_t nxtRows) {
    using M = Map1536Nb8;
    vmul(UbF32<M::O0>(), UbF32<M::F0>(), UbF32<M::F0>(), curReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<M::O1>(), UbF32<M::SE0>(), UbF32<M::SE0>(), curReps, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<M::SO0>(), UbF32<M::F0>(), c.neg4d, curReps, 1, 1, 8, 8);
    if (nxtRows > 0u) {
        vand(UbU16<MV_NXT>(), UbU16<M::M_D>(), UbU16<M::M_I>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vadds(UbF32<M::SO1>(), UbF32<M::O0>(), c.poly.sp0, curReps, 1, 1, 8, 8);
    vadds(UbF32<M::SO4>(), UbF32<M::O0>(), c.poly.sq0, curReps, 1, 1, 8, 8);
    vadds(UbF32<M::SO2>(), UbF32<M::O0>(), c.poly.cp0, curReps, 1, 1, 8, 8);
    vadds(UbF32<M::SO3>(), UbF32<M::O0>(), c.poly.cq0, curReps, 1, 1, 8, 8);
    if (__builtin_expect(c.isP5, 1)) {
        vmul(UbF32<M::E4>(), UbF32<M::O1>(), UbF32<M::SE0>(), curReps, 1, 1, 1, 8, 8, 8);
    }
    if (nxtRows > 0u) {
        vcmpvs_eq(UbU8<ALL1_NXT>(), UbI32<MV_NXT>(), static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
        vcmpvs_eq(UbU8<ALL0_NXT>(), UbI32<MV_NXT>(), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EV_NXT);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t CMP_CUR>
static __aicore__ __attribute__((always_inline)) inline void FusedNb8DeltaBack(
    PolyCoeffsD& c, bool allValid, uint8_t curReps) {
    using M = Map1536Nb8;
    vaxpy(UbF32<M::SO1>(), UbF32<M::F0>(), c.poly.sp1, curReps, 1, 1, 8, 8);
    vaxpy(UbF32<M::SO4>(), UbF32<M::F0>(), c.poly.sq1, curReps, 1, 1, 8, 8);
    vaxpy(UbF32<M::SO2>(), UbF32<M::F0>(), c.poly.cp1, curReps, 1, 1, 8, 8);
    vaxpy(UbF32<M::SO3>(), UbF32<M::F0>(), c.poly.cq1, curReps, 1, 1, 8, 8);
    if (__builtin_expect(c.isP5, 1)) {
        vmul(UbF32<M::SE0>(), UbF32<M::E4>(), UbF32<M::O1>(), curReps, 1, 1, 1, 8, 8, 8);
    } else {
        vmul(UbF32<M::SE0>(), UbF32<M::O1>(), UbF32<M::O1>(), curReps, 1, 1, 1, 8, 8, 8);
    }
    if (!allValid) {
        set_cmpmask(UbU32<CMP_CUR>());
    }
    pipe_barrier(PIPE_V);

    vmul(UbF32<M::SE1>(), UbF32<M::SO1>(), UbF32<M::SO4>(), curReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<M::F0>(), UbF32<M::SO2>(), UbF32<M::SO3>(), curReps, 1, 1, 1, 8, 8, 8);
    if (!allValid) {
        vsel(UbF32<M::SE0>(), UbF32<M::SE0>(), UbF32<M::ZERO_B>(), curReps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    }
    pipe_barrier(PIPE_V);

    vmul(UbF32<M::O0>(), UbF32<M::SE1>(), UbF32<M::F0>(), curReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<M::O1>(), UbF32<M::SE1>(), UbF32<M::SE1>(), curReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(UbF32<M::F0>(), UbF32<M::SE0>(), UbF32<M::O0>(), curReps, 1, 1, 1, 8, 8, 8);
    vmul(UbF32<M::E4>(), UbF32<M::SO0>(), UbF32<M::O1>(), curReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool ALIGNED,
          uint32_t D_CUR, uint32_t I_CUR, uint32_t CMP_CUR, event_t EV_CUR,
          uint32_t D_NXT, uint32_t I_NXT, uint32_t MV_NXT, uint32_t ALL1_NXT, uint32_t ALL0_NXT, event_t EV_NXT>
static __aicore__ __attribute__((always_inline)) inline void ComputeFusedStreamNb8Delta(
    PolyCoeffsD& c, bool allValid, uint8_t curReps,
    uint32_t nxtRows, uint32_t nextNxtRows, GM_ADDR& dPtr, GM_ADDR& iPtr) {
    uint8_t nxtReps = static_cast<uint8_t>((nxtRows + 63u) >> 6);
    FusedNb8DeltaBars34<ALIGNED, D_CUR, I_CUR, EV_CUR, D_NXT, I_NXT, EV_NXT>(
        c, allValid, curReps, nxtReps, nxtRows, nextNxtRows, dPtr, iPtr);
    FusedNb8DeltaBars56<MV_NXT, ALL1_NXT, ALL0_NXT, EV_NXT>(c, curReps, nxtRows);
    FusedNb8DeltaBack<CMP_CUR>(c, allValid, curReps);
}

template <bool ALIGNED,
          uint32_t D_CUR, uint32_t I_CUR, event_t EV_CUR,
          uint32_t D_NXT, uint32_t I_NXT, uint32_t MV_NXT, uint32_t ALL1_NXT, uint32_t ALL0_NXT, event_t EV_NXT>
static __aicore__ __attribute__((always_inline)) inline void StreamNb8HandleZeroSlot(
    PolyCoeffsD& c, uint32_t nxtRows, uint32_t nextNxtRows, GM_ADDR& dPtr, GM_ADDR& iPtr) {
    set_flag(PIPE_V, PIPE_MTE2, EV_CUR);
    if (nextNxtRows > 0u) {
        LoadStreamNb8Tile<ALIGNED, D_CUR, I_CUR, EV_CUR>(dPtr, iPtr, nextNxtRows);
    }
    if (nxtRows > 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EV_NXT);
        Stage0StreamNb8Delta<D_NXT, I_NXT, MV_NXT, ALL1_NXT, ALL0_NXT>(nxtRows, c.rc, c.rmin);
        set_flag(PIPE_V, PIPE_S, EV_NXT);
    }
}

template <bool ALIGNED, uint32_t OUT_OFF, bool USE_VA45, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void StreamNb8EmitOutSlot(
    GM_ADDR& outPtr, uint32_t curRows, uint32_t cls) {
    uint32_t outBytes = curRows << 5;
    uint8_t trReps = static_cast<uint8_t>((curRows + 15u) >> 4);
    uint16_t ds = (trReps == 1u) ? 0u : 16u;
    uint16_t ss = (trReps == 1u) ? 0u : 2u;
    uint8_t zRepsAll = static_cast<uint8_t>(((curRows << 3) + 63u) >> 6);
    wait_flag(PIPE_MTE3, PIPE_V, EV);
    if (cls != 0u) {
        if constexpr (USE_VA45) {
            scatter_vnchwconv_b32(VA4, VA0, trReps, ds, ss);
        } else {
            scatter_vnchwconv_b32(VA2, VA0, trReps, ds, ss);
        }
    } else {
        vector_dup(UbF32<OUT_OFF>(), 0.0f, zRepsAll, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    StoreB32<OUT_OFF, ALIGNED>(outPtr, outBytes);
    set_flag(PIPE_MTE3, PIPE_V, EV);
    outPtr += outBytes;
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void StreamNb8Step(
    PolyCoeffsD& c, uint32_t cur, uint32_t cls, uint32_t curRows, uint32_t nxtRows,
    uint32_t nextNxtRows, GM_ADDR& dPtr, GM_ADDR& iPtr, GM_ADDR& outPtr) {
    using M = Map1536Nb8;
    uint8_t reps = static_cast<uint8_t>((curRows + 63u) >> 6);
    if (cls != 0u) {
        if (cur == 0u) {
            ComputeFusedStreamNb8Delta<ALIGNED, M::D0, M::I0, M::CMP0, EVENT_ID0,
                                       M::D1, M::I1, M::M_VALID1, M::M_ALL1_1, M::M_ALL0_1, EVENT_ID1>(
                c, (cls == 2u), reps, nxtRows, nextNxtRows, dPtr, iPtr);
        } else {
            ComputeFusedStreamNb8Delta<ALIGNED, M::D1, M::I1, M::CMP1, EVENT_ID1,
                                       M::D0, M::I0, M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0, EVENT_ID0>(
                c, (cls == 2u), reps, nxtRows, nextNxtRows, dPtr, iPtr);
        }
        ExpandTreeExact8Fast<M::F0, M::F1, M::F2, M::F3, M::F4, M::F5, M::F6, M::F7,
                             M::E4, M::O0, M::O1>(reps);
    } else if (cur == 0u) {
        StreamNb8HandleZeroSlot<ALIGNED, M::D0, M::I0, EVENT_ID0,
                                M::D1, M::I1, M::M_VALID1, M::M_ALL1_1, M::M_ALL0_1, EVENT_ID1>(
            c, nxtRows, nextNxtRows, dPtr, iPtr);
    } else {
        StreamNb8HandleZeroSlot<ALIGNED, M::D1, M::I1, EVENT_ID1,
                                M::D0, M::I0, M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0, EVENT_ID0>(
            c, nxtRows, nextNxtRows, dPtr, iPtr);
    }
    if (cur == 0u) {
        StreamNb8EmitOutSlot<ALIGNED, M::OUT0, false, EVENT_ID0>(outPtr, curRows, cls);
    } else {
        StreamNb8EmitOutSlot<ALIGNED, M::OUT1, true, EVENT_ID1>(outPtr, curRows, cls);
    }
}

static __aicore__ __attribute__((always_inline)) inline void SetupStreamNb8UbConst() {
    using M = Map1536Nb8;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(UbU32<M::CMP0>(), static_cast<uint32_t>(M::M_VALID0), 1, 1, 1, 8, 0);
    vector_dup(UbU32<M::CMP1>(), static_cast<uint32_t>(M::M_VALID1), 1, 1, 1, 8, 0);
    vector_dup(UbF32<M::ZERO_B>(), 0.0f, 1, 1, 1, 8, 8);
    LoadVa01Src8Exact<M::F0, M::F1, M::F2, M::F3, M::F4, M::F5, M::F6, M::F7>();
    LoadVa23Dst8<M::OUT0>();
    LoadVa45Dst8<M::OUT1>();
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void StreamNb8PrefetchPrologue(
    uint64_t remRows, GM_ADDR& dPtr, GM_ADDR& iPtr,
    uint32_t& curRows, uint32_t& nxtRows, uint64_t& remAfterNxt) {
    using M = Map1536Nb8;
    uint32_t firstCap = SelectNb8FirstTileCap(remRows);
    remAfterNxt = remRows;
    curRows = TakeNextTileRows(remAfterNxt, firstCap);
    LoadStreamNb8Tile<ALIGNED, M::D0, M::I0, EVENT_ID0>(dPtr, iPtr, curRows);
    nxtRows = TakeNextTileRows(remAfterNxt, 1536u);
    if (nxtRows > 0u) {
        LoadStreamNb8Tile<ALIGNED, M::D1, M::I1, EVENT_ID1>(dPtr, iPtr, nxtRows);
    }
}

template <bool ALIGNED>
static __aicore__ __attribute__((always_inline)) inline void RunStreamF32Nb8(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t p0, uint32_t baseUnits,
    float rc, float rmin, float invH2, float negLamInvRc, float lam, float neg4d, uint32_t cid) {
    uint64_t startRow = 0ULL;
    uint64_t remRows = 0ULL;
    if (!InitStreamSliceAndCache(p0, baseUnits, cid, dGm, idxGm, outGm, startRow, remRows)) return;

    using M = Map1536Nb8;
    GM_ADDR dPtr = dGm + (startRow << 2);
    GM_ADDR iPtr = idxGm + (startRow << 2);
    GM_ADDR outPtr = outGm + (startRow << 5);
    InitStreamPipeFlags();

    uint32_t curRows = 0u;
    uint32_t nxtRows = 0u;
    uint64_t remAfterNxt = 0ULL;
    StreamNb8PrefetchPrologue<ALIGNED>(remRows, dPtr, iPtr, curRows, nxtRows, remAfterNxt);

    PolyCoeffsD c;
    InitPolyCoeffsD(p0, rc, rmin, invH2, negLamInvRc, lam, neg4d, c);
    SetupStreamNb8UbConst();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Stage0StreamNb8Delta<M::D0, M::I0, M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0>(curRows, c.rc, c.rmin);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t cls = ClassifyValidFast<M::M_VALID0, M::M_ALL1_0, M::M_ALL0_0>(curRows);

    uint32_t cur = 0u;
    while (true) {
        uint32_t nextNxtRows = TakeNextTileRows(remAfterNxt, 1536u);
        StreamNb8Step<ALIGNED>(c, cur, cls, curRows, nxtRows, nextNxtRows, dPtr, iPtr, outPtr);
        if (!AdvanceStreamTileState<M>(cur, cls, curRows, nxtRows, nextNxtRows)) break;
    }
    DrainStreamPipes();
}

}  // namespace radial_opt
#endif  // __DAV_C220_VEC__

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

#include "swg_vec_ops.h"

namespace sliding_v2 {

#if !defined(__DAV_C220_CUBE__)

struct SwgVgatherUb {
    static constexpr uint32_t X0   = 0u;
    static constexpr uint32_t X1   = 32768u;
    static constexpr uint32_t OUT0 = 65536u;
    static constexpr uint32_t OUT1 = 81920u;
    static constexpr uint32_t MAP  = 98560u;
    static constexpr uint32_t PAT  = 115456u;
    static constexpr uint32_t IDX0 = 132096u;
    static constexpr uint32_t IDX1 = 148480u;
    static constexpr uint32_t TMP  = 164864u;
};

static __aicore__ __attribute__((always_inline)) inline void ComputeFloatDivModFromF32(
    uint32_t ubValRemF, uint32_t ubQuotF, uint32_t ubTmpI32, uint32_t ubScratchF,
    uint32_t divisor, float invDivisor, uint8_t reps)
{
    vmuls(UbPtr<float>(ubQuotF), UbPtr<float>(ubValRemF), invDivisor, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32z(UbPtr<int32_t>(ubTmpI32), UbPtr<float>(ubQuotF), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322f32r(UbPtr<float>(ubQuotF), UbPtr<int32_t>(ubTmpI32), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbPtr<float>(ubScratchF), UbPtr<float>(ubQuotF), -U32ToF32(divisor), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbPtr<float>(ubValRemF), UbPtr<float>(ubValRemF), UbPtr<float>(ubScratchF), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ApplyWindowStrideDilationF32(
    uint32_t ubValF, uint32_t ubQuotF, uint32_t ubTmpI32, uint32_t ubScratchF,
    uint32_t kUse, uint32_t W, uint32_t S, uint32_t D, float invW, uint8_t reps)
{
    if (kUse > 1u) {
        ComputeFloatDivModFromF32(ubValF, ubQuotF, ubTmpI32, ubScratchF, W, invW, reps);
        vmuls(UbPtr<float>(ubQuotF), UbPtr<float>(ubQuotF), U32ToF32(S), reps, 1, 1, 8, 8);
        if (D > 1u) {
            vmuls(UbPtr<float>(ubValF), UbPtr<float>(ubValF), U32ToF32(D), reps, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vadd(UbPtr<float>(ubValF), UbPtr<float>(ubValF), UbPtr<float>(ubQuotF), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    if (D > 1u) {
        vmuls(UbPtr<float>(ubValF), UbPtr<float>(ubValF), U32ToF32(D), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void EmitVgatherSlot(
    __gm__ uint8_t* idxDst, __gm__ uint8_t* outDst, int32_t idxOffset,
    uint32_t curPts, uint32_t curOut, uint8_t curRepsOut,
    bool needRecycle, uint32_t& xBusy, uint32_t& outBusy)
{
    constexpr uint32_t CUR_BIT    = (Slot == 0u) ? 1u : 2u;
    constexpr uint32_t CUR_X_UB   = (Slot == 0u) ? SwgVgatherUb::X0 : SwgVgatherUb::X1;
    constexpr uint32_t CUR_OUT_UB = (Slot == 0u) ? SwgVgatherUb::OUT0 : SwgVgatherUb::OUT1;
    constexpr uint32_t CUR_IDX_UB = (Slot == 0u) ? SwgVgatherUb::IDX0 : SwgVgatherUb::IDX1;
    constexpr event_t EV_X        = (Slot == 0u) ? EVENT_ID0 : EVENT_ID1;
    constexpr event_t EV_IDX      = (Slot == 0u) ? EVENT_ID2 : EVENT_ID3;
    constexpr event_t EV_OUT      = (Slot == 0u) ? EVENT_ID4 : EVENT_ID5;

    if ((outBusy & CUR_BIT) != 0u) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_IDX));
        outBusy &= ~CUR_BIT;
    }
    set_vector_mask(0ULL, ~0ULL);
    VaddsI32Full(UbPtr<int32_t>(CUR_IDX_UB), UbPtr<int32_t>(SwgVgatherUb::PAT), idxOffset, curPts);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_IDX));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_IDX));
    StoreContigB32(idxDst, UbPtr<uint8_t>(CUR_IDX_UB), curPts << 2);

    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_X));
    vgather(UbPtr<uint32_t>(CUR_OUT_UB), UbPtr<uint32_t>(SwgVgatherUb::MAP), CUR_X_UB, 8u, curRepsOut);
    if (needRecycle) {
        set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_X));
        xBusy |= CUR_BIT;
    }
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_OUT));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_OUT));
    StoreContigB32(outDst, UbPtr<uint8_t>(CUR_OUT_UB), curOut << 2);
    if (needRecycle) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_IDX));
        outBusy |= CUR_BIT;
    }
}

static __aicore__ __attribute__((always_inline)) inline void DrainVgatherBusyFlags(
    uint32_t xBusy, uint32_t outBusy)
{
    if ((xBusy & 1u) != 0u) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
    if ((xBusy & 2u) != 0u) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
    if ((outBusy & 1u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); }
    if ((outBusy & 2u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void BuildUbVgatherMapAligned(
    uint32_t W, uint32_t S, uint32_t D, uint32_t C, uint32_t kUse,
    uint32_t nPts, uint32_t padPts, uint8_t repsOut)
{
    BuildArangeI32(SwgVgatherUb::TMP, 0u, D, Align64(W));
    FillWindowsIdx(SwgVgatherUb::PAT, SwgVgatherUb::TMP, W, S, 0u, kUse);
    pipe_barrier(PIPE_V);
    ZeroTailU32(SwgVgatherUb::PAT, nPts, padPts);
    if (C == 1u) {
        set_vector_mask(0ULL, ~0ULL);
        vshl(UbPtr<uint32_t>(SwgVgatherUb::MAP), UbPtr<uint32_t>(SwgVgatherUb::PAT), 2u, repsOut, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    BuildArangeI32(SwgVgatherUb::IDX0, 0u, 1u, Align64(C));
    FillWindowsIdx(SwgVgatherUb::MAP, SwgVgatherUb::IDX0, C, D * C, 0u, W);
    pipe_barrier(PIPE_V);
    uint32_t built = 1u;
    uint32_t windowElems = W * C;
    while (built < kUse) {
        uint32_t take = kUse - built;
        if (take > built) {
            take = built;
        }
        VaddsI32Exact(UbPtr<int32_t>(SwgVgatherUb::MAP) + built * windowElems,
                      UbPtr<int32_t>(SwgVgatherUb::MAP), static_cast<int32_t>(built * S * C), take * windowElems);
        built += take;
    }
    set_vector_mask(0ULL, ~0ULL);
    vshl(UbPtr<uint32_t>(SwgVgatherUb::MAP), UbPtr<uint32_t>(SwgVgatherUb::MAP), 2u, repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void BuildUbVgatherMapGeneral(
    uint32_t W, uint32_t S, uint32_t D, uint32_t C, uint32_t kUse,
    uint32_t padOut, uint8_t repsPts, uint8_t repsOut, float invW, float invC)
{
    BuildArangeI32(SwgVgatherUb::TMP, 0u, 1u, padOut);
    set_vector_mask(0ULL, ~0ULL);

    vconv_s322f32r(UbPtr<float>(SwgVgatherUb::IDX0), UbPtr<int32_t>(SwgVgatherUb::TMP), repsPts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ApplyWindowStrideDilationF32(SwgVgatherUb::IDX0, SwgVgatherUb::IDX1, SwgVgatherUb::PAT, SwgVgatherUb::MAP,
                                 kUse, W, S, D, invW, repsPts);
    vconv_f322s32r(UbPtr<int32_t>(SwgVgatherUb::PAT), UbPtr<float>(SwgVgatherUb::IDX0), repsPts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    if (C == 1u) {
        vshl(UbPtr<uint32_t>(SwgVgatherUb::MAP), UbPtr<uint32_t>(SwgVgatherUb::PAT), 2u, repsOut, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    vconv_s322f32r(UbPtr<float>(SwgVgatherUb::IDX0), UbPtr<int32_t>(SwgVgatherUb::TMP), repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ComputeFloatDivModFromF32(SwgVgatherUb::IDX0, SwgVgatherUb::IDX1, SwgVgatherUb::OUT0, SwgVgatherUb::MAP,
                              C, invC, repsOut);
    ApplyWindowStrideDilationF32(SwgVgatherUb::IDX1, SwgVgatherUb::MAP, SwgVgatherUb::TMP, SwgVgatherUb::OUT1,
                                 kUse, W, S, D, invW, repsOut);
    vmuls(UbPtr<float>(SwgVgatherUb::IDX1), UbPtr<float>(SwgVgatherUb::IDX1), U32ToF32(C), repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbPtr<float>(SwgVgatherUb::IDX1), UbPtr<float>(SwgVgatherUb::IDX1),
         UbPtr<float>(SwgVgatherUb::IDX0), repsOut, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(UbPtr<int32_t>(SwgVgatherUb::TMP), UbPtr<float>(SwgVgatherUb::IDX1), repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshl(UbPtr<uint32_t>(SwgVgatherUb::MAP), UbPtr<uint32_t>(SwgVgatherUb::TMP), 2u, repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void PrefetchUbVgatherX(
    __gm__ const uint8_t* xGm, uint32_t nxtP0, uint32_t nxtK,
    uint32_t S, uint32_t spanWin, uint32_t rowBytes, uint32_t strideBytes, uint32_t& xBusy)
{
    constexpr uint32_t NXT_BIT = (Slot == 0u) ? 2u : 1u;
    constexpr uint32_t NXT_UB  = (Slot == 0u) ? SwgVgatherUb::X1 : SwgVgatherUb::X0;
    constexpr event_t EV_NXT   = (Slot == 0u) ? EVENT_ID1 : EVENT_ID0;

    if ((xBusy & NXT_BIT) != 0u) {
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_NXT));
        xBusy &= ~NXT_BIT;
    }
    uint32_t nxtSpanBytes = ((nxtK - 1u) * S + spanWin) * rowBytes;
    LoadContigB32(UbPtr<uint8_t>(NXT_UB),
                  xGm + static_cast<uint64_t>(nxtP0) * static_cast<uint64_t>(strideBytes),
                  nxtSpanBytes);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_NXT));
}

static __aicore__ __attribute__((always_inline)) inline void RunUbVgatherLoop(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* outGm, __gm__ uint8_t* idxGm,
    uint32_t pStart, uint32_t myP, uint32_t W, uint32_t S, uint32_t C, uint32_t kUse,
    uint32_t spanWin, uint32_t rowBytes, uint32_t winOutBytes, uint32_t strideBytes)
{
    uint32_t doneP = 0u;
    uint32_t slot = 0u;
    uint32_t xBusy = 0u;
    uint32_t outBusy = 0u;

    while (doneP < myP) {
        uint32_t curK = myP - doneP;
        if (curK > kUse) {
            curK = kUse;
        }
        uint32_t remAfter = myP - doneP - curK;
        uint32_t bP0 = pStart + doneP;
        uint32_t curPts = curK * W;
        uint32_t curOut = curPts * C;
        uint8_t curRepsOut = static_cast<uint8_t>((curOut + 63u) >> 6);
        __gm__ uint8_t* idxDst = idxGm + (static_cast<uint64_t>(bP0) * W << 2);
        __gm__ uint8_t* outDst = outGm + static_cast<uint64_t>(bP0) * static_cast<uint64_t>(winOutBytes);

        if (remAfter > 0u) {
            uint32_t nxtK = (remAfter > kUse) ? kUse : remAfter;
            if (slot == 0u) {
                PrefetchUbVgatherX<0u>(xGm, bP0 + curK, nxtK, S, spanWin, rowBytes, strideBytes, xBusy);
            } else {
                PrefetchUbVgatherX<1u>(xGm, bP0 + curK, nxtK, S, spanWin, rowBytes, strideBytes, xBusy);
            }
        }
        if (slot == 0u) {
            EmitVgatherSlot<0u>(idxDst, outDst, static_cast<int32_t>(bP0 * S), curPts, curOut,
                                curRepsOut, remAfter > kUse, xBusy, outBusy);
        } else {
            EmitVgatherSlot<1u>(idxDst, outDst, static_cast<int32_t>(bP0 * S), curPts, curOut,
                                curRepsOut, remAfter > kUse, xBusy, outBusy);
        }
        doneP += curK;
        slot ^= 1u;
    }
    DrainVgatherBusyFlags(xBusy, outBusy);
}

static __aicore__ __attribute__((always_inline)) inline void RunUbVgather(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C, uint32_t K,
    uint32_t pBase, uint32_t pRem, float invW, float invC)
{
    set_mask_norm();
    (void)P;
    SwgCoreRange range = ComputeCorePartition(pBase, pRem);
    if (range.count == 0u) {
        return;
    }
    uint32_t cacheMode = K >> 24;
    K &= 0xFFFFFFu;
    ApplyL2CacheHint(x, out, index, cacheMode);

    uint32_t kUse = (range.count < K) ? range.count : K;
    uint32_t rowBytes = C << 2;
    uint32_t winOutBytes = W * rowBytes;
    uint32_t strideBytes = S * rowBytes;
    uint32_t spanWin = (W - 1u) * D + 1u;

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    __gm__ uint8_t* idxGm = reinterpret_cast<__gm__ uint8_t*>(index);

    uint32_t span0Bytes = ((kUse - 1u) * S + spanWin) * rowBytes;
    LoadContigB32(UbPtr<uint8_t>(SwgVgatherUb::X0),
                  xGm + static_cast<uint64_t>(range.start) * static_cast<uint64_t>(strideBytes),
                  span0Bytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t nPts = kUse * W;
    uint32_t nOut = nPts * C;
    uint32_t padPts = Align64(nPts);
    uint32_t padOut = Align64(nOut);
    uint8_t repsPts = static_cast<uint8_t>(padPts >> 6);
    uint8_t repsOut = static_cast<uint8_t>(padOut >> 6);

    if (((W & 7u) == 0u || kUse == 1u) && ((C & 7u) == 0u || C == 1u)) {
        BuildUbVgatherMapAligned(W, S, D, C, kUse, nPts, padPts, repsOut);
    } else {
        BuildUbVgatherMapGeneral(W, S, D, C, kUse, padOut, repsPts, repsOut, invW, invC);
    }
    ZeroTailU32(SwgVgatherUb::MAP, nOut, padOut);

    RunUbVgatherLoop(xGm, outGm, idxGm, range.start, range.count, W, S, C, kUse,
                     spanWin, rowBytes, winOutBytes, strideBytes);
}

#endif

}  // namespace sliding_v2

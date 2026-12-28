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

static __aicore__ __attribute__((always_inline)) inline void BuildOneShotIdx(
    uint32_t ubIdx0, uint32_t pStart, uint32_t myP, uint32_t W, uint32_t S)
{
    BuildArangeI32(ubIdx0, pStart * S, 1u, Align64(W), myP > 1u);
    if (myP <= 1u) {
        return;
    }
    __ubuf__ int32_t* idxI32 = UbPtr<int32_t>(ubIdx0);
    if ((W & 63u) == 0u) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t reps = static_cast<uint8_t>(W >> 6);
        int32_t sI32 = static_cast<int32_t>(S);
        int32_t delta = sI32;
        uint32_t off = W;
        for (uint32_t k = 1u; k < myP; ++k) {
            vadds(idxI32 + off, idxI32, delta, reps, 1, 1, 8, 8);
            delta += sI32;
            off += W;
        }
        return;
    }
    DoublingFillWindowsIdx(idxI32, W, S, myP);
}

static __aicore__ __attribute__((always_inline)) inline void PackOneShotOut(
    uint32_t ubOut0, uint32_t ubX0, uint32_t myP, uint32_t winBlk, uint32_t strideBlk)
{
    if ((winBlk & 7u) == 0u && winBlk <= 2040u) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t vReps = static_cast<uint8_t>(winBlk >> 3);
        uint32_t winU32 = winBlk << 3;
        uint32_t strideU32 = strideBlk << 3;
        __ubuf__ uint32_t* oPtr = UbPtr<uint32_t>(ubOut0);
        __ubuf__ uint32_t* iPtr = UbPtr<uint32_t>(ubX0);
        for (uint32_t k = 0u; k < myP; ++k) {
            vcopy(oPtr, iPtr, vReps, 1, 1, 8, 8);
            oPtr += winU32;
            iPtr += strideU32;
        }
        return;
    }
    VcopyPackWindows(UbPtr<uint32_t>(ubOut0), UbPtr<uint32_t>(ubX0), myP, winBlk, strideBlk);
}

static __aicore__ __attribute__((always_inline)) inline void RunD1VcopyOneShot(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    uint32_t W        = static_cast<uint32_t>(cfg & 0x1FFFULL);
    uint32_t S        = static_cast<uint32_t>((cfg >> 13) & 0x1FFFULL);
    uint32_t C        = static_cast<uint32_t>((cfg >> 26) & 0x1FFULL);
    uint32_t uBase    = static_cast<uint32_t>((cfg >> 35) & 0x7FFULL);
    uint32_t uRem     = static_cast<uint32_t>((cfg >> 46) & 0x3FFULL);
    uint32_t unitLog2 = static_cast<uint32_t>((cfg >> 56) & 0x7ULL);
    set_mask_norm();
    SwgCoreRange u = ComputeCorePartition(uBase, uRem);
    if (u.count == 0u) {
        return;
    }
    uint32_t pStart = u.start << unitLog2;
    uint32_t myP    = u.count << unitLog2;

    constexpr uint32_t UB_X0   = 0u;
    constexpr uint32_t UB_OUT0 = 65792u;
    constexpr uint32_t UB_IDX0 = 131584u;

    uint32_t rowBytes = C << 2;
    uint32_t winBytes = W * rowBytes;
    uint32_t strideBytes = S * rowBytes;
    uint32_t spanBytes = ((myP - 1u) * S + W) * rowBytes;

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    __gm__ uint8_t* idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    uint64_t xOff = static_cast<uint64_t>(pStart) * static_cast<uint64_t>(strideBytes);
    uint64_t iOff = static_cast<uint64_t>(pStart) * W << 2;
    uint64_t oOff = static_cast<uint64_t>(pStart) * static_cast<uint64_t>(winBytes);

    copy_gm_to_ubuf(UbPtr<uint8_t>(UB_X0), const_cast<__gm__ uint8_t*>(xGm + xOff),
                    0, 1, static_cast<uint16_t>(spanBytes >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    BuildOneShotIdx(UB_IDX0, pStart, myP, W, S);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(idxGm + iOff, UbPtr<uint8_t>(UB_IDX0),
                    0, 1, static_cast<uint16_t>((myP * W) >> 3), 0, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    PackOneShotOut(UB_OUT0, UB_X0, myP, winBytes >> 5, strideBytes >> 5);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outGm + oOff, UbPtr<uint8_t>(UB_OUT0),
                    0, 1, static_cast<uint16_t>((myP * winBytes) >> 5), 0, 0);
}

struct SwgCoal64Ctx {
    static constexpr uint32_t M3_SLOT = 65536u;
    static constexpr uint32_t X_SLOT  = 22528u;
    static constexpr uint32_t IDX_CAP = 16384u;
    static constexpr uint32_t UB_M3_0 = 0u;
    static constexpr uint32_t UB_M3_1 = 65792u;
    static constexpr uint32_t UB_X0   = 131584u;
    static constexpr uint32_t UB_X1   = 154368u;
    static constexpr uint32_t UB_PAT  = 177408u;

    __gm__ const uint8_t* xGm;
    __gm__ uint8_t* outGm;
    __gm__ uint8_t* idxGm;
    uint32_t W;
    uint32_t S;
    uint32_t rowBytes;
    uint32_t winBytes;
    uint32_t strideBytes;
    uint32_t winBlk;
    uint32_t strideBlk;
    uint32_t kMax;
    uint32_t kFirst;
    int32_t idxRollDelta;
    bool xA32;
    bool oA32;
    bool iA32;
    bool fastVcopy64;
    bool fastIdxRoll;
};

template <uint32_t XSlot>
static __aicore__ __attribute__((always_inline)) inline void PrefetchCoal64X(
    const SwgCoal64Ctx& ctx, uint32_t nxtP0, uint32_t nxtK)
{
    constexpr uint32_t NXT_UB = (XSlot == 0u) ? SwgCoal64Ctx::UB_X1 : SwgCoal64Ctx::UB_X0;
    constexpr event_t EV_NXT  = (XSlot == 0u) ? EVENT_ID1 : EVENT_ID0;

    uint32_t nxtSpan = ((nxtK - 1u) * ctx.S + ctx.W) * ctx.rowBytes;
    __gm__ const uint8_t* nxtSrc = ctx.xGm + static_cast<uint64_t>(nxtP0) * static_cast<uint64_t>(ctx.strideBytes);
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_NXT));
    LoadAlignedFlag(UbPtr<uint8_t>(NXT_UB), nxtSrc, nxtSpan, ctx.xA32);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_NXT));
}

static __aicore__ __attribute__((always_inline)) inline void FillCoal64Idx(
    const SwgCoal64Ctx& ctx, uint32_t doneP, uint32_t bP0, uint32_t curK, bool& idxFullReady)
{
    if (idxFullReady) {
        set_vector_mask(0ULL, ~0ULL);
        VaddsI32Full(UbPtr<int32_t>(SwgCoal64Ctx::UB_M3_0),
                     UbPtr<int32_t>(SwgCoal64Ctx::UB_M3_0), ctx.idxRollDelta, curK * ctx.W);
        return;
    }
    if (doneP == 4u && ctx.fastIdxRoll && curK == 16u && ctx.kFirst == 4u) {
        set_vector_mask(0ULL, ~0ULL);
        __ubuf__ int32_t* m0 = UbPtr<int32_t>(SwgCoal64Ctx::UB_M3_0);
        uint32_t w4 = ctx.W << 2;
        uint8_t rep4 = static_cast<uint8_t>(w4 >> 6);
        int32_t s4 = static_cast<int32_t>(ctx.S << 2);
        vadds(m0 + w4,        m0, s4 << 1,        rep4, 1, 1, 8, 8);
        vadds(m0 + (w4 << 1), m0, s4 + (s4 << 1), rep4, 1, 1, 8, 8);
        vadds(m0 + w4 * 3u,   m0, s4 << 2,        rep4, 1, 1, 8, 8);
        vadds(m0,             m0, s4,             rep4, 1, 1, 8, 8);
        idxFullReady = true;
        return;
    }
    FillWindowsIdx(SwgCoal64Ctx::UB_M3_0, SwgCoal64Ctx::UB_PAT, ctx.W, ctx.S, bP0, curK);
    if (ctx.fastIdxRoll && curK == ctx.kMax) {
        idxFullReady = true;
    }
}

static __aicore__ __attribute__((always_inline)) inline void StepCoal64Batch(
    const SwgCoal64Ctx& ctx, uint32_t doneP, uint32_t bP0, uint32_t curK,
    uint32_t remAfter, uint32_t xSlot, bool& idxFullReady)
{
    if (remAfter > 0u) {
        uint32_t nxtK = (remAfter > ctx.kMax) ? ctx.kMax : remAfter;
        if (xSlot == 0u) {
            PrefetchCoal64X<0u>(ctx, bP0 + curK, nxtK);
        } else {
            PrefetchCoal64X<1u>(ctx, bP0 + curK, nxtK);
        }
    }

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    FillCoal64Idx(ctx, doneP, bP0, curK, idxFullReady);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    StoreAlignedFlag(ctx.idxGm + (static_cast<uint64_t>(bP0) * ctx.W << 2),
                     UbPtr<uint8_t>(SwgCoal64Ctx::UB_M3_0), (curK * ctx.W) << 2, ctx.iA32);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

    uint32_t curXUb = (xSlot == 0u) ? SwgCoal64Ctx::UB_X0 : SwgCoal64Ctx::UB_X1;
    if (xSlot == 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    if (ctx.fastVcopy64) {
        PackOneShotOut(SwgCoal64Ctx::UB_M3_1, curXUb, curK, ctx.winBlk, ctx.strideBlk);
    } else {
        VcopyPackWindows(UbPtr<uint32_t>(SwgCoal64Ctx::UB_M3_1),
                         UbPtr<uint32_t>(curXUb), curK, ctx.winBlk, ctx.strideBlk);
    }
    if (xSlot == 0u) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    StoreAlignedFlag(ctx.outGm + static_cast<uint64_t>(bP0) * static_cast<uint64_t>(ctx.winBytes),
                     UbPtr<uint8_t>(SwgCoal64Ctx::UB_M3_1), curK * ctx.winBytes, ctx.oA32);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline SwgCoal64Ctx InitCoal64Ctx(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t W, uint32_t S, uint32_t C, uint32_t myP)
{
    SwgCoal64Ctx ctx;
    ctx.xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    ctx.outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    ctx.idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    ctx.W = W;
    ctx.S = S;
    ctx.rowBytes = C << 2;
    ctx.winBytes = W * ctx.rowBytes;
    ctx.strideBytes = S * ctx.rowBytes;
    ctx.winBlk = ctx.winBytes >> 5;
    ctx.strideBlk = ctx.strideBytes >> 5;

    uint32_t kMax = SwgCoal64Ctx::M3_SLOT / ctx.winBytes;
    uint32_t kIdx = SwgCoal64Ctx::IDX_CAP / W;
    uint32_t kX = (SwgCoal64Ctx::X_SLOT - ctx.winBytes) / ctx.strideBytes + 1u;
    if (kMax > kIdx) { kMax = kIdx; }
    if (kMax > kX) { kMax = kX; }
    if (kMax < 1u) { kMax = 1u; }
    ctx.kMax = kMax;
    ctx.fastIdxRoll = ((W & 63u) == 0u);
    ctx.kFirst = (myP > kMax && kMax >= 8u && ctx.fastIdxRoll) ? 4u : ((myP > kMax) ? kMax : myP);
    ctx.idxRollDelta = static_cast<int32_t>(kMax * S);
    ctx.xA32 = ((reinterpret_cast<uint64_t>(ctx.xGm) & 31ULL) == 0ULL);
    ctx.oA32 = ((reinterpret_cast<uint64_t>(ctx.outGm) & 31ULL) == 0ULL);
    ctx.iA32 = ((reinterpret_cast<uint64_t>(ctx.idxGm) & 31ULL) == 0ULL);
    ctx.fastVcopy64 = ((ctx.winBlk & 7u) == 0u) && (ctx.winBlk >= 8u) && (ctx.winBlk <= 2040u);
    return ctx;
}

static __aicore__ __attribute__((always_inline)) inline void RunD1VcopyCoal64(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    (void)P;
    SwgCoreRange range;
    if (!PrepareCoreWindowJob(x, out, index, pBase, pRem, cacheMode, range)) {
        return;
    }
    SwgCoal64Ctx ctx = InitCoal64Ctx(x, out, index, W, S, C, range.count);

    uint32_t span0 = ((ctx.kFirst - 1u) * S + W) * ctx.rowBytes;
    LoadAlignedFlag(UbPtr<uint8_t>(SwgCoal64Ctx::UB_X0),
                    ctx.xGm + static_cast<uint64_t>(range.start) * static_cast<uint64_t>(ctx.strideBytes),
                    span0, ctx.xA32);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    BuildArangeI32(SwgCoal64Ctx::UB_PAT, 0u, 1u, Align64(W));

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    bool idxFullReady = false;
    uint32_t doneP = 0u;
    uint32_t xSlot = 0u;
    while (doneP < range.count) {
        uint32_t curK = (doneP == 0u) ? ctx.kFirst : ((range.count - doneP > ctx.kMax) ? ctx.kMax : (range.count - doneP));
        uint32_t remAfter = range.count - doneP - curK;
        StepCoal64Batch(ctx, doneP, range.start + doneP, curK, remAfter, xSlot, idxFullReady);
        doneP += curK;
        xSlot ^= 1u;
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

#endif

}  // namespace sliding_v2

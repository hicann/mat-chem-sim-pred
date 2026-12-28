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

struct SwgBatchReuseCtx {
    static constexpr uint32_t X_SLOT_BYTES = 53248u;
    static constexpr uint32_t UB_X0        = 0u;
    static constexpr uint32_t UB_X1        = 53760u;
    static constexpr uint32_t UB_PAT       = 107520u;
    static constexpr uint32_t UB_IDX0      = 124416u;
    static constexpr uint32_t UB_IDX1      = 157696u;
    static constexpr uint32_t IDX_CAP      = 8192u;

    __gm__ const uint8_t* xGm;
    __gm__ uint8_t* outGm;
    __gm__ uint8_t* idxGm;
    uint32_t W;
    uint32_t S;
    uint32_t rowBytes;
    uint32_t winBytes;
    uint32_t strideBytes;
    uint32_t kMaxX;
    uint32_t kMaxIdx;
    uint16_t winBlk;
    bool outAligned32;
    bool idxAligned32;
};

template <uint32_t XSlot>
static __aicore__ __attribute__((always_inline)) inline void PrefetchBatchReuseX(
    const SwgBatchReuseCtx& ctx, uint32_t nxtP0, uint32_t nxtK, uint32_t& xBusy)
{
    constexpr uint32_t NXT_BIT = (XSlot == 0u) ? 2u : 1u;
    constexpr uint32_t NXT_UB  = (XSlot == 0u) ? SwgBatchReuseCtx::UB_X1 : SwgBatchReuseCtx::UB_X0;
    constexpr event_t EV_NXT   = (XSlot == 0u) ? EVENT_ID1 : EVENT_ID0;

    if ((xBusy & NXT_BIT) != 0u) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EV_NXT));
        xBusy &= ~NXT_BIT;
    }
    uint32_t nxtSpanBytes = ((nxtK - 1u) * ctx.S + ctx.W) * ctx.rowBytes;
    LoadContigB32(UbPtr<uint8_t>(NXT_UB),
                  ctx.xGm + static_cast<uint64_t>(nxtP0) * static_cast<uint64_t>(ctx.strideBytes),
                  nxtSpanBytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EV_NXT));
}

template <uint32_t IdxSlot>
static __aicore__ __attribute__((always_inline)) inline void PrefetchBatchReuseIdx(
    const SwgBatchReuseCtx& ctx, uint32_t p0, uint32_t subK, uint32_t& idxBusy)
{
    constexpr uint32_t BIT = (IdxSlot == 0u) ? 1u : 2u;
    constexpr uint32_t UB  = (IdxSlot == 0u) ? SwgBatchReuseCtx::UB_IDX0 : SwgBatchReuseCtx::UB_IDX1;
    constexpr event_t EV   = (IdxSlot == 0u) ? EVENT_ID2 : EVENT_ID3;

    if ((idxBusy & BIT) != 0u) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV));
        idxBusy &= ~BIT;
    }
    FillWindowsIdx(UB, SwgBatchReuseCtx::UB_PAT, ctx.W, ctx.S, p0, subK);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV));
}

template <uint32_t IdxSlot>
static __aicore__ __attribute__((always_inline)) inline void FlushBatchReuseSubIdx(
    const SwgBatchReuseCtx& ctx, uint32_t p0, uint32_t subK, bool markBusy, uint32_t& idxBusy)
{
    constexpr uint32_t BIT = (IdxSlot == 0u) ? 1u : 2u;
    constexpr uint32_t UB  = (IdxSlot == 0u) ? SwgBatchReuseCtx::UB_IDX0 : SwgBatchReuseCtx::UB_IDX1;
    constexpr event_t EV   = (IdxSlot == 0u) ? EVENT_ID2 : EVENT_ID3;

    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV));
    StoreIdxAlignedOrContig(ctx.idxGm + (static_cast<uint64_t>(p0) * ctx.W << 2),
                            UbPtr<uint8_t>(UB), (subK * ctx.W) << 2, ctx.idxAligned32);
    if (markBusy) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV));
        idxBusy |= BIT;
    }
}

static __aicore__ __attribute__((always_inline)) inline void StoreBatchReuseWindows(
    const SwgBatchReuseCtx& ctx, __gm__ uint8_t*& dstOut, uint32_t& srcUbOff, uint32_t count)
{
    if (ctx.outAligned32) {
        for (uint32_t k = 0u; k < count; ++k) {
            copy_ubuf_to_gm(dstOut, UbPtr<uint8_t>(srcUbOff), 0, 1, ctx.winBlk, 0, 0);
            dstOut += ctx.winBytes;
            srcUbOff += ctx.strideBytes;
        }
        return;
    }
    for (uint32_t k = 0u; k < count; ++k) {
        copy_ubuf_to_gm_align_b32(dstOut, UbPtr<uint8_t>(srcUbOff), 0, 1, ctx.winBytes, 0, 0, 0, 0);
        dstOut += ctx.winBytes;
        srcUbOff += ctx.strideBytes;
    }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t PrimeBatchReuseFirstIdx(
    const SwgBatchReuseCtx& ctx, uint32_t doneP, uint32_t batchP0, uint32_t curK,
    uint32_t remAfter, uint32_t& idxSlot, uint32_t& idxBusy)
{
    uint32_t firstSub = (curK > ctx.kMaxIdx) ? ctx.kMaxIdx : curK;
    if (doneP == 0u && ctx.W >= 512u && firstSub > 4u) {
        firstSub = 4u;
    }
    bool markFirstBusy = (firstSub < curK || remAfter > 0u);
    if (idxSlot == 0u) {
        PrefetchBatchReuseIdx<0u>(ctx, batchP0, firstSub, idxBusy);
        FlushBatchReuseSubIdx<0u>(ctx, batchP0, firstSub, markFirstBusy, idxBusy);
    } else {
        PrefetchBatchReuseIdx<1u>(ctx, batchP0, firstSub, idxBusy);
        FlushBatchReuseSubIdx<1u>(ctx, batchP0, firstSub, markFirstBusy, idxBusy);
    }
    idxSlot ^= 1u;
    if (firstSub < curK) {
        uint32_t nxtSubK = curK - firstSub;
        if (nxtSubK > ctx.kMaxIdx) {
            nxtSubK = ctx.kMaxIdx;
        }
        if (idxSlot == 0u) {
            PrefetchBatchReuseIdx<0u>(ctx, batchP0 + firstSub, nxtSubK, idxBusy);
        } else {
            PrefetchBatchReuseIdx<1u>(ctx, batchP0 + firstSub, nxtSubK, idxBusy);
        }
    }
    return firstSub;
}

static __aicore__ __attribute__((always_inline)) inline void DrainBatchReuseSubBatches(
    const SwgBatchReuseCtx& ctx, uint32_t batchP0, uint32_t curK, uint32_t firstSub,
    uint32_t remAfter, __gm__ uint8_t*& dstOut, uint32_t& srcUbOff,
    uint32_t& idxSlot, uint32_t& idxBusy)
{
    uint32_t subDone = firstSub;
    while (subDone < curK) {
        uint32_t subK = curK - subDone;
        if (subK > ctx.kMaxIdx) {
            subK = ctx.kMaxIdx;
        }
        uint32_t subP0 = batchP0 + subDone;
        bool markBusy = (subDone + subK < curK || remAfter > 0u);
        if (idxSlot == 0u) {
            FlushBatchReuseSubIdx<0u>(ctx, subP0, subK, markBusy, idxBusy);
        } else {
            FlushBatchReuseSubIdx<1u>(ctx, subP0, subK, markBusy, idxBusy);
        }
        idxSlot ^= 1u;
        if (subDone + subK < curK) {
            uint32_t nxtSubK = curK - subDone - subK;
            if (nxtSubK > ctx.kMaxIdx) {
                nxtSubK = ctx.kMaxIdx;
            }
            if (idxSlot == 0u) {
                PrefetchBatchReuseIdx<0u>(ctx, subP0 + subK, nxtSubK, idxBusy);
            } else {
                PrefetchBatchReuseIdx<1u>(ctx, subP0 + subK, nxtSubK, idxBusy);
            }
        }
        StoreBatchReuseWindows(ctx, dstOut, srcUbOff, subK);
        subDone += subK;
    }
}

static __aicore__ __attribute__((always_inline)) inline void StepBatchReuseOuter(
    const SwgBatchReuseCtx& ctx, uint32_t doneP, uint32_t batchP0, uint32_t curK,
    uint32_t remAfter, uint32_t xSlot, uint32_t& idxSlot, uint32_t& idxBusy, uint32_t& xBusy)
{
    if (remAfter > 0u) {
        uint32_t nxtK = (remAfter > ctx.kMaxX) ? ctx.kMaxX : remAfter;
        if (xSlot == 0u) {
            PrefetchBatchReuseX<0u>(ctx, batchP0 + curK, nxtK, xBusy);
        } else {
            PrefetchBatchReuseX<1u>(ctx, batchP0 + curK, nxtK, xBusy);
        }
    }
    uint32_t firstSub = PrimeBatchReuseFirstIdx(ctx, doneP, batchP0, curK, remAfter, idxSlot, idxBusy);
    if (xSlot == 0u) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    __gm__ uint8_t* dstOut = ctx.outGm + static_cast<uint64_t>(batchP0) * static_cast<uint64_t>(ctx.winBytes);
    uint32_t srcUbOff = (xSlot == 0u) ? SwgBatchReuseCtx::UB_X0 : SwgBatchReuseCtx::UB_X1;
    StoreBatchReuseWindows(ctx, dstOut, srcUbOff, firstSub);
    DrainBatchReuseSubBatches(ctx, batchP0, curK, firstSub, remAfter, dstOut, srcUbOff, idxSlot, idxBusy);

    if (remAfter > ctx.kMaxX) {
        if (xSlot == 0u) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            xBusy |= 1u;
        } else {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            xBusy |= 2u;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline SwgBatchReuseCtx InitBatchReuseCtx(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t W, uint32_t S, uint32_t C)
{
    SwgBatchReuseCtx ctx;
    ctx.xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    ctx.outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    ctx.idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    ctx.W = W;
    ctx.S = S;
    ctx.rowBytes = C << 2;
    ctx.winBytes = W * ctx.rowBytes;
    ctx.strideBytes = S * ctx.rowBytes;
    ctx.kMaxX = (SwgBatchReuseCtx::X_SLOT_BYTES - ctx.winBytes) / ctx.strideBytes + 1u;
    ctx.kMaxIdx = SwgBatchReuseCtx::IDX_CAP / W;
    if (ctx.kMaxIdx < 1u) {
        ctx.kMaxIdx = 1u;
    }
    ctx.winBlk = static_cast<uint16_t>(ctx.winBytes >> 5);
    ctx.outAligned32 = ((reinterpret_cast<uint64_t>(ctx.outGm) & 31ULL) == 0ULL);
    ctx.idxAligned32 = ((reinterpret_cast<uint64_t>(ctx.idxGm) & 31ULL) == 0ULL);
    return ctx;
}

static __aicore__ __attribute__((always_inline)) inline void RunD1BatchReuse(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    (void)P;
    SwgCoreRange range;
    if (!PrepareCoreWindowJob(x, out, index, pBase, pRem, cacheMode, range)) {
        return;
    }
    SwgBatchReuseCtx ctx = InitBatchReuseCtx(x, out, index, W, S, C);
    uint32_t k0 = (range.count > ctx.kMaxX) ? ctx.kMaxX : range.count;
    LoadContigB32(UbPtr<uint8_t>(SwgBatchReuseCtx::UB_X0),
                  ctx.xGm + static_cast<uint64_t>(range.start) * static_cast<uint64_t>(ctx.strideBytes),
                  ((k0 - 1u) * S + W) * ctx.rowBytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    BuildArangeI32(SwgBatchReuseCtx::UB_PAT, 0u, 1u, Align64(W));

    uint32_t doneP = 0u;
    uint32_t xSlot = 0u;
    uint32_t idxSlot = 0u;
    uint32_t idxBusy = 0u;
    uint32_t xBusy = 0u;
    while (doneP < range.count) {
        uint32_t curK = range.count - doneP;
        if (curK > ctx.kMaxX) {
            curK = ctx.kMaxX;
        }
        uint32_t remAfter = range.count - doneP - curK;
        StepBatchReuseOuter(ctx, doneP, range.start + doneP, curK, remAfter, xSlot, idxSlot, idxBusy, xBusy);
        doneP += curK;
        xSlot ^= 1u;
    }
    if ((idxBusy & 1u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); }
    if ((idxBusy & 2u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
    if ((xBusy & 1u) != 0u) { wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
    if ((xBusy & 2u) != 0u) { wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); }
    pipe_barrier(PIPE_MTE3);
}

#endif

}  // namespace sliding_v2

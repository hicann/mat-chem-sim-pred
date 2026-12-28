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

struct SwgRingGenCtx {
    __gm__ const uint8_t* xGm;
    __gm__ uint8_t* outGm;
    __gm__ uint8_t* idxGm;
    uint64_t coreXBase;
    uint32_t pStart;
    uint32_t myP;
    uint32_t W;
    uint32_t S;
    uint32_t q;
    uint32_t M;
    uint32_t strideBytes;
    uint32_t winBytes;
    uint32_t totalChunks;
    uint32_t ubPat;
    uint32_t ubIdx[2];
    uint32_t kMaxIdx;
    bool outAligned32;
    bool idxAligned32;
};

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void FlushRingGenIdxSlot(
    const SwgRingGenCtx& ctx, uint32_t idxDone, uint32_t subK, uint32_t& idxBusy)
{
    constexpr uint32_t BIT = (Slot == 0u) ? 1u : 2u;
    constexpr event_t EV   = (Slot == 0u) ? EVENT_ID6 : EVENT_ID7;

    if ((idxBusy & BIT) != 0u) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV));
        idxBusy &= ~BIT;
    }
    FillWindowsIdx(ctx.ubIdx[Slot], ctx.ubPat, ctx.W, ctx.S, ctx.pStart + idxDone, subK);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV));
    StoreIdxAlignedOrContig(ctx.idxGm + (static_cast<uint64_t>(ctx.pStart + idxDone) * ctx.W << 2),
                            UbPtr<uint8_t>(ctx.ubIdx[Slot]), (subK * ctx.W) << 2, ctx.idxAligned32);
    if (idxDone + subK < ctx.myP) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV));
        idxBusy |= BIT;
    }
}

static __aicore__ __attribute__((always_inline)) inline void StoreRingGenWindow(
    const SwgRingGenCtx& ctx, __gm__ uint8_t* dstOut, uint32_t head)
{
    if (head + ctx.q <= ctx.M) {
        StoreAlignedFlag(dstOut, UbPtr<uint8_t>(head * ctx.strideBytes), ctx.winBytes, ctx.outAligned32);
        return;
    }
    uint32_t part1Bytes = (ctx.M - head) * ctx.strideBytes;
    uint32_t part2Bytes = ctx.winBytes - part1Bytes;
    StoreAlignedFlag(dstOut, UbPtr<uint8_t>(head * ctx.strideBytes), part1Bytes, ctx.outAligned32);
    StoreAlignedFlag(dstOut + part1Bytes, UbPtr<uint8_t>(0u), part2Bytes, ctx.outAligned32);
}

static __aicore__ __attribute__((always_inline)) inline SwgRingGenCtx InitRingGenCtx(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t pStart, uint32_t myP, uint32_t W, uint32_t S, uint32_t C)
{
    SwgRingGenCtx ctx;
    ctx.xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    ctx.outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    ctx.idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    ctx.pStart = pStart;
    ctx.myP = myP;
    ctx.W = W;
    ctx.S = S;
    ctx.q = W / S;
    uint32_t rowBytes = C << 2;
    ctx.strideBytes = S * rowBytes;
    ctx.winBytes = W * rowBytes;
    ctx.totalChunks = myP + ctx.q - 1u;
    ctx.coreXBase = static_cast<uint64_t>(pStart) * static_cast<uint64_t>(ctx.strideBytes);
    ctx.outAligned32 = ((reinterpret_cast<uint64_t>(ctx.outGm) & 31ULL) == 0ULL);
    ctx.idxAligned32 = ((reinterpret_cast<uint64_t>(ctx.idxGm) & 31ULL) == 0ULL);

    uint32_t idxCap = 5120u;
    if (W <= 2048u && (ctx.q + 3u) <= 6u && (ctx.q + 3u) * ctx.strideBytes <= 163840u) {
        ctx.M = ctx.q + 3u;
        ctx.ubPat = 164608u;
        ctx.ubIdx[0] = 173056u;
        ctx.ubIdx[1] = 183808u;
        idxCap = 2560u;
    } else {
        ctx.M = ctx.q + 2u;
        ctx.ubPat = 135936u;
        ctx.ubIdx[0] = 152576u;
        ctx.ubIdx[1] = 173056u;
    }
    ctx.kMaxIdx = idxCap / W;
    if (ctx.kMaxIdx < 1u) {
        ctx.kMaxIdx = 1u;
    }
    return ctx;
}

static __aicore__ __attribute__((always_inline)) inline void PrimeRingGenChunks(const SwgRingGenCtx& ctx)
{
    LoadContigB32(UbPtr<uint8_t>(0u), ctx.xGm + ctx.coreXBase, ctx.winBytes);
    SetMte2ToMte3(ctx.q - 1u);
    uint32_t initExtra = ctx.M - ctx.q - 1u;
    for (uint32_t e = 0u; e < initExtra; ++e) {
        uint32_t cIdx = ctx.q + e;
        if (cIdx < ctx.totalChunks) {
            LoadContigB32(UbPtr<uint8_t>(cIdx * ctx.strideBytes),
                          ctx.xGm + ctx.coreXBase + static_cast<uint64_t>(cIdx) * ctx.strideBytes,
                          ctx.strideBytes);
            SetMte2ToMte3(cIdx);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void StepRingGenWindow(
    const SwgRingGenCtx& ctx, uint32_t k, __gm__ uint8_t*& dstOut,
    uint32_t& idxDone, uint32_t& idxSlot, uint32_t& idxBusy,
    uint32_t& head, uint32_t& tail, uint32_t& dstSlot)
{
    if (k == idxDone) {
        uint32_t subK = ctx.myP - idxDone;
        if (subK > ctx.kMaxIdx) {
            subK = ctx.kMaxIdx;
        }
        if (idxSlot == 0u) {
            FlushRingGenIdxSlot<0u>(ctx, idxDone, subK, idxBusy);
        } else {
            FlushRingGenIdxSlot<1u>(ctx, idxDone, subK, idxBusy);
        }
        idxDone += subK;
        idxSlot ^= 1u;
    }
    WaitMte2ToMte3(tail);
    StoreRingGenWindow(ctx, dstOut, head);
    dstOut += ctx.winBytes;
    if (k + ctx.M < ctx.totalChunks) {
        SetMte3ToMte2(head);
    }
    uint32_t nextC = k + ctx.M - 1u;
    if (nextC < ctx.totalChunks) {
        if (nextC >= ctx.M) {
            WaitMte3ToMte2(dstSlot);
        }
        LoadContigB32(UbPtr<uint8_t>(dstSlot * ctx.strideBytes),
                      ctx.xGm + ctx.coreXBase + static_cast<uint64_t>(nextC) * ctx.strideBytes,
                      ctx.strideBytes);
        SetMte2ToMte3(dstSlot);
    }
    head = (head + 1u == ctx.M) ? 0u : (head + 1u);
    tail = (tail + 1u == ctx.M) ? 0u : (tail + 1u);
    dstSlot = (dstSlot + 1u == ctx.M) ? 0u : (dstSlot + 1u);
}

static __aicore__ __attribute__((always_inline)) inline void RunD1Ring(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    (void)P;
    SwgCoreRange range;
    if (!PrepareCoreWindowJob(x, out, index, pBase, pRem, cacheMode, range)) {
        return;
    }
    SwgRingGenCtx ctx = InitRingGenCtx(x, out, index, range.start, range.count, W, S, C);

    PrimeRingGenChunks(ctx);
    BuildArangeI32(ctx.ubPat, 0u, 1u, Align64(W));

    uint32_t idxBusy = 0u;
    uint32_t firstIdxK = (ctx.myP > ctx.kMaxIdx) ? ctx.kMaxIdx : ctx.myP;
    FlushRingGenIdxSlot<0u>(ctx, 0u, firstIdxK, idxBusy);
    uint32_t idxDone = firstIdxK;
    uint32_t idxSlot = (idxDone < ctx.myP) ? 1u : 0u;

    uint32_t head = 0u;
    uint32_t tail = ctx.q - 1u;
    uint32_t dstSlot = ctx.M - 1u;
    __gm__ uint8_t* dstOut = ctx.outGm + static_cast<uint64_t>(ctx.pStart) * ctx.winBytes;
    for (uint32_t k = 0u; k < ctx.myP; ++k) {
        StepRingGenWindow(ctx, k, dstOut, idxDone, idxSlot, idxBusy, head, tail, dstSlot);
    }
    if ((idxBusy & 1u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); }
    if ((idxBusy & 2u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7); }
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void DecimateAndStoreD2Out(
    __gm__ uint8_t* og, uint32_t uxCur, uint32_t p0, uint32_t cur,
    uint32_t W, uint32_t S, uint32_t bytes, event_t evCur)
{
    constexpr uint32_t UO = 65792u;
    constexpr uint32_t UT = 176128u;
    uint32_t span = (cur - 1u) * S + 2u * W - 1u;
    set_mask_count();
    set_vector_mask(0ULL, span);
    vreducev2(UbPtr<uint32_t>(UT), UbPtr<uint32_t>(uxCur), UbPtr<uint32_t>(uxCur) + 1024u, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE2, evCur);

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    VcopyPackWindows(UbPtr<uint32_t>(UO), UbPtr<uint32_t>(UT), cur, W >> 3, S >> 4);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    StoreContigB32(og + (static_cast<uint64_t>(p0) * W << 2), UbPtr<uint8_t>(UO), bytes);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void StepD2ReuseSlot(
    const __gm__ uint8_t* xg, __gm__ uint8_t* og, __gm__ uint8_t* ig,
    uint32_t W, uint32_t S, uint32_t K, uint32_t p0, uint32_t cur, uint32_t remain)
{
    constexpr uint32_t UI  = 0u;
    constexpr uint32_t UX0 = 131584u;
    constexpr uint32_t UX1 = 153856u;
    constexpr uint32_t UP  = 187648u;
    constexpr uint32_t UX_CUR = (Slot == 0u) ? UX0 : UX1;
    constexpr uint32_t UX_NXT = (Slot == 0u) ? UX1 : UX0;
    constexpr event_t EV_CUR  = (Slot == 0u) ? EVENT_ID0 : EVENT_ID1;
    constexpr event_t EV_NXT  = (Slot == 0u) ? EVENT_ID1 : EVENT_ID0;

    if (remain > 0u) {
        uint32_t nk = (remain < K) ? remain : K;
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_NXT));
        LoadContigB32(UbPtr<uint8_t>(UX_NXT), xg + (static_cast<uint64_t>(p0 + cur) * S << 2),
                      ((nk - 1u) * S + 2u * W - 1u) << 2);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_NXT));
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    FillWindowsIdx(UI, UP, W, S, p0, cur);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    uint32_t bytes = (cur * W) << 2;
    StoreContigB32(ig + (static_cast<uint64_t>(p0) * W << 2), UbPtr<uint8_t>(UI), bytes);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_CUR));
    DecimateAndStoreD2Out(og, UX_CUR, p0, cur, W, S, bytes, static_cast<event_t>(EV_CUR));
}

static __aicore__ __attribute__((always_inline)) inline void RunD2Reuse(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t K, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    (void)P;
    SwgCoreRange range;
    if (!PrepareCoreWindowJob(x, out, index, pBase, pRem, cacheMode, range)) {
        return;
    }

    constexpr uint32_t UX0 = 131584u;
    constexpr uint32_t UP  = 187648u;
    const __gm__ uint8_t* xg = reinterpret_cast<const __gm__ uint8_t*>(x);
    __gm__ uint8_t* og = reinterpret_cast<__gm__ uint8_t*>(out);
    __gm__ uint8_t* ig = reinterpret_cast<__gm__ uint8_t*>(index);

    uint32_t k0 = (range.count < K) ? range.count : K;
    LoadContigB32(UbPtr<uint8_t>(UX0), xg + (static_cast<uint64_t>(range.start) * S << 2),
                  ((k0 - 1u) * S + 2u * W - 1u) << 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    BuildArangeI32(UP, 0u, 2u, Align64(W));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    uint32_t done = 0u;
    uint32_t slot = 0u;
    while (done < range.count) {
        uint32_t cur = range.count - done;
        if (cur > K) {
            cur = K;
        }
        uint32_t remain = range.count - done - cur;
        if (slot == 0u) {
            StepD2ReuseSlot<0u>(xg, og, ig, W, S, K, range.start + done, cur, remain);
        } else {
            StepD2ReuseSlot<1u>(xg, og, ig, W, S, K, range.start + done, cur, remain);
        }
        done += cur;
        slot ^= 1u;
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_MTE3);
}

#endif

}  // namespace sliding_v2

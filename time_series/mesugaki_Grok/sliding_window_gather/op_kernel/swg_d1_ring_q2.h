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

struct SwgRingQ2IdxState {
    uint32_t written;
    uint32_t prefetched;
    uint32_t slot;
    uint32_t m3Free;
};

struct SwgRingQ2Ctx {
    __gm__ uint8_t* xBase;
    __gm__ uint8_t* dstOut;
    __gm__ uint8_t* idxGm;
    uint32_t pStart;
    uint32_t myP;
    uint32_t W;
    uint32_t S;
    uint32_t strideBytes;
    uint32_t winBytes;
    uint32_t totalChunks;
    uint32_t kMaxIdx;
    uint16_t sBlk;
    uint16_t wBlk;
};

template <event_t EvPair, event_t EvSingle>
static __aicore__ __attribute__((always_inline)) inline void LoadRingQ2PairOrSingle(
    uint32_t ubOff, __gm__ uint8_t* xNxt, bool hasPair, uint16_t wBlk, uint16_t sBlk)
{
    if (hasPair) {
        copy_gm_to_ubuf(UbPtr<uint8_t>(ubOff), xNxt, 0, 1, wBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EvPair);
    } else {
        copy_gm_to_ubuf(UbPtr<uint8_t>(ubOff), xNxt, 0, 1, sBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EvSingle);
    }
}

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void FlushRingQ2IdxSlot(
    const SwgRingQ2Ctx& ctx, uint32_t ubPat, uint32_t ubCur, uint32_t ubNxt, SwgRingQ2IdxState& st)
{
    constexpr event_t EV_CUR = (Slot == 0u) ? EVENT_ID6 : EVENT_ID7;
    constexpr event_t EV_NXT = (Slot == 0u) ? EVENT_ID7 : EVENT_ID6;
    constexpr uint32_t CUR_BIT = (Slot == 0u) ? 1u : 2u;
    constexpr uint32_t NXT_BIT = (Slot == 0u) ? 2u : 1u;

    uint32_t curIdxK = st.prefetched - st.written;
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_CUR));
    copy_ubuf_to_gm(ctx.idxGm + (static_cast<uint64_t>(ctx.pStart + st.written) * ctx.W << 2),
                    UbPtr<uint8_t>(ubCur), 0, 1,
                    static_cast<uint16_t>((curIdxK * ctx.W) >> 3), 0, 0);
    st.written = st.prefetched;
    if (st.written < ctx.myP) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_CUR));
        st.m3Free |= CUR_BIT;
        if ((st.m3Free & NXT_BIT) != 0u) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NXT));
            st.m3Free &= ~NXT_BIT;
        }
        uint32_t preK = ctx.myP - st.written;
        if (preK > ctx.kMaxIdx) {
            preK = ctx.kMaxIdx;
        }
        FillWindowsIdx(ubNxt, ubPat, ctx.W, ctx.S, ctx.pStart + st.written, preK);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NXT));
        st.prefetched = st.written + preK;
    }
    st.slot = Slot ^ 1u;
}

static __aicore__ __attribute__((always_inline)) inline void FlushRingQ2IdxIfReady(
    const SwgRingQ2Ctx& ctx, uint32_t k, SwgRingQ2IdxState& st)
{
    constexpr uint32_t UB_PAT  = 164096u;
    constexpr uint32_t UB_IDX0 = 172544u;
    constexpr uint32_t UB_IDX1 = 183040u;

    if (st.written >= ctx.myP || k != st.written) {
        return;
    }
    if (st.slot == 0u) {
        FlushRingQ2IdxSlot<0u>(ctx, UB_PAT, UB_IDX0, UB_IDX1, st);
    } else {
        FlushRingQ2IdxSlot<1u>(ctx, UB_PAT, UB_IDX1, UB_IDX0, st);
    }
}

static __aicore__ __attribute__((always_inline)) inline SwgRingQ2IdxState InitRingQ2StreamIdx(
    const SwgRingQ2Ctx& ctx)
{
    constexpr uint32_t UB_PAT  = 164096u;
    constexpr uint32_t UB_IDX0 = 172544u;
    constexpr uint32_t UB_IDX1 = 183040u;

    BuildArangeI32(UB_PAT, 0u, 1u, ctx.W);
    uint32_t firstIdxK = (ctx.myP > ctx.kMaxIdx) ? ctx.kMaxIdx : ctx.myP;
    FillWindowsIdx(UB_IDX0, UB_PAT, ctx.W, ctx.S, ctx.pStart, firstIdxK);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm(ctx.idxGm + (static_cast<uint64_t>(ctx.pStart) * ctx.W << 2),
                    UbPtr<uint8_t>(UB_IDX0), 0, 1,
                    static_cast<uint16_t>((firstIdxK * ctx.W) >> 3), 0, 0);

    SwgRingQ2IdxState st = {firstIdxK, firstIdxK, 1u, 0u};
    if (st.written < ctx.myP) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        st.m3Free |= 1u;
        uint32_t preK = ctx.myP - st.written;
        if (preK > ctx.kMaxIdx) {
            preK = ctx.kMaxIdx;
        }
        FillWindowsIdx(UB_IDX1, UB_PAT, ctx.W, ctx.S, ctx.pStart + st.written, preK);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        st.prefetched = st.written + preK;
    }
    return st;
}

static __aicore__ __attribute__((always_inline)) inline bool RingQ2StreamPhase01(
    SwgRingQ2Ctx& ctx, uint32_t base, SwgRingQ2IdxState& st)
{
    uint32_t s1 = ctx.strideBytes;
    uint32_t s4 = ctx.winBytes << 1;

    FlushRingQ2IdxIfReady(ctx, base, st);
    if (base == 0u) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(0u), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 4u < ctx.totalChunks) {
        if (base >= 5u) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        }
        copy_gm_to_ubuf(UbPtr<uint8_t>(s4),
                        ctx.xBase + static_cast<uint64_t>(base + 4u) * ctx.strideBytes,
                        0, 1, ctx.sBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
    }
    if (base + 1u >= ctx.myP) {
        return false;
    }

    FlushRingQ2IdxIfReady(ctx, base + 1u, st);
    if (base + 3u < ctx.totalChunks) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s1), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 5u < ctx.totalChunks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    return base + 2u < ctx.myP;
}

static __aicore__ __attribute__((always_inline)) inline bool RingQ2StreamPhase23(
    SwgRingQ2Ctx& ctx, uint32_t base, SwgRingQ2IdxState& st)
{
    uint32_t s2 = ctx.winBytes;
    uint32_t s3 = ctx.winBytes + ctx.strideBytes;

    FlushRingQ2IdxIfReady(ctx, base + 2u, st);
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s2), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 5u < ctx.totalChunks) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        __gm__ uint8_t* xNxt = ctx.xBase + static_cast<uint64_t>(base + 5u) * ctx.strideBytes;
        LoadRingQ2PairOrSingle<EVENT_ID1, EVENT_ID0>(0u, xNxt, base + 6u < ctx.totalChunks, ctx.wBlk, ctx.sBlk);
    }
    if (base + 3u >= ctx.myP) {
        return false;
    }

    FlushRingQ2IdxIfReady(ctx, base + 3u, st);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s3), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 7u < ctx.totalChunks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    }
    return base + 4u < ctx.myP;
}

static __aicore__ __attribute__((always_inline)) inline void RingQ2StreamPhase4(
    SwgRingQ2Ctx& ctx, uint32_t base, SwgRingQ2IdxState& st)
{
    uint32_t s2 = ctx.winBytes;
    uint32_t s4 = ctx.winBytes << 1;

    FlushRingQ2IdxIfReady(ctx, base + 4u, st);
    if (base + 6u < ctx.totalChunks) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s4), 0, 1, ctx.sBlk, 0, 0);
    copy_ubuf_to_gm(ctx.dstOut + ctx.strideBytes, UbPtr<uint8_t>(0u), 0, 1, ctx.sBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 9u < ctx.totalChunks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    }
    if (base + 7u < ctx.totalChunks) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        __gm__ uint8_t* xNxt = ctx.xBase + static_cast<uint64_t>(base + 7u) * ctx.strideBytes;
        LoadRingQ2PairOrSingle<EVENT_ID3, EVENT_ID2>(s2, xNxt, base + 8u < ctx.totalChunks, ctx.wBlk, ctx.sBlk);
    }
}

static __aicore__ __attribute__((always_inline)) inline SwgRingQ2Ctx InitRingQ2Ctx(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    const SwgCoreRange& range, uint32_t W, uint32_t S, uint32_t C, uint32_t idxCap)
{
    SwgRingQ2Ctx ctx;
    ctx.pStart = range.start;
    ctx.myP = range.count;
    ctx.W = W;
    ctx.S = S;
    ctx.strideBytes = S * (C << 2);
    ctx.winBytes = ctx.strideBytes << 1;
    ctx.sBlk = static_cast<uint16_t>(ctx.strideBytes >> 5);
    ctx.wBlk = static_cast<uint16_t>(ctx.winBytes >> 5);
    ctx.totalChunks = ctx.myP + 1u;
    ctx.kMaxIdx = (idxCap > 0u) ? ((idxCap / W > 0u) ? (idxCap / W) : 1u) : 0u;
    ctx.xBase = const_cast<__gm__ uint8_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(x) + static_cast<uint64_t>(ctx.pStart) * ctx.strideBytes);
    ctx.dstOut = reinterpret_cast<__gm__ uint8_t*>(out) + static_cast<uint64_t>(ctx.pStart) * ctx.winBytes;
    ctx.idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    return ctx;
}

static __aicore__ __attribute__((always_inline)) inline void RunD1RingQ2Stream(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    (void)P;
    SwgCoreRange range;
    if (!PrepareCoreWindowJob(x, out, index, pBase, pRem, cacheMode, range)) {
        return;
    }
    SwgRingQ2Ctx ctx = InitRingQ2Ctx(x, out, index, range, W, S, C, 2560u);
    copy_gm_to_ubuf(UbPtr<uint8_t>(0u), ctx.xBase, 0, 1, ctx.wBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    if (ctx.totalChunks >= 3u) {
        LoadRingQ2PairOrSingle<EVENT_ID3, EVENT_ID2>(
            ctx.winBytes, ctx.xBase + ctx.winBytes, ctx.totalChunks >= 4u, ctx.wBlk, ctx.sBlk);
    }

    SwgRingQ2IdxState st = InitRingQ2StreamIdx(ctx);
    for (uint32_t base = 0u; base < ctx.myP; base += 5u) {
        if (!RingQ2StreamPhase01(ctx, base, st)) { break; }
        if (!RingQ2StreamPhase23(ctx, base, st)) { break; }
        RingQ2StreamPhase4(ctx, base, st);
    }
    if ((st.m3Free & 1u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); }
    if ((st.m3Free & 2u) != 0u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7); }
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline bool RingQ2SixPhase0(
    SwgRingQ2Ctx& ctx, uint32_t base)
{
    uint32_t s1 = ctx.strideBytes;
    uint32_t s4 = ctx.winBytes << 1;
    uint32_t s5 = s4 + ctx.strideBytes;

    if (base == 0u) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(0u), 0, 1, ctx.sBlk, 0, 0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(ctx.dstOut + ctx.strideBytes, UbPtr<uint8_t>(s1), 0, 1, ctx.sBlk, 0, 0);
        ctx.dstOut += ctx.winBytes;
        if (ctx.totalChunks >= 6u) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            copy_gm_to_ubuf(UbPtr<uint8_t>(s5), ctx.xBase + s5, 0, 1, ctx.sBlk, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
        }
        return base + 1u < ctx.myP;
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(0u), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 4u < ctx.totalChunks) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        __gm__ uint8_t* xNxt = ctx.xBase + static_cast<uint64_t>(base + 4u) * ctx.strideBytes;
        LoadRingQ2PairOrSingle<EVENT_ID5, EVENT_ID4>(s4, xNxt, base + 5u < ctx.totalChunks, ctx.wBlk, ctx.sBlk);
    }
    return base + 1u < ctx.myP;
}

static __aicore__ __attribute__((always_inline)) inline bool RingQ2SixPhase12(
    SwgRingQ2Ctx& ctx, uint32_t base)
{
    uint32_t s1 = ctx.strideBytes;
    uint32_t s2 = ctx.winBytes;

    if (base + 3u < ctx.totalChunks) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s1), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 6u < ctx.totalChunks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    if (base + 2u >= ctx.myP) {
        return false;
    }

    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s2), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 6u < ctx.totalChunks) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        __gm__ uint8_t* xNxt = ctx.xBase + static_cast<uint64_t>(base + 6u) * ctx.strideBytes;
        LoadRingQ2PairOrSingle<EVENT_ID1, EVENT_ID0>(0u, xNxt, base + 7u < ctx.totalChunks, ctx.wBlk, ctx.sBlk);
    }
    return base + 3u < ctx.myP;
}

static __aicore__ __attribute__((always_inline)) inline bool RingQ2SixPhase34(
    SwgRingQ2Ctx& ctx, uint32_t base)
{
    uint32_t s2 = ctx.winBytes;
    uint32_t s3 = ctx.winBytes + ctx.strideBytes;
    uint32_t s4 = ctx.winBytes << 1;

    if (base == 0u || base + 5u >= ctx.totalChunks) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s3), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 8u < ctx.totalChunks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    }
    if (base + 4u >= ctx.myP) {
        return false;
    }

    if (base == 0u) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s4), 0, 1, ctx.wBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 8u < ctx.totalChunks) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        __gm__ uint8_t* xNxt = ctx.xBase + static_cast<uint64_t>(base + 8u) * ctx.strideBytes;
        LoadRingQ2PairOrSingle<EVENT_ID3, EVENT_ID2>(s2, xNxt, base + 9u < ctx.totalChunks, ctx.wBlk, ctx.sBlk);
    }
    return base + 5u < ctx.myP;
}

static __aicore__ __attribute__((always_inline)) inline void RingQ2SixPhase5(
    SwgRingQ2Ctx& ctx, uint32_t base)
{
    uint32_t s5 = (ctx.winBytes << 1) + ctx.strideBytes;
    if (base + 7u < ctx.totalChunks) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
    copy_ubuf_to_gm(ctx.dstOut, UbPtr<uint8_t>(s5), 0, 1, ctx.sBlk, 0, 0);
    copy_ubuf_to_gm(ctx.dstOut + ctx.strideBytes, UbPtr<uint8_t>(0u), 0, 1, ctx.sBlk, 0, 0);
    ctx.dstOut += ctx.winBytes;
    if (base + 10u < ctx.totalChunks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    }
}

static __aicore__ __attribute__((always_inline)) inline void PrimeRingQ2SixSlot(const SwgRingQ2Ctx& ctx)
{
    uint32_t s1 = ctx.strideBytes;
    uint32_t s2 = ctx.winBytes;
    uint32_t s4 = ctx.winBytes << 1;
    uint32_t s5 = s4 + ctx.strideBytes;
    uint32_t ubPat6 = (s5 + 255u) & ~255u;
    uint32_t ubIdx6 = ((ubPat6 + (ctx.W << 2) + 255u) & ~255u) + 256u;

    copy_gm_to_ubuf(UbPtr<uint8_t>(0u), ctx.xBase, 0, 1, ctx.sBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_ubuf(UbPtr<uint8_t>(s1), ctx.xBase + s1, 0, 1, ctx.sBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    if (ctx.totalChunks >= 3u) {
        LoadRingQ2PairOrSingle<EVENT_ID3, EVENT_ID2>(s2, ctx.xBase + s2, ctx.totalChunks >= 4u, ctx.wBlk, ctx.sBlk);
    }
    if (ctx.totalChunks >= 5u) {
        copy_gm_to_ubuf(UbPtr<uint8_t>(s4), ctx.xBase + s4, 0, 1, ctx.sBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
    }

    BuildArangeI32(ubPat6, 0u, 1u, ctx.W);
    FillWindowsIdx(ubIdx6, ubPat6, ctx.W, ctx.S, ctx.pStart, ctx.myP);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    copy_ubuf_to_gm(ctx.idxGm + (static_cast<uint64_t>(ctx.pStart) * ctx.W << 2),
                    UbPtr<uint8_t>(ubIdx6), 0, 1, static_cast<uint16_t>((ctx.myP * ctx.W) >> 3), 0, 0);
    if (ctx.totalChunks >= 6u) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunD1RingQ2(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t C, uint32_t pBase, uint32_t pRem, uint32_t cacheMode)
{
    (void)P;
    SwgCoreRange range;
    if (!PrepareCoreWindowJob(x, out, index, pBase, pRem, cacheMode, range)) {
        return;
    }
    SwgRingQ2Ctx ctx = InitRingQ2Ctx(x, out, index, range, W, S, C, 0u);
    PrimeRingQ2SixSlot(ctx);
    for (uint32_t base = 0u; base < ctx.myP; base += 6u) {
        if (!RingQ2SixPhase0(ctx, base)) { break; }
        if (!RingQ2SixPhase12(ctx, base)) { break; }
        if (!RingQ2SixPhase34(ctx, base)) { break; }
        RingQ2SixPhase5(ctx, base);
    }
}

#endif

}  // namespace sliding_v2

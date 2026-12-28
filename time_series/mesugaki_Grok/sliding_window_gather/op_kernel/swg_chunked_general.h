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

#include "swg_ub_vgather.h"

namespace sliding_v2 {

#if !defined(__DAV_C220_CUBE__)

struct SwgChunkTaskMeta {
    uint32_t pts;
    uint64_t base;
    uint64_t outPt;
};

struct SwgChunkGenCtx {
    __gm__ const uint8_t* xGm;
    __gm__ uint8_t* outGm;
    __gm__ uint8_t* idxGm;
    uint64_t rowBytes;
    uint32_t rowBytes32;
    uint32_t gapBytes;
    uint32_t W;
    uint32_t S;
    uint32_t D;
    uint32_t C;
    uint32_t chunkPts;
    uint32_t pieces;
    uint32_t myTasks;
    uint32_t startWin;
    uint32_t startPc;
    uint16_t cBlk;
    uint16_t gapBlk;
    bool directNoGather;
    bool useContigSpan;
    bool fastStrided2D;
};

static __aicore__ __attribute__((always_inline)) inline SwgChunkTaskMeta CalcChunkTaskMeta(
    const SwgChunkGenCtx& ctx, uint32_t win, uint32_t pc)
{
    uint32_t first = pc * ctx.chunkPts;
    uint32_t pts = ctx.W - first;
    if (pts > ctx.chunkPts) {
        pts = ctx.chunkPts;
    }
    SwgChunkTaskMeta meta;
    meta.pts = pts;
    meta.base = static_cast<uint64_t>(win) * static_cast<uint64_t>(ctx.S) +
                static_cast<uint64_t>(first) * static_cast<uint64_t>(ctx.D);
    meta.outPt = static_cast<uint64_t>(win) * static_cast<uint64_t>(ctx.W) + first;
    return meta;
}

static __aicore__ __attribute__((always_inline)) inline void AdvanceChunkTask(
    uint32_t curWin, uint32_t curPc, uint32_t pieces, uint32_t& nxtWin, uint32_t& nxtPc)
{
    nxtWin = curWin;
    nxtPc = curPc + 1u;
    if (nxtPc == pieces) {
        nxtPc = 0u;
        ++nxtWin;
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadDirectChunk(
    const SwgChunkGenCtx& ctx, uint32_t dstUb, uint64_t base, uint32_t pts)
{
    __gm__ uint8_t* src = const_cast<__gm__ uint8_t*>(ctx.xGm + base * ctx.rowBytes);
    if (ctx.D == 1u) {
        LoadContigB32(UbPtr<uint8_t>(dstUb), src, pts * ctx.rowBytes32);
    } else if (ctx.fastStrided2D) {
        copy_gm_to_ubuf(UbPtr<uint8_t>(dstUb), src, 0, static_cast<uint16_t>(pts), ctx.cBlk, ctx.gapBlk, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbPtr<uint8_t>(dstUb), src, 0,
                                  static_cast<uint16_t>(pts), ctx.rowBytes32, 0, 0, ctx.gapBytes, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadGatherChunk(
    const SwgChunkGenCtx& ctx, uint32_t dstUb, uint64_t base, uint32_t pts)
{
    __gm__ uint8_t* src = const_cast<__gm__ uint8_t*>(ctx.xGm + base * ctx.rowBytes);
    if (ctx.useContigSpan) {
        LoadContigB32(UbPtr<uint8_t>(dstUb), src, ((pts - 1u) * ctx.D + 1u) * ctx.rowBytes32);
    } else {
        copy_gm_to_ubuf_align_b32(UbPtr<uint8_t>(dstUb), src, 0,
                                  static_cast<uint16_t>(pts), ctx.rowBytes32, 0, 0, ctx.gapBytes, 0);
    }
}

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void StepChunkDirectSlot(
    const SwgChunkGenCtx& ctx, uint32_t t, const SwgChunkTaskMeta& cur,
    uint32_t nxtWin, uint32_t nxtPc, uint32_t& busy)
{
    constexpr uint32_t UB_X0    = 0u;
    constexpr uint32_t UB_X1    = 65536u;
    constexpr uint32_t UB_PAT   = 131840u;
    constexpr uint32_t UB_IDX0  = 148480u;
    constexpr uint32_t UB_IDX1  = 164864u;
    constexpr uint32_t CUR_BIT  = (Slot == 0u) ? 1u : 2u;
    constexpr uint32_t NXT_BIT  = (Slot == 0u) ? 2u : 1u;
    constexpr uint32_t CUR_X    = (Slot == 0u) ? UB_X0 : UB_X1;
    constexpr uint32_t NXT_X    = (Slot == 0u) ? UB_X1 : UB_X0;
    constexpr uint32_t CUR_IDX  = (Slot == 0u) ? UB_IDX0 : UB_IDX1;
    constexpr event_t EV_X_CUR  = (Slot == 0u) ? EVENT_ID0 : EVENT_ID1;
    constexpr event_t EV_X_NXT  = (Slot == 0u) ? EVENT_ID1 : EVENT_ID0;
    constexpr event_t EV_IDX    = (Slot == 0u) ? EVENT_ID2 : EVENT_ID3;

    if (t + 1u < ctx.myTasks) {
        SwgChunkTaskMeta nxt = CalcChunkTaskMeta(ctx, nxtWin, nxtPc);
        if ((busy & NXT_BIT) != 0u) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EV_X_NXT));
        }
        LoadDirectChunk(ctx, NXT_X, nxt.base, nxt.pts);
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EV_X_NXT));
    }
    if ((busy & CUR_BIT) != 0u) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_IDX));
        busy &= ~CUR_BIT;
    }

    set_vector_mask(0ULL, ~0ULL);
    VaddsI32Full(UbPtr<int32_t>(CUR_IDX), UbPtr<int32_t>(UB_PAT), static_cast<int32_t>(cur.base), cur.pts);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_IDX));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_IDX));
    StoreContigB32(ctx.idxGm + (cur.outPt << 2), UbPtr<uint8_t>(CUR_IDX), cur.pts << 2);
    if (t + 2u < ctx.myTasks) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_IDX));
        busy |= CUR_BIT;
    }

    wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EV_X_CUR));
    StoreContigB32(ctx.outGm + cur.outPt * ctx.rowBytes, UbPtr<uint8_t>(CUR_X), cur.pts * ctx.rowBytes32);
    if (t + 2u < ctx.myTasks) {
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EV_X_CUR));
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunChunkedDirect(const SwgChunkGenCtx& ctx)
{
    constexpr uint32_t UB_X0  = 0u;
    constexpr uint32_t UB_PAT = 131840u;

    SwgChunkTaskMeta m0 = CalcChunkTaskMeta(ctx, ctx.startWin, ctx.startPc);
    LoadDirectChunk(ctx, UB_X0, m0.base, m0.pts);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    uint32_t patMax = (ctx.myTasks == 1u) ? m0.pts : ctx.chunkPts;
    BuildArangeI32(UB_PAT, 0u, ctx.D, Align64(patMax));

    uint32_t slot = 0u;
    uint32_t busy = 0u;
    uint32_t curWin = ctx.startWin;
    uint32_t curPc = ctx.startPc;
    for (uint32_t t = 0u; t < ctx.myTasks; ++t) {
        SwgChunkTaskMeta cur = CalcChunkTaskMeta(ctx, curWin, curPc);
        uint32_t nxtWin = 0u;
        uint32_t nxtPc = 0u;
        AdvanceChunkTask(curWin, curPc, ctx.pieces, nxtWin, nxtPc);
        if (slot == 0u) {
            StepChunkDirectSlot<0u>(ctx, t, cur, nxtWin, nxtPc, busy);
        } else {
            StepChunkDirectSlot<1u>(ctx, t, cur, nxtWin, nxtPc, busy);
        }
        curWin = nxtWin;
        curPc = nxtPc;
        slot ^= 1u;
    }
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void BuildChunkedGatherMap(
    const SwgChunkGenCtx& ctx, uint32_t maxPts, uint32_t rowStepElems, float invC)
{
    uint32_t maxOut = maxPts * ctx.C;
    uint32_t padOut = Align64(maxOut);
    uint8_t repsOut = static_cast<uint8_t>(padOut >> 6);

    BuildArangeI32(SwgVgatherUb::PAT, 0u, ctx.D, Align64(maxPts));
    if (ctx.C == 1u) {
        BuildArangeI32(SwgVgatherUb::MAP, 0u, rowStepElems << 2, padOut);
        ZeroTailU32(SwgVgatherUb::MAP, maxOut, padOut);
        return;
    }
    BuildArangeI32(SwgVgatherUb::TMP, 0u, 1u, padOut);
    set_vector_mask(0ULL, ~0ULL);
    vconv_s322f32r(UbPtr<float>(SwgVgatherUb::IDX0), UbPtr<int32_t>(SwgVgatherUb::TMP), repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ComputeFloatDivModFromF32(SwgVgatherUb::IDX0, SwgVgatherUb::IDX1, SwgVgatherUb::OUT0, SwgVgatherUb::MAP,
                              ctx.C, invC, repsOut);
    vmuls(UbPtr<float>(SwgVgatherUb::IDX1), UbPtr<float>(SwgVgatherUb::IDX1),
          U32ToF32(rowStepElems), repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbPtr<float>(SwgVgatherUb::IDX1), UbPtr<float>(SwgVgatherUb::IDX1),
         UbPtr<float>(SwgVgatherUb::IDX0), repsOut, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(UbPtr<int32_t>(SwgVgatherUb::TMP), UbPtr<float>(SwgVgatherUb::IDX1), repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshl(UbPtr<uint32_t>(SwgVgatherUb::MAP), UbPtr<uint32_t>(SwgVgatherUb::TMP), 2u, repsOut, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ZeroTailU32(SwgVgatherUb::MAP, maxOut, padOut);
}

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void PrefetchChunkGatherX(
    const SwgChunkGenCtx& ctx, uint32_t nxtWin, uint32_t nxtPc, uint32_t& xBusy)
{
    constexpr uint32_t NXT_BIT = (Slot == 0u) ? 2u : 1u;
    constexpr uint32_t NXT_UB  = (Slot == 0u) ? SwgVgatherUb::X1 : SwgVgatherUb::X0;
    constexpr event_t EV_NXT   = (Slot == 0u) ? EVENT_ID1 : EVENT_ID0;

    SwgChunkTaskMeta nxt = CalcChunkTaskMeta(ctx, nxtWin, nxtPc);
    if ((xBusy & NXT_BIT) != 0u) {
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_NXT));
        xBusy &= ~NXT_BIT;
    }
    LoadGatherChunk(ctx, NXT_UB, nxt.base, nxt.pts);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_NXT));
}

static __aicore__ __attribute__((always_inline)) inline void RunChunkedGather(
    const SwgChunkGenCtx& ctx, float invC)
{
    uint32_t pitchElems = Align32(ctx.rowBytes32) >> 2;
    uint32_t rowStepElems = ctx.useContigSpan ? (ctx.D * ctx.C) : pitchElems;

    SwgChunkTaskMeta m0 = CalcChunkTaskMeta(ctx, ctx.startWin, ctx.startPc);
    LoadGatherChunk(ctx, SwgVgatherUb::X0, m0.base, m0.pts);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t maxPts = (ctx.myTasks == 1u) ? m0.pts : ctx.chunkPts;
    BuildChunkedGatherMap(ctx, maxPts, rowStepElems, invC);

    uint32_t slot = 0u;
    uint32_t xBusy = 0u;
    uint32_t outBusy = 0u;
    uint32_t curWin = ctx.startWin;
    uint32_t curPc = ctx.startPc;
    for (uint32_t t = 0u; t < ctx.myTasks; ++t) {
        SwgChunkTaskMeta cur = CalcChunkTaskMeta(ctx, curWin, curPc);
        uint32_t curOut = cur.pts * ctx.C;
        uint8_t curRepsOut = static_cast<uint8_t>((curOut + 63u) >> 6);
        uint32_t nxtWin = 0u;
        uint32_t nxtPc = 0u;
        AdvanceChunkTask(curWin, curPc, ctx.pieces, nxtWin, nxtPc);

        if (t + 1u < ctx.myTasks) {
            if (slot == 0u) {
                PrefetchChunkGatherX<0u>(ctx, nxtWin, nxtPc, xBusy);
            } else {
                PrefetchChunkGatherX<1u>(ctx, nxtWin, nxtPc, xBusy);
            }
        }
        __gm__ uint8_t* idxDst = ctx.idxGm + (cur.outPt << 2);
        __gm__ uint8_t* outDst = ctx.outGm + cur.outPt * ctx.rowBytes;
        if (slot == 0u) {
            EmitVgatherSlot<0u>(idxDst, outDst, static_cast<int32_t>(cur.base), cur.pts, curOut,
                                curRepsOut, t + 2u < ctx.myTasks, xBusy, outBusy);
        } else {
            EmitVgatherSlot<1u>(idxDst, outDst, static_cast<int32_t>(cur.base), cur.pts, curOut,
                                curRepsOut, t + 2u < ctx.myTasks, xBusy, outBusy);
        }
        curWin = nxtWin;
        curPc = nxtPc;
        slot ^= 1u;
    }
    DrainVgatherBusyFlags(xBusy, outBusy);
}

static __aicore__ __attribute__((always_inline)) inline void RunChunkedGeneral(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint64_t packWS, uint64_t packDC,
    uint32_t P, uint32_t chunkPts, uint32_t pieces, uint32_t tBase, uint32_t tRem, float invC)
{
    set_mask_norm();
    (void)P;
    SwgCoreRange range = ComputeCorePartition(tBase, tRem);
    if (range.count == 0u) {
        return;
    }
    uint32_t modeFlags = static_cast<uint32_t>(packDC >> 32);
    ApplyL2CacheHint(x, out, index, (modeFlags >> 2) & 3u);

    SwgChunkGenCtx ctx;
    ctx.W = static_cast<uint32_t>(packWS & 0xFFFFFFFFULL);
    ctx.S = static_cast<uint32_t>(packWS >> 32);
    ctx.D = static_cast<uint32_t>(packDC & 0xFFFFULL);
    ctx.C = static_cast<uint32_t>((packDC >> 16) & 0xFFFFULL);
    ctx.xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    ctx.outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    ctx.idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    ctx.rowBytes = static_cast<uint64_t>(ctx.C) << 2;
    ctx.rowBytes32 = ctx.C << 2;
    ctx.gapBytes = (ctx.D - 1u) * ctx.rowBytes32;
    ctx.chunkPts = chunkPts;
    ctx.pieces = pieces;
    ctx.myTasks = range.count;
    ctx.startWin = range.start / pieces;
    ctx.startPc = range.start - ctx.startWin * pieces;
    ctx.directNoGather = ((modeFlags & 1u) != 0u);
    ctx.useContigSpan = ((modeFlags & 2u) != 0u);
    bool xAligned32 = ((reinterpret_cast<uint64_t>(ctx.xGm) & 31ULL) == 0ULL);
    ctx.fastStrided2D = (ctx.D > 1u) && ((ctx.C & 7u) == 0u) && xAligned32 && ((ctx.gapBytes >> 5) <= 65535u);
    ctx.cBlk = static_cast<uint16_t>(ctx.C >> 3);
    ctx.gapBlk = static_cast<uint16_t>(ctx.gapBytes >> 5);

    if (ctx.directNoGather) {
        RunChunkedDirect(ctx);
        return;
    }
    RunChunkedGather(ctx, invC);
}

#endif

}  // namespace sliding_v2

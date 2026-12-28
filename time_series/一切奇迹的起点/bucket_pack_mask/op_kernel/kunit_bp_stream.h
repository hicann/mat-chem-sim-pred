/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_STREAM_H
#define QIJI_BP_KUNIT_STREAM_H

#include "kunit_bp_types.h"

namespace qiji_bp_dev {

struct BpStreamCtx {
    int64_t cid;
    int64_t ncr;
    int64_t bsz;
    int64_t cap;
    int64_t stride;
    int64_t waves;
    int64_t tOff;
    int64_t tCnt;
    int64_t mOff;
    int64_t mCnt;
    uintptr_t umA;
    int64_t umC;
    uintptr_t uoA;
    uintptr_t uiA;
    uintptr_t ucA;
    bool ownsInv;
};

struct BpStreamRing52K {
    static constexpr int64_t kTile = 53248LL;
    static constexpr uint16_t kTileBlk = static_cast<uint16_t>(kTile >> 5);

#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((always_inline)) static bool InitCtx(
        BpStreamCtx& ctx, uint64_t bcPack, uint64_t totalB, int64_t workers)
    {
        const int64_t ncr = BpGetWorkerCount(workers);
        const int64_t cid = BpGetWorkerId();
        if (ncr <= 0 || cid >= ncr) {
            return false;
        }
        ctx.cid = cid;
        ctx.ncr = ncr;
        ctx.bsz = static_cast<int64_t>(bcPack & 0xFFFFULL);
        ctx.cap = static_cast<int64_t>((bcPack >> 16) & 0xFFFFFFULL);
        ctx.stride = ncr * kTile;
        if (ctx.stride <= 0) {
            return false;
        }
        const int64_t tot = static_cast<int64_t>(totalB);
        ctx.waves = tot / ctx.stride;
        const int64_t bulk = ctx.waves * ctx.stride;
        const int64_t remB = tot - bulk;
        const int64_t tStep = (((remB + ncr - 1) / ncr) + 31) & ~31LL;
        ctx.tOff = bulk + cid * tStep;
        const int64_t tLim = (ctx.tOff + tStep > tot) ? tot : (ctx.tOff + tStep);
        ctx.tCnt = (ctx.tOff < tLim) ? (tLim - ctx.tOff) : 0;

        const int64_t mStep = (((ctx.cap + ncr - 1) / ncr) + 1023) & ~1023LL;
        ctx.mOff = cid * mStep;
        const int64_t mLim = (ctx.mOff + mStep > ctx.cap) ? ctx.cap : (ctx.mOff + mStep);
        ctx.mCnt = (ctx.mOff < mLim) ? (mLim - ctx.mOff) : 0;

        const bool tinyB = (ctx.bsz <= 256);
        ctx.umA = 159744u;
        ctx.umC = tinyB ? 32768LL : 3840LL;
        ctx.uoA = tinyB ? 192512u : 163584u;
        ctx.uiA = tinyB ? 194048u : 179968u;
        ctx.ucA = tinyB ? 195584u : 196352u;
        ctx.ownsInv = (cid == ncr - 1);
        return true;
    }

    __aicore__ __attribute__((always_inline)) static void EmitMask(
        __gm__ uint8_t* __restrict__ mskGm, int64_t start, int64_t count,
        uintptr_t ubOff, int64_t maxBuf)
    {
        if (count <= 0) {
            return;
        }
        __ubuf__ uint32_t* um = reinterpret_cast<__ubuf__ uint32_t*>(ubOff);
        const int64_t capB = (maxBuf > 65024LL) ? 65024LL : (maxBuf & ~255LL);
        const int64_t chunk = (count < capB) ? count : capB;
        uint32_t ones = 0x01010101u;
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(um, ones, static_cast<uint8_t>((chunk + 255) >> 8), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        int64_t done = 0;
        while (done < count) {
            const int64_t seg = (count - done < chunk) ? (count - done) : chunk;
            const int64_t b32 = seg >> 5;
            const int64_t rem = seg & 31;
            if (b32 > 0) {
                copy_ubuf_to_gm(mskGm + start + done, reinterpret_cast<__ubuf__ uint8_t*>(um),
                                0, 1, static_cast<uint16_t>(b32), 0, 0);
            }
            if (rem > 0) {
                copy_ubuf_to_gm_align_b8(mskGm + start + done + (b32 << 5),
                                         reinterpret_cast<__ubuf__ uint8_t*>(um),
                                         0, 1, static_cast<uint32_t>(rem), 0, 0, 0, 0);
            }
            done += chunk;
        }
    }

    __aicore__ __attribute__((always_inline)) static void EmitInvCap(
        __gm__ int32_t* __restrict__ invGm, __gm__ int32_t* __restrict__ capGm,
        const BpStreamCtx& ctx)
    {
        __ubuf__ int32_t* uo = reinterpret_cast<__ubuf__ int32_t*>(ctx.uoA);
        __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(ctx.uiA);
        __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(ctx.ucA);
        uc[0] = static_cast<int32_t>(ctx.cap);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        int32_t prev = uo[0];
        int64_t i = 0;
        while (i < ctx.bsz) {
            const int32_t nxt = uo[i + 1];
            ui[i] = (nxt > prev) ? prev : -1;
            prev = nxt;
            ++i;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm_align_b32(invGm, ui, 0, 1, static_cast<uint32_t>(ctx.bsz * 4), 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(capGm, uc, 0, 1, 4, 0, 0, 0, 0);
    }

    __aicore__ __attribute__((always_inline)) static void RunShortWaves(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        const BpStreamCtx& ctx)
    {
        __ubuf__ uint8_t* r0 = reinterpret_cast<__ubuf__ uint8_t*>(0);
        EmitMask(mskGm, ctx.mOff, ctx.mCnt, ctx.umA, ctx.umC);
        int64_t w = 0;
        while (w < ctx.waves) {
            const int64_t off = w * ctx.stride + ctx.cid * kTile;
            copy_gm_to_ubuf(r0, const_cast<__gm__ uint8_t*>(srcGm + off), 0, 1, kTileBlk, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(dstGm + off, r0, 0, 1, kTileBlk, 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            ++w;
        }
        if (ctx.tCnt > 0) {
            const uint16_t tb = static_cast<uint16_t>(ctx.tCnt >> 5);
            copy_gm_to_ubuf(r0, const_cast<__gm__ uint8_t*>(srcGm + ctx.tOff), 0, 1, tb, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(dstGm + ctx.tOff, r0, 0, 1, tb, 0, 0);
        }
        if (ctx.ownsInv) {
            EmitInvCap(invGm, capGm, ctx);
        }
    }

    __aicore__ __attribute__((always_inline)) static void RingStage(
        __ubuf__ uint8_t* loadBuf, __gm__ const uint8_t* srcPtr, int32_t loadEv,
        __ubuf__ uint8_t* storeBuf, __gm__ uint8_t* dstPtr, int32_t storeEv)
    {
        wait_flag(PIPE_MTE3, PIPE_MTE2, loadEv);
        copy_gm_to_ubuf(loadBuf, const_cast<__gm__ uint8_t*>(srcPtr), 0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, loadEv);
        wait_flag(PIPE_MTE2, PIPE_MTE3, storeEv);
        copy_ubuf_to_gm(dstPtr, storeBuf, 0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, storeEv);
    }

    __aicore__ __attribute__((always_inline)) static void FinishTailWithSlot(
        __ubuf__ uint8_t* slotBuf, int32_t slotEv,
        __ubuf__ uint8_t* flushBuf, __gm__ uint8_t* flushDst, int32_t flushEv,
        __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm, const BpStreamCtx& ctx)
    {
        if (ctx.tCnt > 0) {
            const uint16_t tb = static_cast<uint16_t>(ctx.tCnt >> 5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, slotEv);
            copy_gm_to_ubuf(slotBuf, const_cast<__gm__ uint8_t*>(srcGm + ctx.tOff), 0, 1, tb, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, slotEv);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, flushEv);
        copy_ubuf_to_gm(flushDst, flushBuf, 0, 1, kTileBlk, 0, 0);
        if (ctx.tCnt > 0) {
            const uint16_t tb = static_cast<uint16_t>(ctx.tCnt >> 5);
            wait_flag(PIPE_MTE2, PIPE_MTE3, slotEv);
            copy_ubuf_to_gm(dstGm + ctx.tOff, slotBuf, 0, 1, tb, 0, 0);
        } else {
            wait_flag(PIPE_MTE3, PIPE_MTE2, slotEv);
        }
    }

    __aicore__ __attribute__((always_inline)) static void DrainRing(
        __gm__ const uint8_t* __restrict__ srcGm, __gm__ uint8_t* __restrict__ dstGm,
        __ubuf__ uint8_t* r0, __ubuf__ uint8_t* r1, __ubuf__ uint8_t* r2,
        int64_t pos, int32_t remWaves, const BpStreamCtx& ctx)
    {
        if (remWaves == 0) {
            FinishTailWithSlot(r0, EVENT_ID0, r2, dstGm + pos, EVENT_ID2, srcGm, dstGm, ctx);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            return;
        }
        const int64_t n0 = pos + ctx.stride;
        if (remWaves == 1) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(r0, const_cast<__gm__ uint8_t*>(srcGm + n0), 0, 1, kTileBlk, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm(dstGm + pos, r2, 0, 1, kTileBlk, 0, 0);
            FinishTailWithSlot(r1, EVENT_ID1, r0, dstGm + n0, EVENT_ID0, srcGm, dstGm, ctx);
            return;
        }
        const int64_t n1 = pos + 2 * ctx.stride;
        RingStage(r0, srcGm + n0, EVENT_ID0, r2, dstGm + pos, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf(r1, const_cast<__gm__ uint8_t*>(srcGm + n1), 0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(dstGm + n0, r0, 0, 1, kTileBlk, 0, 0);
        FinishTailWithSlot(r2, EVENT_ID2, r1, dstGm + n1, EVENT_ID1, srcGm, dstGm, ctx);
    }

    __aicore__ __attribute__((always_inline)) static void RunLongWaves(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        const BpStreamCtx& ctx)
    {
        __ubuf__ uint8_t* r0 = reinterpret_cast<__ubuf__ uint8_t*>(0);
        __ubuf__ uint8_t* r1 = reinterpret_cast<__ubuf__ uint8_t*>(kTile);
        __ubuf__ uint8_t* r2 = reinterpret_cast<__ubuf__ uint8_t*>(2 * kTile);
        const int64_t base = ctx.cid * kTile;
        copy_gm_to_ubuf(r0, const_cast<__gm__ uint8_t*>(srcGm + base), 0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_gm_to_ubuf(r1, const_cast<__gm__ uint8_t*>(srcGm + base + ctx.stride),
                        0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        copy_gm_to_ubuf(r2, const_cast<__gm__ uint8_t*>(srcGm + base + 2 * ctx.stride),
                        0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

        EmitMask(mskGm, ctx.mOff, ctx.mCnt, ctx.umA, ctx.umC);
        if (ctx.ownsInv) {
            EmitInvCap(invGm, capGm, ctx);
        }

        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(dstGm + base, r0, 0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(dstGm + base + ctx.stride, r1, 0, 1, kTileBlk, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

        int64_t w = 2;
        int64_t pos = base + 2 * ctx.stride;
        while (w + 3 < ctx.waves) {
            const int64_t n0 = pos + ctx.stride;
            const int64_t n1 = pos + 2 * ctx.stride;
            const int64_t n2 = pos + 3 * ctx.stride;
            RingStage(r0, srcGm + n0, EVENT_ID0, r2, dstGm + pos, EVENT_ID2);
            RingStage(r1, srcGm + n1, EVENT_ID1, r0, dstGm + n0, EVENT_ID0);
            RingStage(r2, srcGm + n2, EVENT_ID2, r1, dstGm + n1, EVENT_ID1);
            pos = n2;
            w += 3;
        }
        DrainRing(srcGm, dstGm, r0, r1, r2, pos, static_cast<int32_t>(ctx.waves - 1 - w), ctx);
    }
#endif

    __aicore__ __attribute__((always_inline)) static void Run(
        __gm__ const uint8_t* __restrict__ srcGm,
        __gm__ const int32_t* __restrict__ offGm,
        __gm__ uint8_t* __restrict__ dstGm,
        __gm__ uint8_t* __restrict__ mskGm,
        __gm__ int32_t* __restrict__ invGm,
        __gm__ int32_t* __restrict__ capGm,
        uint64_t bcPack, uint64_t totalB, int64_t workers)
    {
#ifdef __DAV_C220_VEC__
        BpStreamCtx ctx = {};
        if (!InitCtx(ctx, bcPack, totalB, workers)) {
            return;
        }
        if (ctx.ownsInv) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(ctx.uoA),
                                      const_cast<__gm__ int32_t*>(offGm),
                                      0, 1, static_cast<uint32_t>((ctx.bsz + 1) * 4), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        }
        if (ctx.waves < 3) {
            RunShortWaves(srcGm, dstGm, mskGm, invGm, capGm, ctx);
        } else {
            RunLongWaves(srcGm, dstGm, mskGm, invGm, capGm, ctx);
        }
#else
        (void)srcGm;
        (void)offGm;
        (void)dstGm;
        (void)mskGm;
        (void)invGm;
        (void)capGm;
        (void)bcPack;
        (void)totalB;
        (void)workers;
#endif
    }
};

}

#endif

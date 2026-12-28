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

#include "qsc_multi_zws_cold.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

template <uint32_t StripW>
struct ZwsLayout {
    static constexpr uint32_t SLOT0 = 0x00000U;
    static constexpr uint32_t P1_IN0 = 0x00000U;
    static constexpr uint32_t P1_IN1 = 0x10000U;
    static constexpr uint32_t SLOT4 = 0x20000U;
    static constexpr uint32_t S4_ODD = 0x20100U;
    static constexpr uint32_t P1_ACC = 0x28100U;
    static constexpr uint32_t P1_TMP = 0x2A200U;
    static constexpr uint32_t P2_W0 = 0x18000U;
    static constexpr uint32_t P2_W1 = 0x20100U;
    static constexpr uint32_t P2_OUT0 = 0x28200U;
    static constexpr uint32_t P2_OUT1 = 0x2A300U;
    static constexpr uint32_t BM2 = 0x2C300U;
    static constexpr uint32_t BM2_1 = 0x2C700U;
    static constexpr uint32_t BT2 = 0x2CB00U;
    static constexpr uint32_t BT2_1 = 0x2CC00U;
    static constexpr uint32_t SAVED = 0x2FF00U;

    static constexpr uint32_t R1_TILE = (StripW == 512U) ? 32U : 64U;
    static constexpr uint32_t R2_TILE = (StripW == 512U) ? 16U : 32U;
    static constexpr uint16_t BURST_F32 = (StripW == 512U) ? 64U : 32U;
    static constexpr uint16_t BURST_I8 = (StripW == 512U) ? 16U : 8U;
    static constexpr uint32_t V_SHIFT = (StripW == 512U) ? 3U : 2U;
    static constexpr uint32_t ROW_B_SHIFT = (StripW == 512U) ? 11U : 10U;
    static constexpr uint8_t ZPI_VECS = (StripW == 512U) ? 8U : 4U;
    static constexpr uint64_t BIT29 = (StripW == 512U) ? (1ULL << 29) : 0ULL;
    static constexpr uint32_t Q_STEP = (StripW == 512U) ? 4U : 8U;
    static constexpr uint32_t H_SPLIT = (StripW == 512U) ? 8U : 16U;

    static constexpr uint32_t CHMAX = (StripW == 512U) ? 0x2CD00U : 0x2D100U;
    static constexpr uint32_t SCALE = 0x2D500U;
    static constexpr uint32_t INV = (StripW == 512U) ? 0x2DD00U : 0x2D900U;
    static constexpr uint32_t PRE = (StripW == 512U) ? 0x28E00U : 0x2DD00U;
    static constexpr uint32_t ZPI = (StripW == 512U) ? 0x2E500U : 0x2E800U;
    static constexpr uint32_t T3 = (StripW == 512U) ? 0x2ED00U : 0x2FB00U;
    static constexpr uint32_t ONE = 0x2F100U;
    static constexpr uint32_t ZERO = (StripW == 512U) ? 0x2F200U : 0x2F000U;
    static constexpr uint32_t CMASK = (StripW == 512U) ? 0x2F300U : 0x2F200U;
    static constexpr uint32_t SNEG = (StripW == 512U) ? 0x2F400U : 0x2E400U;
    static constexpr uint32_t CMP = (StripW == 512U) ? 0x2F500U : 0x2E500U;
    static constexpr uint32_t T0 = (StripW == 512U) ? 0x28200U : 0x2F300U;
    static constexpr uint32_t T1 = (StripW == 512U) ? 0x28600U : 0x2EC00U;
    static constexpr uint32_t T2 = (StripW == 512U) ? 0x28A00U : 0x2F700U;
    static constexpr uint32_t MM = (StripW == 512U) ? 0x29200U : 0x28200U;
};

struct ZwsCtx {
    const __gm__ float* xPtr;
    __gm__ float* sPtr;
    __gm__ int32_t* zPtr;
    __gm__ int8_t* qRawPtr;
    __gm__ int8_t* qOutPtr;
    uint32_t cid;
    uint32_t R;
    uint32_t C;
    uint32_t G;
    uint32_t S;
    uint32_t mode;
    int32_t qmin;
    int32_t qmax;
    float qminF;
    float qmaxF;
    uint32_t g;
    uint32_t s;
    uint32_t firstC;
    uint32_t encStart;
    uint32_t encRows;
    uint32_t scratchEndRow;
    uint16_t srcGap;
    uint16_t dstGap;
    uint32_t nTiles2;
    uint32_t cacheTiles;
    uint32_t cachedBaseTile;
    uint32_t uncachedEnd;
};

template <uint32_t StripW>
QSC_INLINE void QscZwsInitConstsAndSave(
    const ZwsCtx& ctx, uint64_t rcPacked, uint64_t gsModeQ)
{
    using L = ZwsLayout<StripW>;
    vector_dup(UbF32<L::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbU32<L::ZERO>(), 0x00007FFFU, 1, 1, 1, 8, 0);
    vector_dup(UbI32<L::ZPI>(), 0, L::ZPI_VECS, 1, 1, 8, 0);
    vector_dup(UbU32<L::T3>(), 0xFFFFF000U, 4, 1, 1, 8, 0);
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(L::SAVED));
    svU[0] = reinterpret_cast<uint64_t>(ctx.xPtr);
    svU[1] = reinterpret_cast<uint64_t>(ctx.sPtr);
    svU[2] = reinterpret_cast<uint64_t>(ctx.zPtr);
    svU[3] = reinterpret_cast<uint64_t>(ctx.qRawPtr);
    svU[4] = reinterpret_cast<uint64_t>(ctx.qOutPtr);
    svU[5] = rcPacked;
    svU[6] = gsModeQ;
    svU[7] = static_cast<uint64_t>(ctx.cid);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsP1FoldVec(uint32_t inOff, uint32_t nv, bool& accInit)
{
    using L = ZwsLayout<StripW>;
    if (nv == 256U) {
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), 64, 1, 1, 8, 8);
        vabs(UbF32<L::S4_ODD>(), UbF32Dyn(inOff + 16384U), 64, 1, 1, 8, 8);
        vabs(UbF32Dyn(inOff + 32768U), UbF32Dyn(inOff + 32768U), 64, 1, 1, 8, 8);
        vabs(UbF32Dyn(L::S4_ODD + 16384U), UbF32Dyn(inOff + 49152U), 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32<L::S4_ODD>(), 64, 1, 1, 1, 8, 8, 8);
        vmax(UbF32<L::S4_ODD>(), UbF32Dyn(inOff + 32768U), UbF32Dyn(L::S4_ODD + 16384U), 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32<L::S4_ODD>(), 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        if (!accInit) { vmax(UbF32<L::P1_ACC>(), UbF32Dyn(inOff), UbF32Dyn(inOff + 8192U), 32, 1, 1, 1, 8, 8, 8); accInit = true; }
        else { vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(inOff), 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(inOff + 8192U), 32, 1, 1, 1, 8, 8, 8); }
    } else if (nv > 128U) {
        uint8_t vHi = static_cast<uint8_t>(nv - 128U);
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), 128, 1, 1, 8, 8);
        vabs(UbF32<L::S4_ODD>(), UbF32Dyn(inOff + 32768U), vHi, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32<L::S4_ODD>(), vHi, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32Dyn(inOff + 16384U), 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        if (!accInit) { vmax(UbF32<L::P1_ACC>(), UbF32Dyn(inOff), UbF32Dyn(inOff + 8192U), 32, 1, 1, 1, 8, 8, 8); accInit = true; }
        else { vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(inOff), 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(inOff + 8192U), 32, 1, 1, 1, 8, 8, 8); }
    } else {
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), static_cast<uint8_t>(nv), 1, 1, 8, 8); pipe_barrier(PIPE_V);
        uint32_t curV = nv;
        if (curV > 64U) { vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32Dyn(inOff + 16384U), static_cast<uint8_t>(curV - 64U), 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); curV = 64U; }
        if (curV > 32U) { vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32Dyn(inOff + 8192U), static_cast<uint8_t>(curV - 32U), 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); curV = 32U; }
        if (!accInit) { vector_dup(UbF32<L::P1_ACC>(), 0.0f, 32, 1, 1, 8, 0); pipe_barrier(PIPE_V); accInit = true; }
        vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(inOff), static_cast<uint8_t>(curV), 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsP1PreloadS01(const ZwsCtx& ctx)
{
    using L = ZwsLayout<StripW>;
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    uint32_t nr0 = (ctx.encRows - ctx.uncachedEnd < L::R2_TILE) ? (ctx.encRows - ctx.uncachedEnd) : L::R2_TILE;
    uint32_t nr1 = (ctx.encRows - (ctx.uncachedEnd + L::R2_TILE) < L::R2_TILE)
        ? (ctx.encRows - (ctx.uncachedEnd + L::R2_TILE)) : L::R2_TILE;
    copy_gm_to_ubuf(UbF32<L::SLOT0>(),
                    const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + ctx.uncachedEnd) * ctx.C + ctx.firstC),
                    0, static_cast<uint16_t>(nr0), L::BURST_F32, ctx.srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(UbF32Dyn(L::SLOT0 + 32768U),
                    const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + ctx.uncachedEnd + L::R2_TILE) * ctx.C + ctx.firstC),
                    0, static_cast<uint16_t>(nr1), L::BURST_F32, ctx.srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsP1Uncached(
    const ZwsCtx& ctx, uint64_t rcPacked, uint64_t gsModeQ, bool& accInit, bool& preloadedS01)
{
    using L = ZwsLayout<StripW>;
    if (ctx.uncachedEnd == 0U) {
        QscZwsInitConstsAndSave<StripW>(ctx, rcPacked, gsModeQ);
        return;
    }
    uint32_t nTiles1 = (ctx.uncachedEnd + L::R1_TILE - 1U) / L::R1_TILE;
    uint32_t nrInit = (ctx.uncachedEnd < L::R1_TILE) ? ctx.uncachedEnd : L::R1_TILE;
    copy_gm_to_ubuf(UbF32<L::P1_IN0>(), const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart) * ctx.C + ctx.firstC),
                    0, static_cast<uint16_t>(nrInit), L::BURST_F32, ctx.srcGap, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    QscZwsInitConstsAndSave<StripW>(ctx, rcPacked, gsModeQ);
    for (uint32_t ti = 0U; ti < nTiles1; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? L::P1_IN0 : L::P1_IN1;
        uint32_t r0 = ti * L::R1_TILE;
        uint32_t nr = (ctx.uncachedEnd - r0 < L::R1_TILE) ? (ctx.uncachedEnd - r0) : L::R1_TILE;
        if (ti + 1U < nTiles1) {
            uint32_t np = 1U - p;
            uint32_t nrN = (ctx.uncachedEnd - (r0 + L::R1_TILE) < L::R1_TILE) ? (ctx.uncachedEnd - (r0 + L::R1_TILE)) : L::R1_TILE;
            QscWaitFlag2<PIPE_V, PIPE_MTE2>(np);
            copy_gm_to_ubuf(UbF32Dyn((np == 0U) ? L::P1_IN0 : L::P1_IN1),
                            const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + r0 + L::R1_TILE) * ctx.C + ctx.firstC),
                            0, static_cast<uint16_t>(nrN), L::BURST_F32, ctx.srcGap, 0);
            QscSetFlag2<PIPE_MTE2, PIPE_V>(np);
        } else if (p == 1U && ctx.cacheTiles >= 2U) {
            QscZwsP1PreloadS01<StripW>(ctx);
            preloadedS01 = true;
        }
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p);
        QscZwsP1FoldVec<StripW>(inOff, nr << L::V_SHIFT, accInit);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p);
    }
    if (!preloadedS01) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsP1AccumSlot32(uint32_t srcOff, uint32_t nVecs)
{
    using L = ZwsLayout<StripW>;
    for (uint32_t offV = 0U; offV < nVecs; offV += 32U) {
        uint8_t nc = static_cast<uint8_t>((nVecs - offV < 32U) ? (nVecs - offV) : 32U);
        vabs(UbF32<L::P1_TMP>(), UbF32Dyn(srcOff + (offV << 8)), nc, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32<L::P1_TMP>(), nc, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    }
}

template <uint32_t StripW>
QSC_INLINE void QscZwsP1CachedPreloaded(const ZwsCtx& ctx)
{
    using L = ZwsLayout<StripW>;
    for (uint32_t ci = 2U; ci < ctx.cacheTiles; ++ci) {
        uint32_t r0 = ctx.uncachedEnd + ci * L::R2_TILE;
        uint32_t nr = (ctx.encRows - r0 < L::R2_TILE) ? (ctx.encRows - r0) : L::R2_TILE;
        if (ci < 4U) {
            copy_gm_to_ubuf(UbF32Dyn(L::SLOT0 + (ci << 15)), const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + r0) * ctx.C + ctx.firstC), 0, static_cast<uint16_t>(nr), L::BURST_F32, ctx.srcGap, 0);
            if (ci == 2U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
            uint32_t prev = ci - 2U;
            if (prev == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); } else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
            vabs(UbF32<L::S4_ODD>(), UbF32Dyn(L::SLOT0 + (prev << 15)), 128, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vmax(UbF32<L::S4_ODD>(), UbF32<L::S4_ODD>(), UbF32Dyn(L::S4_ODD + 16384U), 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmax(UbF32<L::P1_TMP>(), UbF32<L::S4_ODD>(), UbF32Dyn(L::S4_ODD + 8192U), 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32<L::P1_TMP>(), 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        } else {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            copy_gm_to_ubuf(UbF32<L::SLOT4>(), const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + r0) * ctx.C + ctx.firstC), 0, static_cast<uint16_t>(nr), L::BURST_F32, ctx.srcGap, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            QscZwsP1AccumSlot32<StripW>(L::SLOT0 + (2U << 15), 128U);
        }
    }
    for (uint32_t ci = ctx.cacheTiles - 2U; ci < ctx.cacheTiles; ++ci) {
        uint32_t lR0 = ctx.uncachedEnd + ci * L::R2_TILE;
        uint32_t lNr = (ctx.encRows - lR0 < L::R2_TILE) ? (ctx.encRows - lR0) : L::R2_TILE;
        if (ci == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        else if (ci == 1U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        else if (ci == 2U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
        else if (ci == 3U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); }
        QscZwsP1AccumSlot32<StripW>(L::SLOT0 + (ci << 15), lNr << L::V_SHIFT);
    }
}

template <uint32_t StripW>
QSC_INLINE void QscZwsP1CachedFresh(const ZwsCtx& ctx)
{
    using L = ZwsLayout<StripW>;
    for (uint32_t ci = 0U; ci < ctx.cacheTiles; ++ci) {
        uint32_t r0 = ctx.uncachedEnd + ci * L::R2_TILE;
        uint32_t nr = (ctx.encRows - r0 < L::R2_TILE) ? (ctx.encRows - r0) : L::R2_TILE;
        copy_gm_to_ubuf(UbF32Dyn(L::SLOT0 + (ci << 15)), const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + r0) * ctx.C + ctx.firstC), 0, static_cast<uint16_t>(nr), L::BURST_F32, ctx.srcGap, 0);
        if (ci == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
        else if (ci == 1U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        else if (ci == 2U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        else if (ci == 3U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
        else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); }
        if (ci >= 1U) {
            uint32_t prev = ci - 1U;
            if (prev == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
            else if (prev == 1U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
            else if (prev == 2U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
            else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
            QscZwsP1AccumSlot32<StripW>(L::SLOT0 + (prev << 15), 128U);
        }
    }
    uint32_t last = ctx.cacheTiles - 1U;
    uint32_t lNv = (ctx.encRows - (ctx.uncachedEnd + last * L::R2_TILE)) << L::V_SHIFT;
    if (last == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
    else if (last == 1U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
    else if (last == 2U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
    else if (last == 3U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
    else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); }
    QscZwsP1AccumSlot32<StripW>(L::SLOT0 + (last << 15), lNv);
}

}  // namespace QuantV4
#endif

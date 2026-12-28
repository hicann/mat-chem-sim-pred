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

#include "qsc_rowsplit_asym.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct MultiZwsColdUb {
    static constexpr uint32_t SLOT0 = 0x00000U;
    static constexpr uint32_t G_W0 = 0x10100U;
    static constexpr uint32_t G_W1 = 0x18200U;
    static constexpr uint32_t G_OUT0 = 0x20200U;
    static constexpr uint32_t G_OUT1 = 0x22200U;
    static constexpr uint32_t NMASK = 0x2C900U;
    static constexpr uint32_t CHMAX = 0x2D100U;
    static constexpr uint32_t SCALE = 0x2D500U;
    static constexpr uint32_t INV = 0x2D900U;
    static constexpr uint32_t PRE = 0x2DD00U;
    static constexpr uint32_t SNEG = 0x2E400U;
    static constexpr uint32_t CMP = 0x2E500U;
    static constexpr uint32_t NANTMP = 0x2E600U;
    static constexpr uint32_t ZPI = 0x2E800U;
    static constexpr uint32_t T1 = 0x2EC00U;
    static constexpr uint32_t ZERO = 0x2F000U;
    static constexpr uint32_t ONE = 0x2F100U;
    static constexpr uint32_t CMASK = 0x2F200U;
    static constexpr uint32_t T0 = 0x2F300U;
    static constexpr uint32_t T2 = 0x2F700U;
    static constexpr uint32_t T3 = 0x2FB00U;
    static constexpr uint32_t BMASK0 = 0x2F300U;
    static constexpr uint32_t BMASK1 = 0x2F700U;
    static constexpr uint32_t BTREE0 = 0x2FB00U;
    static constexpr uint32_t BTREE1 = 0x2FC00U;
};

QSC_INLINE void QscZwsColdNaNAndCalib(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr,
    uint32_t R, uint32_t C, uint32_t firstC, uint32_t s, uint32_t mode, int32_t qmax,
    bool& hasNaN, bool& hasTiny, bool& hasZero)
{
    float denomF = static_cast<float>(qmax);
    float invDenomHi = 1.0f / denomF;
    pipe_barrier(PIPE_MTE3);
    SetFullMask();
    vector_dup(UbF32<MultiZwsColdUb::SNEG>(), -1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<MultiZwsColdUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8<MultiZwsColdUb::CMASK>(), UbF32<MultiZwsColdUb::CHMAX>(), UbF32<MultiZwsColdUb::CHMAX>(), 4, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* nm = UbU64<MultiZwsColdUb::CMASK>();
    hasNaN = ((nm[0] & nm[1] & nm[2] & nm[3]) != ~0ULL);
    if (hasNaN) {
        Pass1WideDbSymNaNCold(xPtr, firstC, R, 128U, C, true);
        vor(UbU16<MultiZwsColdUb::CHMAX>(), UbU16<MultiZwsColdUb::NANTMP>(), UbU16<MultiZwsColdUb::NANTMP>(), 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        Pass1WideDbSymNaNCold(xPtr, firstC + 128U, R, 128U, C, true);
        vor(UbU16Dyn(MultiZwsColdUb::CHMAX + 512U), UbU16<MultiZwsColdUb::NANTMP>(), UbU16<MultiZwsColdUb::NANTMP>(), 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        SetFullMask();
        vector_dup(UbF32<MultiZwsColdUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32<MultiZwsColdUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbI32<MultiZwsColdUb::ZPI>(), 0, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
    }
    hasTiny = false; hasZero = false;
    CalibVecSymWithInv(MultiZwsColdUb::CHMAX, MultiZwsColdUb::SCALE, MultiZwsColdUb::ZPI, MultiZwsColdUb::INV, MultiZwsColdUb::PRE,
                       MultiZwsColdUb::T0, MultiZwsColdUb::T1, MultiZwsColdUb::T2, MultiZwsColdUb::T3, MultiZwsColdUb::ONE,
                       MultiZwsColdUb::CMASK, MultiZwsColdUb::CMP, 256U, 4U, mode, invDenomHi, denomF, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    if (s == 0U) { CopyUbToGmContigB32(sPtr + firstC, MultiZwsColdUb::SCALE, 256U); }
    else if (s == 1U) { CopyUbToGmContigB32(zPtr + firstC, MultiZwsColdUb::ZPI, 256U); }
    if (hasNaN || hasZero) { SetCmpMaskAddr(MultiZwsColdUb::CMP, MultiZwsColdUb::NMASK); }
    if (!hasTiny && mode != 3U) {
        vector_dup(UbU32<MultiZwsColdUb::T3>(), 0xFFFFF000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        RefineInvDekker(MultiZwsColdUb::INV, MultiZwsColdUb::SCALE, MultiZwsColdUb::ONE, MultiZwsColdUb::T0,
                        MultiZwsColdUb::T1, MultiZwsColdUb::T2, MultiZwsColdUb::T3, MultiZwsColdUb::PRE, 4U);
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscZwsColdPass2Step(
    const __gm__ float* xPtr, __gm__ int8_t* qRawPtr, __gm__ int8_t* qOutPtr,
    uint32_t step, uint32_t nTiles2, uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t firstC,
    uint32_t scratchEndRow, int32_t qmin, int32_t qmax, bool hasNaN, bool hasTiny, bool hasZero, bool needClamp)
{
    constexpr uint32_t r2Tile = 32U;
    uint32_t p = step & 1U;
    uint32_t inOff = MultiZwsColdUb::SLOT0 + (p << 15);
    uint32_t outOff = p ? MultiZwsColdUb::G_OUT1 : MultiZwsColdUb::G_OUT0;
    uint32_t bmOff = p ? MultiZwsColdUb::BMASK1 : MultiZwsColdUb::BMASK0;
    uint32_t btOff = p ? MultiZwsColdUb::BTREE1 : MultiZwsColdUb::BTREE0;
    uint32_t r0 = step * r2Tile; uint32_t nr = (encRows - r0 < r2Tile) ? (encRows - r0) : r2Tile;
    QscWaitFlag2<PIPE_MTE2, PIPE_V>(p); QscWaitFlag2<PIPE_MTE3, PIPE_V>(p);
    Encode256SymAsync(inOff, MultiZwsColdUb::G_W0, MultiZwsColdUb::G_W1, outOff, MultiZwsColdUb::INV, MultiZwsColdUb::PRE,
                      MultiZwsColdUb::NMASK, bmOff, btOff, MultiZwsColdUb::ZERO, nr, static_cast<float>(qmin), static_cast<float>(qmax),
                      static_cast<float>(BOUND_VMUL_SYM), true, hasNaN, hasTiny, hasZero, needClamp, p ? 3U : 2U);
    bool didFix = false;
    if (__builtin_expect(ReadWordMapR45(bmOff, btOff, nr << 2, p ? 3U : 2U) != 0ULL, 0)) {
        FixBoundary256Cold(inOff, outOff, bmOff, btOff, MultiZwsColdUb::SCALE, nr << 2, qmin, qmax);
        didFix = true;
    }
    QscSyncFlag2<PIPE_V, PIPE_MTE3>(p);
    if (didFix) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
    __gm__ int8_t* dstBase = (encStart + r0 < scratchEndRow) ? qRawPtr : qOutPtr;
    StoreRows256I8M(dstBase + static_cast<uint64_t>(encStart + r0) * C + firstC, outOff, nr, C);
    QscSetFlag2<PIPE_MTE3, PIPE_V>(p);
    if (step + 2U < nTiles2) {
        if (didFix) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); }
        else { QscSyncFlag2<PIPE_V, PIPE_MTE2>(p); }
        uint32_t nxtR0 = (step + 2U) * r2Tile; uint32_t nxtNr = (encRows - nxtR0 < r2Tile) ? (encRows - nxtR0) : r2Tile;
        LoadRows256M(inOff, xPtr + static_cast<uint64_t>(encStart + nxtR0) * C + firstC, nxtNr, C);
        QscSetFlag2<PIPE_MTE2, PIPE_V>(p);
    }
}

QUANT_NOINLINE void MultiZwsColdRecovery(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr,
    __gm__ int8_t* qRawPtr, __gm__ int8_t* qOutPtr,
    uint64_t rcPacked, uint64_t gsModeQ, uint32_t cid)
{
    uint32_t R = static_cast<uint32_t>(rcPacked & 0xFFFFFFFFULL);
    uint32_t C = static_cast<uint32_t>(rcPacked >> 32);
    uint32_t G = static_cast<uint32_t>(gsModeQ & 0xFFFFULL);
    uint32_t S = static_cast<uint32_t>((gsModeQ >> 16) & 0xFFULL);
    uint32_t mode = static_cast<uint32_t>((gsModeQ >> 24) & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((gsModeQ >> 32) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((gsModeQ >> 40) & 0xFFULL));
    uint32_t g = cid / S; uint32_t s = cid - g * S; uint32_t firstC = g << 8;
    uint32_t baseRows = R / S; uint32_t remRows = R - baseRows * S;
    uint32_t encStart = s * baseRows + ((s < remRows) ? s : remRows);
    uint32_t encRows = baseRows + ((s < remRows) ? 1U : 0U);
    uint32_t scratchEndRow = ((((G * S) << 10) + C - 1U) / C + 31U) & ~31U;
    bool hasNaN = false; bool hasTiny = false; bool hasZero = false;
    QscZwsColdNaNAndCalib(xPtr, sPtr, zPtr, R, C, firstC, s, mode, qmax, hasNaN, hasTiny, hasZero);
    bool needClamp = (qmin > -qmax) || hasZero;
    constexpr uint32_t r2Tile = 32U;
    uint32_t nTiles2 = (encRows + r2Tile - 1U) / r2Tile;
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    for (uint32_t k = 0U; k < 2U && k < nTiles2; ++k) {
        uint32_t r0 = k * r2Tile; uint32_t nr = (encRows - r0 < r2Tile) ? (encRows - r0) : r2Tile;
        LoadRows256M(MultiZwsColdUb::SLOT0 + (k << 15), xPtr + static_cast<uint64_t>(encStart + r0) * C + firstC, nr, C);
        QscSetFlag2<PIPE_MTE2, PIPE_V>(k);
    }
    for (uint32_t step = 0U; step < nTiles2; ++step) {
        QscZwsColdPass2Step(xPtr, qRawPtr, qOutPtr, step, nTiles2, encStart, encRows, C, firstC,
                            scratchEndRow, qmin, qmax, hasNaN, hasTiny, hasZero, needClamp);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_ALL);
}

}  // namespace QuantV4
#endif

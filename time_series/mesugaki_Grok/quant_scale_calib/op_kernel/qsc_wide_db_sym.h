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

#include "qsc_wide_sp.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct WideDbSymUb {
    static constexpr uint32_t P1_IN0 = 0x00000U;
    static constexpr uint32_t P1_IN1 = 0x10000U;
    static constexpr uint32_t P1_ACC = 0x20100U;
    static constexpr uint32_t SLOT0 = 0x00000U;
    static constexpr uint32_t P1_TMP = 0x18000U;
    static constexpr uint32_t P2_W0 = 0x18000U;
    static constexpr uint32_t P2_W1 = 0x20100U;
    static constexpr uint32_t P2_OUT0 = 0x28200U;
    static constexpr uint32_t P2_OUT1 = 0x2A300U;
    static constexpr uint32_t NMASK = 0x2C900U;
    static constexpr uint32_t BMASK0 = 0x2D100U;
    static constexpr uint32_t BMASK1 = 0x2D500U;
    static constexpr uint32_t BTREE0 = 0x2D900U;
    static constexpr uint32_t BTREE1 = 0x2DD00U;
    static constexpr uint32_t CMASK = 0x2E100U;
    static constexpr uint32_t ZERO = 0x2E200U;
    static constexpr uint32_t ONE = 0x2E300U;
    static constexpr uint32_t SNEG = 0x2E400U;
    static constexpr uint32_t CMP = 0x2E500U;
    static constexpr uint32_t CHMAX = 0x2E600U;
    static constexpr uint32_t SCALE = 0x2E800U;
    static constexpr uint32_t ZPI = 0x2EA00U;
    static constexpr uint32_t PRE = 0x2EC00U;
    static constexpr uint32_t T0 = 0x2EE00U;
    static constexpr uint32_t INV = 0x2F100U;
    static constexpr uint32_t T1 = 0x2F300U;
    static constexpr uint32_t T2 = 0x2F600U;
    static constexpr uint32_t T3 = 0x2F900U;
};

QSC_INLINE void QscWideDbSymReduceTile(uint32_t inOff, uint32_t ti, uint32_t nv)
{
    if (ti == 0U) {
        if (nv > 128U) {
            uint32_t vHi = nv - 128U;
            vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), 128, 1, 1, 8, 8);
            vabs(UbF32Dyn(inOff + 32768U), UbF32Dyn(inOff + 32768U), static_cast<uint8_t>(vHi), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(UbF32<WideDbSymUb::P1_ACC>(), UbF32Dyn(inOff), UbF32Dyn(inOff + 32768U), static_cast<uint8_t>(vHi), 1, 1, 1, 8, 8, 8);
            if (vHi < 128U) {
                uint32_t offR = vHi << 8;
                vor(UbU16Dyn(WideDbSymUb::P1_ACC + offR), UbU16Dyn(inOff + offR), UbU16Dyn(inOff + offR), static_cast<uint8_t>(128U - vHi), 1, 1, 1, 8, 8, 8);
            }
        } else {
            vabs(UbF32<WideDbSymUb::P1_ACC>(), UbF32Dyn(inOff), static_cast<uint8_t>(nv), 1, 1, 8, 8);
        }
    } else if (nv > 128U) {
        uint8_t vHi = static_cast<uint8_t>(nv - 128U);
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), 128, 1, 1, 8, 8);
        vabs(UbF32Dyn(inOff + 32768U), UbF32Dyn(inOff + 32768U), vHi, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_ACC>(), UbF32Dyn(inOff), 128, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_ACC>(), UbF32Dyn(inOff + 32768U), vHi, 1, 1, 1, 8, 8, 8);
    } else {
        uint8_t nv8 = static_cast<uint8_t>(nv);
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), nv8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_ACC>(), UbF32Dyn(inOff), nv8, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscWideDbSymPass1Uncached(
    const __gm__ float* xPtr, uint32_t uncachedEnd, uint32_t r1Tile,
    uint32_t firstC, uint32_t width, uint32_t C, bool pitch128)
{
    if (uncachedEnd == 0U) {
        vector_dup(UbF32<WideDbSymUb::P1_ACC>(), -1.0f, 128, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        return;
    }
    uint32_t nTiles1 = (uncachedEnd + r1Tile - 1U) / r1Tile;
    uint32_t nr0 = (uncachedEnd < r1Tile) ? uncachedEnd : r1Tile;
    QscLoadPitchRows(WideDbSymUb::P1_IN0, xPtr + firstC, nr0, width, C, pitch128);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    for (uint32_t ti = 0U; ti < nTiles1; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? WideDbSymUb::P1_IN0 : WideDbSymUb::P1_IN1;
        uint32_t r0 = ti * r1Tile;
        uint32_t nr = (uncachedEnd - r0 < r1Tile) ? (uncachedEnd - r0) : r1Tile;
        if (ti + 1U < nTiles1) {
            uint32_t np = 1U - p;
            uint32_t nxtOff = (np == 0U) ? WideDbSymUb::P1_IN0 : WideDbSymUb::P1_IN1;
            uint32_t nrNxt = (uncachedEnd - (r0 + r1Tile) < r1Tile) ? (uncachedEnd - (r0 + r1Tile)) : r1Tile;
            QscWaitFlag2<PIPE_V, PIPE_MTE2>(np);
            QscLoadPitchRows(nxtOff, xPtr + static_cast<uint64_t>(r0 + r1Tile) * C + firstC, nrNxt, width, C, pitch128);
            QscSetFlag2<PIPE_MTE2, PIPE_V>(np);
        }
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p);
        QscWideDbSymReduceTile(inOff, ti, pitch128 ? (nr << 1) : nr);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

QSC_INLINE void QscWideDbSymPass1Cached(
    const __gm__ float* xPtr, uint32_t R, uint32_t uncachedEnd, uint32_t cacheTiles,
    uint32_t r2Tile, uint32_t firstC, uint32_t width, uint32_t C, uint8_t nVecsC, bool pitch128)
{
    for (uint32_t ci = 0U; ci < cacheTiles; ++ci) {
        uint32_t r0 = uncachedEnd + ci * r2Tile;
        uint32_t nr = (R - r0 < r2Tile) ? (R - r0) : r2Tile;
        uint32_t dst = WideDbSymUb::SLOT0 + (ci << 15);
        if (pitch128) { LoadRowsPitch128(dst, xPtr + static_cast<uint64_t>(r0) * C + firstC, nr, width, C); }
        else { LoadRowsPitch64(dst, xPtr + static_cast<uint64_t>(r0) * C + firstC, nr, width, C); }
        if (ci == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
        else if (ci == 1U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
        if (ci >= 1U) {
            uint32_t prev = ci - 1U;
            uint8_t pNv = static_cast<uint8_t>(pitch128 ? (r2Tile << 1) : r2Tile);
            if (prev == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
            vabs(UbF32<WideDbSymUb::P1_TMP>(), UbF32Dyn(WideDbSymUb::SLOT0 + (prev << 15)), pNv, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vmax(UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_TMP>(), pNv, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
    }
    uint32_t last = cacheTiles - 1U;
    uint32_t lNr = R - (uncachedEnd + last * r2Tile);
    uint8_t lNv = static_cast<uint8_t>(pitch128 ? (lNr << 1) : lNr);
    if (last == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
    else if (last == 1U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
    else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
    vabs(UbF32<WideDbSymUb::P1_TMP>(), UbF32Dyn(WideDbSymUb::SLOT0 + (last << 15)), lNv, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmax(UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_ACC>(), UbF32<WideDbSymUb::P1_TMP>(), lNv, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    if (pitch128) { TreeFoldPitch128Max(WideDbSymUb::P1_ACC, 64U); } else { TreeFoldPitch64Max(WideDbSymUb::P1_ACC, 128U); }
    vor(UbU16<WideDbSymUb::CHMAX>(), UbU16<WideDbSymUb::P1_ACC>(), UbU16<WideDbSymUb::P1_ACC>(), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscWideDbSymCalibFast(QuantArgs args, uint8_t nVecsC)
{
    vcmpvs_gt(UbU8<WideDbSymUb::CMASK>(), UbF32<WideDbSymUb::CHMAX>(), static_cast<float>(TINY_THRESH), nVecsC, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(WideDbSymUb::CMASK + 128U), UbF32<WideDbSymUb::CHMAX>(), 1.0e35f, nVecsC, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vector_dup(UbU32<WideDbSymUb::T3>(), 0xFFFFF000U, nVecsC, 1, 1, 8, 0); pipe_barrier(PIPE_V);
    ExactDivSym4B(WideDbSymUb::SCALE, WideDbSymUb::CHMAX, WideDbSymUb::T0, WideDbSymUb::T1, WideDbSymUb::T2,
                  WideDbSymUb::T3, nVecsC, args.qHiF, args.qLoDivF);
    if (args.mode == 3U) {
        vector_dup(UbU32<WideDbSymUb::T3>(), 0x7F800000U, nVecsC, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vand(UbU16<WideDbSymUb::T1>(), UbU16<WideDbSymUb::SCALE>(), UbU16<WideDbSymUb::T3>(), nVecsC, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmuls(UbF32<WideDbSymUb::T2>(), UbF32<WideDbSymUb::T1>(), args.denomF, nVecsC, 1, 1, 8, 8);
        vmuls(UbF32<WideDbSymUb::SCALE>(), UbF32<WideDbSymUb::T1>(), 2.0f, nVecsC, 1, 1, 8, 8);
        SetCmpMaskAddr(WideDbSymUb::CMP, WideDbSymUb::CMASK + 64U); pipe_barrier(PIPE_V);
        vcmpv_lt(UbU8Dyn(WideDbSymUb::CMASK + 64U), UbF32<WideDbSymUb::T2>(), UbF32<WideDbSymUb::CHMAX>(), nVecsC, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32<WideDbSymUb::SCALE>(), UbF32<WideDbSymUb::SCALE>(), UbF32<WideDbSymUb::T1>(), nVecsC, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        vector_dup(UbU32<WideDbSymUb::T3>(), 0x7F000000U, nVecsC, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vsub(UbI32<WideDbSymUb::INV>(), UbI32<WideDbSymUb::T3>(), UbI32<WideDbSymUb::SCALE>(), nVecsC, 1, 1, 1, 8, 8, 8);
    } else {
        pipe_barrier(PIPE_V);
        vdiv(UbF32<WideDbSymUb::INV>(), UbF32<WideDbSymUb::ONE>(), UbF32<WideDbSymUb::SCALE>(), nVecsC, 1, 1, 1, 8, 0, 8);
        RefineInvDekker(WideDbSymUb::INV, WideDbSymUb::SCALE, WideDbSymUb::ONE, WideDbSymUb::T0,
                        WideDbSymUb::T1, WideDbSymUb::T2, WideDbSymUb::T3, WideDbSymUb::PRE, nVecsC);
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

QSC_INLINE void QscWideDbSymHandleCold(
    const __gm__ float* xPtr, QuantArgs args, uint32_t firstC, uint32_t width, uint8_t nVecsC, bool pitch128,
    uint64_t m0, uint64_t m1, bool& hasNaN, bool& hasTiny, bool& hasZero, bool& ubCacheValid, float& symThresh)
{
    vcmpv_eq(UbU8<WideDbSymUb::CMASK>(), UbF32<WideDbSymUb::CHMAX>(), UbF32<WideDbSymUb::CHMAX>(), nVecsC, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* nm = UbU64<WideDbSymUb::CMASK>();
    hasNaN = ((nm[0] & m0) != m0) || (pitch128 && ((nm[1] & m1) != m1));
    if (hasNaN) {
        ubCacheValid = false;
        Pass1WideDbSymNaNCold(xPtr, firstC, args.rows, width, args.channels, pitch128);
        SetFullMask();
    }
    CalibVecSymWithInv(WideDbSymUb::CHMAX, WideDbSymUb::SCALE, WideDbSymUb::ZPI, WideDbSymUb::INV, WideDbSymUb::PRE,
                       WideDbSymUb::T0, WideDbSymUb::T1, WideDbSymUb::T2, WideDbSymUb::T3, WideDbSymUb::ONE,
                       WideDbSymUb::CMASK, WideDbSymUb::CMP, width, nVecsC, args.mode, args.invDenomHi, args.denomF, hasTiny, hasZero);
    symThresh = static_cast<float>(BOUND_VMUL_SYM);
}

QSC_INLINE void QscWideDbSymCalibResolve(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr,
    QuantArgs args, uint32_t firstC, uint32_t width, uint8_t nVecsC, bool pitch128,
    bool& hasNaN, bool& hasTiny, bool& hasZero, bool& ubCacheValid, float& symThresh)
{
    QscWideDbSymCalibFast(args, nVecsC);
    uint64_t m0 = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
    uint64_t m1 = (width <= 64U) ? 0ULL : ((width == 128U) ? ~0ULL : ((1ULL << (width - 64U)) - 1ULL));
    const __ubuf__ uint64_t* nm = UbU64<WideDbSymUb::CMASK>();
    const __ubuf__ uint64_t* nl = UbU64Dyn(WideDbSymUb::CMASK + 128U);
    bool allNormal = ((nm[0] & m0) == m0) && ((nl[0] & m0) == m0) &&
                     (!pitch128 || (((nm[1] & m1) == m1) && ((nl[1] & m1) == m1)));
    hasNaN = false; hasTiny = false; hasZero = false; ubCacheValid = true;
    symThresh = static_cast<float>(BOUND_VMUL_VDIV_SYM);
    if (__builtin_expect(!allNormal, 0)) {
        QscWideDbSymHandleCold(xPtr, args, firstC, width, nVecsC, pitch128, m0, m1, hasNaN, hasTiny, hasZero, ubCacheValid, symThresh);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    CopyUbToGmContigB32(sPtr + firstC, WideDbSymUb::SCALE, width);
    CopyUbToGmContigB32(zPtr + firstC, WideDbSymUb::ZPI, width);
    if (hasNaN || hasZero) { SetCmpMaskAddr(WideDbSymUb::CMP, WideDbSymUb::NMASK); }
    if (!allNormal && !hasTiny && args.mode != 3U) {
        vector_dup(UbU32<WideDbSymUb::T3>(), 0xFFFFF000U, nVecsC, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        RefineInvDekker(WideDbSymUb::INV, WideDbSymUb::SCALE, WideDbSymUb::ONE, WideDbSymUb::T0,
                        WideDbSymUb::T1, WideDbSymUb::T2, WideDbSymUb::T3, WideDbSymUb::PRE, nVecsC);
        pipe_barrier(PIPE_V);
    }
    if (allNormal && args.mode != 3U) { symThresh = static_cast<float>(BOUND_VMUL_SYM); }
}

QSC_INLINE void QscWideDbSymPass2LoadNext(
    const __gm__ float* xPtr, QuantArgs args, uint32_t curS, uint32_t inOff,
    uint32_t nxtR0, uint32_t r2Tile, uint32_t firstC, uint32_t width, bool pitch128, bool didFix)
{
    if (didFix) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); }
    QscSyncFlag3<PIPE_V, PIPE_MTE2>(curS);
    uint32_t nrNxt = (args.rows - nxtR0 < r2Tile) ? (args.rows - nxtR0) : r2Tile;
    if (pitch128) { LoadRowsPitch128(inOff, xPtr + static_cast<uint64_t>(nxtR0) * args.channels + firstC, nrNxt, width, args.channels); }
    else { LoadRowsPitch64(inOff, xPtr + static_cast<uint64_t>(nxtR0) * args.channels + firstC, nrNxt, width, args.channels); }
    QscSetFlag3<PIPE_MTE2, PIPE_V>(curS);
}

template <bool NeedGuard>
QSC_INLINE void QscWideDbSymPass2Step(
    const __gm__ float* xPtr, __gm__ int8_t* qPtr, QuantArgs args,
    uint32_t step, uint32_t curS, uint32_t nTiles2, uint32_t cachedCount, uint32_t cachedBaseTile, uint32_t r2Tile,
    uint32_t firstC, uint32_t width, bool pitch128,
    bool hasNaN, bool hasTiny, bool hasZero, float symThresh)
{
    uint32_t p = step & 1U;
    uint32_t ti = (step < cachedCount) ? (cachedBaseTile + step) : (step - cachedCount);
    uint32_t inOff = WideDbSymUb::SLOT0 + (curS << 15);
    uint32_t outOff = p ? WideDbSymUb::P2_OUT1 : WideDbSymUb::P2_OUT0;
    uint32_t bmOff = (NeedGuard && p) ? WideDbSymUb::BMASK1 : WideDbSymUb::BMASK0;
    uint32_t btOff = (NeedGuard && p) ? WideDbSymUb::BTREE1 : WideDbSymUb::BTREE0;
    uint32_t r0 = ti * r2Tile;
    uint32_t nr = (args.rows - r0 < r2Tile) ? (args.rows - r0) : r2Tile;
    QscWaitFlag3<PIPE_MTE2, PIPE_V>(curS);
    QscWaitFlag2<PIPE_MTE3, PIPE_V>(p);
    uint32_t evId = (NeedGuard && p) ? 3U : 2U;
    EncodePitchSym2BufExact(inOff, WideDbSymUb::P2_W0, WideDbSymUb::P2_W1, outOff, WideDbSymUb::NMASK, bmOff, btOff,
                            WideDbSymUb::ZERO, WideDbSymUb::INV, WideDbSymUb::PRE, nr, args.mode, args.qmin, args.qmax,
                            args.qminF, args.qmaxF, hasNaN, NeedGuard ? hasTiny : false, hasZero, pitch128,
                            evId, symThresh, NeedGuard ? 1 : 0);
    bool didFix = false;
    if (NeedGuard) {
        uint32_t nVecs = pitch128 ? (nr << 1) : nr;
        if (__builtin_expect(ReadWordMapR45(bmOff, btOff, nVecs, evId) != 0ULL, 0)) {
            FixBoundaryWordMapR45(inOff, outOff, bmOff, btOff, WideDbSymUb::SCALE, WideDbSymUb::INV,
                                  WideDbSymUb::PRE, WideDbSymUb::ZPI, nVecs, width, args.mode, args.qmin, args.qmax, hasTiny, pitch128, true);
            didFix = true;
        }
    }
    QscSyncFlag2<PIPE_V, PIPE_MTE3>(p);
    if (didFix) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
    if (pitch128) { StoreRowsPitch128_I8(qPtr + static_cast<uint64_t>(r0) * args.channels + firstC, outOff, nr, width, args.channels); }
    else { StoreRowsPitch64_I8(qPtr + static_cast<uint64_t>(r0) * args.channels + firstC, outOff, nr, width, args.channels); }
    QscSetFlag2<PIPE_MTE3, PIPE_V>(p);
    if (step + 3U < nTiles2) {
        QscWideDbSymPass2LoadNext(xPtr, args, curS, inOff, ((step + 3U) - cachedCount) * r2Tile, r2Tile, firstC, width, pitch128, didFix);
    }
}

template <bool NeedGuard>
QSC_INLINE void QscWideDbSymPass2Loop(
    const __gm__ float* xPtr, __gm__ int8_t* qPtr, QuantArgs args,
    uint32_t nTiles2, uint32_t cachedCount, uint32_t cachedBaseTile, uint32_t r2Tile,
    uint32_t firstC, uint32_t width, bool pitch128,
    bool hasNaN, bool hasTiny, bool hasZero, float symThresh)
{
    uint32_t curS = 0U;
    for (uint32_t step = 0U; step < nTiles2; ++step) {
        QscWideDbSymPass2Step<NeedGuard>(xPtr, qPtr, args, step, curS, nTiles2, cachedCount, cachedBaseTile, r2Tile,
                                         firstC, width, pitch128, hasNaN, hasTiny, hasZero, symThresh);
        curS = (curS == 2U) ? 0U : (curS + 1U);
    }
}

QSC_INLINE void QscWideDbSymPreloadSlots(
    const __gm__ float* xPtr, QuantArgs args, uint32_t nTiles2, uint32_t cachedCount,
    uint32_t r2Tile, uint32_t firstC, uint32_t width, bool pitch128)
{
    uint32_t initSlots = (nTiles2 < 3U) ? nTiles2 : 3U;
    for (uint32_t s = 0U; s < initSlots; ++s) {
        if (s >= cachedCount) {
            uint32_t r0 = (s - cachedCount) * r2Tile;
            uint32_t nr = (args.rows - r0 < r2Tile) ? (args.rows - r0) : r2Tile;
            uint32_t dst = WideDbSymUb::SLOT0 + (s << 15);
            if (pitch128) { LoadRowsPitch128(dst, xPtr + static_cast<uint64_t>(r0) * args.channels + firstC, nr, width, args.channels); }
            else { LoadRowsPitch64(dst, xPtr + static_cast<uint64_t>(r0) * args.channels + firstC, nr, width, args.channels); }
        }
        QscSetFlag3<PIPE_MTE2, PIPE_V>(s);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

QSC_INLINE void QuantWideDbSymBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    uint32_t gStart = 0U; uint32_t gCount = 0U;
    if (!QscPartitionGroups(args.numGroups, gStart, gCount)) { return; }
    bool pitch128 = (args.tileC == 128U);
    uint8_t nVecsC = pitch128 ? 2U : 1U;
    uint32_t r1Tile = pitch128 ? 128U : 256U;
    uint32_t r2Tile = pitch128 ? 64U : 128U;
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qRawPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    __gm__ int8_t* qPtr = (args.pad != 0U && ((reinterpret_cast<uintptr_t>(qRawPtr) & 31ULL) == 0ULL))
        ? AscendC::L2CacheAlter<int8_t, AscendC::CacheRwMode::WRITE>(qRawPtr, AscendC::CacheMode::CACHE_MODE_DISABLE) : qRawPtr;
    SetFullMask();
    vector_dup(UbF32<WideDbSymUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbSymUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbSymUb::SNEG>(), -1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<WideDbSymUb::ZPI>(), 0, nVecsC, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    uint32_t nTiles2 = (args.rows + r2Tile - 1U) / r2Tile;
    uint32_t cacheTiles = (nTiles2 < 3U) ? nTiles2 : 3U;
    uint32_t cachedBaseTile = nTiles2 - cacheTiles;
    uint32_t uncachedEnd = cachedBaseTile * r2Tile;
    for (uint32_t gi = 0U; gi < gCount; ++gi) {
        uint32_t firstC = (gStart + gi) * args.tileC;
        uint32_t width = (args.channels - firstC < args.tileC) ? (args.channels - firstC) : args.tileC;
        QscWideDbSymPass1Uncached(xPtr, uncachedEnd, r1Tile, firstC, width, args.channels, pitch128);
        QscWideDbSymPass1Cached(xPtr, args.rows, uncachedEnd, cacheTiles, r2Tile, firstC, width, args.channels, nVecsC, pitch128);
        bool hasNaN = false; bool hasTiny = false; bool hasZero = false; bool ubCacheValid = true; float symThresh = 0.0f;
        QscWideDbSymCalibResolve(xPtr, sPtr, zPtr, args, firstC, width, nVecsC, pitch128, hasNaN, hasTiny, hasZero, ubCacheValid, symThresh);
        uint32_t cachedCount = ubCacheValid ? cacheTiles : 0U;
        QscWideDbSymPreloadSlots(xPtr, args, nTiles2, cachedCount, r2Tile, firstC, width, pitch128);
        if (__builtin_expect(!((args.mode != 3U) || hasTiny), 1)) {
            QscWideDbSymPass2Loop<false>(xPtr, qPtr, args, nTiles2, cachedCount, cachedBaseTile, r2Tile, firstC, width, pitch128, hasNaN, false, hasZero, symThresh);
        } else {
            QscWideDbSymPass2Loop<true>(xPtr, qPtr, args, nTiles2, cachedCount, cachedBaseTile, r2Tile, firstC, width, pitch128, hasNaN, hasTiny, hasZero, symThresh);
        }
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        pipe_barrier(PIPE_ALL);
    }
}

}  // namespace QuantV4
#endif

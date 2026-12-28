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

#include "qsc_wide_sp256.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct WideSpSymUb {
    static constexpr uint32_t IN0 = 0x00000U;
    static constexpr uint32_t IN1 = 0x08100U;
    static constexpr uint32_t W0 = 0x10200U;
    static constexpr uint32_t W1 = 0x18300U;
    static constexpr uint32_t W2 = 0x20400U;
    static constexpr uint32_t OUT0 = 0x28500U;
    static constexpr uint32_t OUT1 = 0x2A600U;
    static constexpr uint32_t NMASK = 0x2C700U;
    static constexpr uint32_t BMASK0 = 0x2CB00U;
    static constexpr uint32_t BMASK1 = 0x2CF00U;
    static constexpr uint32_t BTREE0 = 0x2D300U;
    static constexpr uint32_t BTREE1 = 0x2D700U;
    static constexpr uint32_t CMASK = 0x2DB00U;
    static constexpr uint32_t SNEG = 0x2DC00U;
    static constexpr uint32_t CMP = 0x2DD00U;
    static constexpr uint32_t INV0 = 0x2DF00U;
    static constexpr uint32_t ZERO = 0x2E100U;
    static constexpr uint32_t ONE = 0x2E200U;
    static constexpr uint32_t INV1 = 0x2E300U;
    static constexpr uint32_t PRE0 = 0x2E500U;
    static constexpr uint32_t PRE1 = 0x2E700U;
    static constexpr uint32_t SC0 = 0x2E900U;
    static constexpr uint32_t SC1 = 0x2EB00U;
    static constexpr uint32_t ZP0 = 0x2ED00U;
    static constexpr uint32_t ZP1 = 0x2EF00U;
    static constexpr uint32_t T0 = 0x2F100U;
    static constexpr uint32_t T1 = 0x2F400U;
    static constexpr uint32_t T2 = 0x2F700U;
    static constexpr uint32_t T3 = 0x2FA00U;
};

QSC_INLINE void QscWideSpSymPadNormal(
    uint32_t scOff, uint32_t invOff, uint32_t width, uint32_t tileC, bool pitch128, uint64_t m0, uint64_t m1)
{
    if (width >= tileC) { return; }
    if (!pitch128) {
        set_vector_mask(0ULL, ~m0);
        vector_dup(UbF32Dyn(scOff), 1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32Dyn(invOff), 0.0f, 1, 1, 1, 8, 0);
        SetFullMask();
    } else if (width < 64U) {
        set_vector_mask(0ULL, ~m0);
        vector_dup(UbF32Dyn(scOff), 1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32Dyn(invOff), 0.0f, 1, 1, 1, 8, 0);
        SetFullMask();
        vector_dup(UbF32Dyn(scOff + 256U), 1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32Dyn(invOff + 256U), 0.0f, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0ULL, ~m1);
        vector_dup(UbF32Dyn(scOff + 256U), 1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32Dyn(invOff + 256U), 0.0f, 1, 1, 1, 8, 0);
        SetFullMask();
    }
    pipe_barrier(PIPE_V);
}

struct WideSpSymSlot {
    uint32_t inOff; uint32_t outOff; uint32_t bmOff; uint32_t btOff;
    uint32_t invOff; uint32_t preOff; uint32_t scOff; uint32_t zpOff;
};

QSC_INLINE WideSpSymSlot QscWideSpSymGetSlot(uint32_t p)
{
    if (p == 0U) {
        return {WideSpSymUb::IN0, WideSpSymUb::OUT0, WideSpSymUb::BMASK0, WideSpSymUb::BTREE0,
                WideSpSymUb::INV0, WideSpSymUb::PRE0, WideSpSymUb::SC0, WideSpSymUb::ZP0};
    }
    return {WideSpSymUb::IN1, WideSpSymUb::OUT1, WideSpSymUb::BMASK1, WideSpSymUb::BTREE1,
            WideSpSymUb::INV1, WideSpSymUb::PRE1, WideSpSymUb::SC1, WideSpSymUb::ZP1};
}

QSC_INLINE void QscWideSpSymCalibFast(
    QuantArgs args, uint32_t inOff, uint32_t scOff, uint32_t invOff,
    uint8_t nVecsC, uint8_t reps, bool pitch128, bool& needRestoreT3)
{
    vabs(UbF32<WideSpSymUb::W1>(), UbF32Dyn(inOff), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (pitch128) { TreeFoldPitch128Max(WideSpSymUb::W1, args.rows); } else { TreeFoldPitch64Max(WideSpSymUb::W1, args.rows); }
    vcmpvs_gt(UbU8<WideSpSymUb::CMASK>(), UbF32<WideSpSymUb::W1>(), static_cast<float>(TINY_THRESH), nVecsC, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(needRestoreT3, 0)) {
        vector_dup(UbU32<WideSpSymUb::T3>(), 0xFFFFF000U, nVecsC, 1, 1, 8, 0);
        needRestoreT3 = false;
    }
    ExactDivSym4B(scOff, WideSpSymUb::W1, WideSpSymUb::T0, WideSpSymUb::T1, WideSpSymUb::T2, WideSpSymUb::T3,
                  nVecsC, args.qHiF, args.qLoDivF);
    if (args.mode == 3U) {
        vector_dup(UbU32<WideSpSymUb::T3>(), 0x7F800000U, nVecsC, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vand(UbU16<WideSpSymUb::T1>(), UbU16Dyn(scOff), UbU16<WideSpSymUb::T3>(), nVecsC, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmuls(UbF32<WideSpSymUb::T2>(), UbF32<WideSpSymUb::T1>(), args.denomF, nVecsC, 1, 1, 8, 8);
        vmuls(UbF32Dyn(scOff), UbF32<WideSpSymUb::T1>(), 2.0f, nVecsC, 1, 1, 8, 8);
        SetCmpMaskAddr(WideSpSymUb::CMP, WideSpSymUb::CMASK + 64U);
        vcmpv_lt(UbU8Dyn(WideSpSymUb::CMASK + 64U), UbF32<WideSpSymUb::T2>(), UbF32<WideSpSymUb::W1>(), nVecsC, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32<WideSpSymUb::T1>(), nVecsC, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        vector_dup(UbU32<WideSpSymUb::T3>(), 0x7F000000U, nVecsC, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vsub(UbI32Dyn(invOff), UbI32<WideSpSymUb::T3>(), UbI32Dyn(scOff), nVecsC, 1, 1, 1, 8, 8, 8);
        needRestoreT3 = true;
    } else {
        pipe_barrier(PIPE_V);
        vdiv(UbF32Dyn(invOff), UbF32<WideSpSymUb::ONE>(), UbF32Dyn(scOff), nVecsC, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

QSC_INLINE void QscWideSpSymCalibGroup(
    QuantArgs args, uint32_t inOff, uint32_t scOff, uint32_t zpOff, uint32_t invOff, uint32_t preOff,
    uint32_t width, uint8_t nVecsC, uint8_t reps, bool pitch128,
    bool& needRestoreT3, bool& hasNaN, bool& hasTiny, bool& hasZero, float& symThresh)
{
    QscWideSpSymCalibFast(args, inOff, scOff, invOff, nVecsC, reps, pitch128, needRestoreT3);
    uint64_t m0 = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
    uint64_t m1 = (width <= 64U) ? 0ULL : ((width == 128U) ? ~0ULL : ((1ULL << (width - 64U)) - 1ULL));
    const __ubuf__ uint64_t* nm = UbU64<WideSpSymUb::CMASK>();
    bool allNormal = ((nm[0] & m0) == m0) && (!pitch128 || ((nm[1] & m1) == m1));
    hasNaN = false; hasTiny = false; hasZero = false;
    symThresh = static_cast<float>(BOUND_VMUL_VDIV_SYM);
    if (__builtin_expect(allNormal, 1)) {
        QscWideSpSymPadNormal(scOff, invOff, width, args.tileC, pitch128, m0, m1);
    } else {
        CalibWideSpSymCold(inOff, WideSpSymUb::W1, scOff, zpOff, invOff, preOff,
                           WideSpSymUb::T0, WideSpSymUb::T1, WideSpSymUb::T2, WideSpSymUb::T3,
                           WideSpSymUb::ONE, WideSpSymUb::SNEG, WideSpSymUb::NMASK, WideSpSymUb::CMASK, WideSpSymUb::CMP,
                           args.rows, width, nVecsC, reps, args.mode, args.invDenomHi, args.denomF, pitch128,
                           hasNaN, hasTiny, hasZero);
        SetFullMask();
        needRestoreT3 = true;
        symThresh = static_cast<float>(BOUND_VMUL_SYM);
    }
}

QSC_INLINE void QscWideSpSymDrainSlot(
    const __gm__ float* xPtr, __gm__ int8_t* qPtr, QuantArgs args,
    uint32_t prev, uint32_t nVecs, uint32_t prevFirstC, uint32_t prevWidth,
    bool prevHasTiny, bool prevNeedGuard, bool pitch128, bool loadNext, uint32_t nxtC)
{
    WideSpSymSlot sl = QscWideSpSymGetSlot(prev);
    bool didFix = false;
    if (prevNeedGuard && __builtin_expect(ReadWordMapR45(sl.bmOff, sl.btOff, nVecs, (prev == 0U) ? 2U : 3U) != 0ULL, 0)) {
        FixBoundaryWordMapR45(sl.inOff, sl.outOff, sl.bmOff, sl.btOff, sl.scOff, sl.invOff, sl.preOff, sl.zpOff,
                              nVecs, prevWidth, args.mode, args.qmin, args.qmax, prevHasTiny, pitch128, true);
        didFix = true;
    }
    QscWaitFlag2<PIPE_V, PIPE_MTE3>(prev);
    if (__builtin_expect(didFix, 0)) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
    if (pitch128) { StoreRowsPitch128_I8(qPtr + prevFirstC, sl.outOff, args.rows, prevWidth, args.channels); }
    else { StoreRowsPitch64_I8(qPtr + prevFirstC, sl.outOff, args.rows, prevWidth, args.channels); }
    QscSetFlag2<PIPE_MTE3, PIPE_V>(prev);
    QscWaitFlag2<PIPE_V, PIPE_MTE2>(prev);
    if (loadNext) {
        if (__builtin_expect(didFix, 0)) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); }
        uint32_t nxtW = (args.channels - nxtC < args.tileC) ? (args.channels - nxtC) : args.tileC;
        if (pitch128) { LoadRowsPitch128(sl.inOff, xPtr + nxtC, args.rows, nxtW, args.channels); }
        else { LoadRowsPitch64(sl.inOff, xPtr + nxtC, args.rows, nxtW, args.channels); }
        QscSetFlag2<PIPE_MTE2, PIPE_V>(prev);
    }
}

QSC_INLINE void QscWideSpSymInit(
    const __gm__ float* xPtr, QuantArgs args, uint32_t gStart, uint32_t gCount, uint8_t nVecsC, bool pitch128)
{
    SetFullMask();
    uint32_t c0 = gStart * args.tileC;
    uint32_t w0 = (args.channels - c0 < args.tileC) ? (args.channels - c0) : args.tileC;
    if (pitch128) { LoadRowsPitch128(WideSpSymUb::IN0, xPtr + c0, args.rows, w0, args.channels); }
    else { LoadRowsPitch64(WideSpSymUb::IN0, xPtr + c0, args.rows, w0, args.channels); }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (gCount >= 2U) {
        uint32_t c1 = (gStart + 1U) * args.tileC;
        uint32_t w1 = (args.channels - c1 < args.tileC) ? (args.channels - c1) : args.tileC;
        if (pitch128) { LoadRowsPitch128(WideSpSymUb::IN1, xPtr + c1, args.rows, w1, args.channels); }
        else { LoadRowsPitch64(WideSpSymUb::IN1, xPtr + c1, args.rows, w1, args.channels); }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    vector_dup(UbF32<WideSpSymUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideSpSymUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideSpSymUb::SNEG>(), -1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<WideSpSymUb::ZP0>(), 0, nVecsC, 1, 1, 8, 0);
    vector_dup(UbI32<WideSpSymUb::ZP1>(), 0, nVecsC, 1, 1, 8, 0);
    vector_dup(UbU32<WideSpSymUb::T3>(), 0xFFFFF000U, nVecsC, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

QSC_INLINE void QscWideSpSymStoreScaleZp(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, uint32_t scOff, uint32_t zpOff, uint32_t firstC, uint32_t width, uint32_t p)
{
    if (p == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        CopyUbToGmContigB32(sPtr + firstC, scOff, width); CopyUbToGmContigB32(zPtr + firstC, zpOff, width);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        CopyUbToGmContigB32(sPtr + firstC, scOff, width); CopyUbToGmContigB32(zPtr + firstC, zpOff, width);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }
}

QSC_INLINE void QuantWideSpSymBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    uint32_t gStart = 0U; uint32_t gCount = 0U;
    if (!QscPartitionGroups(args.numGroups, gStart, gCount)) { return; }
    bool pitch128 = (args.tileC == 128U);
    uint8_t nVecsC = pitch128 ? 2U : 1U;
    uint32_t nVecs = pitch128 ? (args.rows << 1) : args.rows;
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    QscWideSpSymInit(xPtr, args, gStart, gCount, nVecsC, pitch128);
    bool needRestoreT3 = false; bool prevHasTiny = false; bool prevNeedGuard = false;
    uint32_t prevFirstC = 0U; uint32_t prevWidth = 0U;
    for (uint32_t gi = 0U; gi < gCount; ++gi) {
        uint32_t p = gi & 1U;
        WideSpSymSlot sl = QscWideSpSymGetSlot(p);
        uint32_t firstC = (gStart + gi) * args.tileC;
        uint32_t width = (args.channels - firstC < args.tileC) ? (args.channels - firstC) : args.tileC;
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p);
        QscWaitFlag2<PIPE_MTE3, PIPE_V>(p);
        if (p == 0U) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); } else { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
        bool hasNaN = false; bool hasTiny = false; bool hasZero = false; float symThresh = 0.0f;
        QscWideSpSymCalibGroup(args, sl.inOff, sl.scOff, sl.zpOff, sl.invOff, sl.preOff, width, nVecsC, static_cast<uint8_t>(nVecs), pitch128, needRestoreT3, hasNaN, hasTiny, hasZero, symThresh);
        QscWideSpSymStoreScaleZp(sPtr, zPtr, sl.scOff, sl.zpOff, firstC, width, p);
        if (hasNaN || hasZero) { SetCmpMaskAddr(WideSpSymUb::CMP, WideSpSymUb::NMASK); }
        EncodePitchSymAsyncR45(sl.inOff, WideSpSymUb::W0, WideSpSymUb::W1, WideSpSymUb::W2, sl.outOff, WideSpSymUb::NMASK, sl.bmOff, sl.btOff, WideSpSymUb::ZERO, sl.invOff, sl.preOff, args.rows, args.mode, args.qmin, args.qmax, args.qminF, args.qmaxF, hasNaN, hasTiny, hasZero, pitch128, (p == 0U) ? 2U : 3U, symThresh);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p); QscSetFlag2<PIPE_V, PIPE_MTE3>(p);
        if (gi >= 1U) { QscWideSpSymDrainSlot(xPtr, qPtr, args, 1U - p, nVecs, prevFirstC, prevWidth, prevHasTiny, prevNeedGuard, pitch128, gi + 1U < gCount, (gStart + gi + 1U) * args.tileC); }
        prevFirstC = firstC; prevWidth = width; prevHasTiny = hasTiny; prevNeedGuard = (args.mode != 3U) || hasTiny;
    }
    QscWideSpSymDrainSlot(xPtr, qPtr, args, (gCount - 1U) & 1U, nVecs, prevFirstC, prevWidth, prevHasTiny, prevNeedGuard, pitch128, false, 0U);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_MTE3);
}

struct WideSpAsymUb {
    static constexpr uint32_t IN0 = 0x00000U;
    static constexpr uint32_t IN1 = 0x08400U;
    static constexpr uint32_t W0 = 0x10700U;
    static constexpr uint32_t W1 = 0x18800U;
    static constexpr uint32_t OUT0 = 0x20B00U;
    static constexpr uint32_t OUT1 = 0x22C00U;
    static constexpr uint32_t NMASK = 0x24D00U;
    static constexpr uint32_t BMASK = 0x25100U;
    static constexpr uint32_t BTREE = 0x25500U;
    static constexpr uint32_t CMASK = 0x25900U;
    static constexpr uint32_t ZERO = 0x25A00U;
    static constexpr uint32_t ONE = 0x25B00U;
    static constexpr uint32_t SPOS = 0x25C00U;
    static constexpr uint32_t SNEG = 0x25D00U;
    static constexpr uint32_t INV = 0x25E00U;
    static constexpr uint32_t PRE = 0x25F00U;
    static constexpr uint32_t ZPF = 0x26000U;
    static constexpr uint32_t SC0 = 0x26100U;
    static constexpr uint32_t SC1 = 0x26200U;
    static constexpr uint32_t ZP0 = 0x26300U;
    static constexpr uint32_t ZP1 = 0x26400U;
    static constexpr uint32_t CMP = 0x26500U;
    static constexpr uint32_t T0 = 0x26800U;
    static constexpr uint32_t T1 = 0x26B00U;
    static constexpr uint32_t T2 = 0x26C00U;
    static constexpr uint32_t T3 = 0x26F00U;
};

QSC_INLINE void QscWideSpAsymProcessGroup(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qPtr,
    QuantArgs args, uint32_t gStart, uint32_t gCount, uint32_t gi)
{
    uint32_t p = gi & 1U;
    uint32_t inOff = (p == 0U) ? WideSpAsymUb::IN0 : WideSpAsymUb::IN1;
    uint32_t outOff = (p == 0U) ? WideSpAsymUb::OUT0 : WideSpAsymUb::OUT1;
    uint32_t scOff = (p == 0U) ? WideSpAsymUb::SC0 : WideSpAsymUb::SC1;
    uint32_t zpOff = (p == 0U) ? WideSpAsymUb::ZP0 : WideSpAsymUb::ZP1;
    uint32_t firstC = (gStart + gi) * args.tileC;
    uint32_t width = (args.channels - firstC < args.tileC) ? (args.channels - firstC) : args.tileC;
    if (gi + 1U < gCount) {
        uint32_t np = 1U - p;
        uint32_t nxtC = (gStart + gi + 1U) * args.tileC;
        uint32_t nxtW = (args.channels - nxtC < args.tileC) ? (args.channels - nxtC) : args.tileC;
        if (np == 0U) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); } else { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
        LoadRowsPitch64((np == 0U) ? WideSpAsymUb::IN0 : WideSpAsymUb::IN1, xPtr + nxtC, args.rows, nxtW, args.channels);
        if (np == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
    }
    if (p == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
    uint8_t reps = static_cast<uint8_t>(args.rows);
    SetCmpMaskAddr(WideSpAsymUb::CMP, WideSpAsymUb::NMASK);
    vcmpv_eq(UbU8<WideSpAsymUb::NMASK>(), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsel(UbF32<WideSpAsymUb::W0>(), UbF32Dyn(inOff), UbF32<WideSpAsymUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32<WideSpAsymUb::W1>(), UbF32Dyn(inOff), UbF32<WideSpAsymUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
    TreeFoldPitch64Min(WideSpAsymUb::W0, args.rows); TreeFoldPitch64Max(WideSpAsymUb::W1, args.rows);
    if (p == 0U) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); } else { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
    bool hasTiny = false; bool hasZero = false;
    CalibVec64Asym(WideSpAsymUb::W0, WideSpAsymUb::W1, scOff, zpOff, WideSpAsymUb::ZPF, WideSpAsymUb::INV, WideSpAsymUb::PRE,
                   WideSpAsymUb::T0, WideSpAsymUb::T1, WideSpAsymUb::T2, WideSpAsymUb::T3, WideSpAsymUb::ZERO,
                   WideSpAsymUb::ONE, WideSpAsymUb::CMASK, WideSpAsymUb::CMP, width, args.qmin, args.qmax,
                   args.invDenomHi, args.denomF, args.qminF, args.qmaxF, hasTiny, hasZero);
    if (p == 0U) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); CopyUbToGmContigB32(sPtr + firstC, scOff, width); CopyUbToGmContigB32(zPtr + firstC, zpOff, width); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
    else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); CopyUbToGmContigB32(sPtr + firstC, scOff, width); CopyUbToGmContigB32(zPtr + firstC, zpOff, width); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
    SetCmpMaskAddr(WideSpAsymUb::CMP, WideSpAsymUb::NMASK);
    EncodePitchTileV4(inOff, WideSpAsymUb::W0, WideSpAsymUb::W1, outOff, WideSpAsymUb::NMASK, WideSpAsymUb::BMASK, WideSpAsymUb::BTREE,
                      WideSpAsymUb::ZERO, WideSpAsymUb::INV, WideSpAsymUb::PRE, WideSpAsymUb::ZPF, zpOff, scOff,
                      args.rows, width, 1U, args.qmin, args.qmax, args.qminF, args.qmaxF, false, true, hasTiny, hasZero, false);
    QscPitch64DbStoreTile(qPtr, outOff, 0U, args.rows, args.channels, firstC, width, p);
}

QSC_INLINE void QuantWideSpAsymBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    uint32_t gStart = 0U; uint32_t gCount = 0U;
    if (!QscPartitionGroups(args.numGroups, gStart, gCount)) { return; }
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    SetFullMask();
    uint32_t c0 = gStart * args.tileC;
    LoadRowsPitch64(WideSpAsymUb::IN0, xPtr + c0, args.rows, (args.channels - c0 < args.tileC) ? (args.channels - c0) : args.tileC, args.channels);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vector_dup(UbF32<WideSpAsymUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideSpAsymUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideSpAsymUb::SPOS>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideSpAsymUb::SNEG>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    for (uint32_t gi = 0U; gi < gCount; ++gi) {
        QscWideSpAsymProcessGroup(xPtr, sPtr, zPtr, qPtr, args, gStart, gCount, gi);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace QuantV4
#endif

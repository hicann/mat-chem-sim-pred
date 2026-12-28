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

#include "qsc_encode_pitch.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE void QscRepeatGeneralC(uint32_t dstOff, uint32_t srcOff, uint32_t N, uint32_t C)
{
    uint32_t period = RowAlignUnit(C) * C;
    uint32_t initLen = (period < N) ? period : N;
    __ubuf__ float* sP = UbF32Dyn(srcOff);
    __ubuf__ float* dP = UbF32Dyn(dstOff);
    for (uint32_t i = 0U; i < initLen; ++i) {
        dP[i] = sP[i % C];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    uint32_t filled = initLen;
    while (filled < N) {
        uint32_t chunk = (N - filled < filled) ? (N - filled) : filled;
        vadds(UbF32Dyn(dstOff + (filled << 2)), UbF32Dyn(dstOff), 0.0f,
              static_cast<uint8_t>((chunk + 63U) >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        filled += chunk;
    }
}

QSC_INLINE void QscPackedPrepParams(
    uint32_t w1Off, uint32_t w2Off, uint32_t invVecOff, uint32_t preVecOff, uint32_t zpVecOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t N, uint32_t C, uint32_t mode, bool div64, bool hasTiny,
    uint32_t& invSrc, uint32_t& preSrc, uint8_t& invRep)
{
    if (div64) {
        ReplicateAnyPow2InV(invVecOff, t0Off, t1Off, t2Off, cmaskOff, cmpSlotOff, C);
        if (hasTiny) {
            ReplicateAnyPow2InV(preVecOff, t0Off, t1Off, t2Off, cmaskOff, cmpSlotOff, C);
        }
        if (mode == 1U) {
            ReplicateAnyPow2InV(zpVecOff, t0Off, t1Off, t2Off, cmaskOff, cmpSlotOff, C);
        }
        return;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    QscRepeatGeneralC(w1Off, invVecOff, N, C);
    if (hasTiny) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        QscRepeatGeneralC(w2Off, preVecOff, N, C);
    }
    invSrc = w1Off;
    preSrc = w2Off;
    invRep = 8;
}

QSC_INLINE void QscPackedGuardEmit(
    uint32_t w0Off, uint32_t w2Off, uint32_t bMaskOff, uint32_t bTreeOff,
    uint32_t repsU, uint8_t reps, uint32_t mode)
{
    vsub(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(w2Off), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(UbU8Dyn(bMaskOff), UbF32Dyn(w0Off),
              (mode == 1U) ? static_cast<float>(BOUND_VMUL_ASYM) : static_cast<float>(BOUND_VMUL_SYM),
              reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    EmitAnyBitGeneric(bMaskOff, bTreeOff, repsU);
}

QSC_INLINE void QscPackedFinalizeEmit(
    uint32_t xOff, uint32_t w0Off, uint32_t w2Off, uint32_t outOff,
    uint32_t bMaskOff, uint32_t bTreeOff, uint32_t zeroVecOff, uint32_t zpVecOff,
    uint32_t zpiOff, uint32_t scaleArrOff, uint32_t N, uint32_t C, uint32_t repsU,
    uint8_t reps, uint8_t reps16, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool div64, bool needGuard)
{
    if (mode == 1U) {
        uint32_t zpSrc = zpVecOff;
        uint8_t zpRep = 0;
        if (!div64) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            QscRepeatGeneralC(w0Off, zpVecOff, N, C);
            zpSrc = w0Off;
            zpRep = 8;
        }
        vadd(UbF32Dyn(w2Off), UbF32Dyn(w2Off), UbF32Dyn(zpSrc), reps, 1, 1, 1, 8, 8, zpRep);
        pipe_barrier(PIPE_V);
        vmaxs(UbF32Dyn(w2Off), UbF32Dyn(w2Off), qminF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(w2Off), UbF32Dyn(w2Off), qmaxF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (mode == 1U || qmin > 0) {
        vsel(UbF32Dyn(w2Off), UbF32Dyn(w2Off), UbF32Dyn(zeroVecOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    vconv_f322f16r(UbF16Dyn(w0Off), UbF32Dyn(w2Off), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w0Off), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    if (needGuard && __builtin_expect(ReadAnyBitGeneric(bMaskOff, bTreeOff, repsU) != 0ULL, 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        FixBoundaryPackedDirectI8Cold(xOff, outOff, bMaskOff, bTreeOff, scaleArrOff, zpiOff,
                                      N, C, mode, qmin, qmax, div64);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        SetFullMask();
    }
}

QSC_INLINE void QscPackedMulAndClamp(
    uint32_t xOff, uint32_t w0Off, uint32_t w2Off, uint32_t nMaskOff, uint32_t zeroVecOff,
    uint32_t invSrc, uint32_t preSrc, uint32_t cmpSlotOff,
    uint8_t reps, uint8_t invRep, uint32_t mode, float qminF, float qmaxF, bool hasTiny, bool hasZero)
{
    SetCmpMaskAddr(cmpSlotOff, nMaskOff);
    vmul(UbF32Dyn(w0Off), UbF32Dyn(xOff), UbF32Dyn(hasTiny ? preSrc : invSrc), reps, 1, 1, 1, 8, 8, invRep);
    if (hasTiny) {
        pipe_barrier(PIPE_V);
        vmul(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(invSrc), reps, 1, 1, 1, 8, 8, invRep);
    }
    pipe_barrier(PIPE_V);
    if (hasZero) {
        vcmpv_eq(UbU8Dyn(nMaskOff), UbF32Dyn(w0Off), UbF32Dyn(w0Off), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsel(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(zeroVecOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), (mode != 1U) ? qminF : -260.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32Dyn(w0Off), UbF32Dyn(w0Off), (mode != 1U) ? qmaxF : 260.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32Dyn(w2Off), UbF32Dyn(w0Off), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void EncodePackedGeneralInUB(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off, uint32_t w2Off,
    uint32_t outOff, uint32_t nMaskOff, uint32_t bMaskOff, uint32_t bTreeOff,
    uint32_t zeroVecOff, uint32_t invVecOff, uint32_t preVecOff,
    uint32_t zpVecOff, uint32_t zpiOff, uint32_t scaleArrOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t rows, uint32_t C, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool hasTiny, bool hasZero)
{
    if (C == 0U) {
        return;
    }
    uint32_t N = rows * C;
    uint32_t repsU = (N + 63U) >> 6;
    uint8_t reps = static_cast<uint8_t>(repsU);
    uint8_t reps16 = static_cast<uint8_t>((N + 127U) >> 7);
    bool div64 = (C <= 64U) && ((64U % C) == 0U);
    uint32_t invSrc = invVecOff;
    uint32_t preSrc = preVecOff;
    uint8_t invRep = 0;
    QscPackedPrepParams(w1Off, w2Off, invVecOff, preVecOff, zpVecOff, t0Off, t1Off, t2Off,
                        cmaskOff, cmpSlotOff, N, C, mode, div64, hasTiny, invSrc, preSrc, invRep);
    QscPackedMulAndClamp(xOff, w0Off, w2Off, nMaskOff, zeroVecOff, invSrc, preSrc, cmpSlotOff,
                         reps, invRep, mode, qminF, qmaxF, hasTiny, hasZero);
    bool needGuard = (mode != 3U) || hasTiny;
    if (needGuard) {
        QscPackedGuardEmit(w0Off, w2Off, bMaskOff, bTreeOff, repsU, reps, mode);
    }
    QscPackedFinalizeEmit(xOff, w0Off, w2Off, outOff, bMaskOff, bTreeOff, zeroVecOff, zpVecOff,
                          zpiOff, scaleArrOff, N, C, repsU, reps, reps16, mode, qmin, qmax,
                          qminF, qmaxF, div64, needGuard);
}

QSC_INLINE void QscPitch64DbStoreTile(
    __gm__ int8_t* qPtr, uint32_t outOff, uint32_t r0, uint32_t nr,
    uint32_t C, uint32_t firstC, uint32_t width, uint32_t p)
{
    if (p == 0U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreRowsPitch64_I8(qPtr + static_cast<uint64_t>(r0) * C + firstC, outOff, nr, width, C);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        StoreRowsPitch64_I8(qPtr + static_cast<uint64_t>(r0) * C + firstC, outOff, nr, width, C);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

QSC_INLINE void QscPass2Pitch64DbEncode(
    const __gm__ float* xPtr, __gm__ int8_t* qPtr,
    uint32_t in0, uint32_t in1, uint32_t w0, uint32_t w1, uint32_t out0, uint32_t out1,
    uint32_t nmask, uint32_t bmask, uint32_t btree,
    uint32_t zeroOff, uint32_t invOff, uint32_t preOff, uint32_t zpfOff, uint32_t zpiOff, uint32_t scOff,
    uint32_t R, uint32_t C, uint32_t firstC, uint32_t width, uint32_t mode,
    int32_t qmin, int32_t qmax, float qminF, float qmaxF, bool hasNaN, bool hasTiny, bool hasZero)
{
    constexpr uint32_t r2Tile = 128U;
    uint32_t nTiles2 = (R + r2Tile - 1U) / r2Tile;
    LoadRowsPitch64(in0, xPtr + firstC, (R < r2Tile) ? R : r2Tile, width, C);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    for (uint32_t ti = 0U; ti < nTiles2; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t r0 = ti * r2Tile;
        uint32_t nr = (R - r0 < r2Tile) ? (R - r0) : r2Tile;
        if (ti + 1U < nTiles2) {
            uint32_t np = 1U - p;
            uint32_t nrNxt = (R - (r0 + r2Tile) < r2Tile) ? (R - (r0 + r2Tile)) : r2Tile;
            if (np == 0U) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); } else { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
            LoadRowsPitch64((np == 0U) ? in0 : in1, xPtr + static_cast<uint64_t>(r0 + r2Tile) * C + firstC, nrNxt, width, C);
            if (np == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        }
        if (p == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        EncodePitchTileV4((p == 0U) ? in0 : in1, w0, w1, (p == 0U) ? out0 : out1, nmask, bmask, btree,
                          zeroOff, invOff, preOff, zpfOff, zpiOff, scOff,
                          nr, width, mode, qmin, qmax, qminF, qmaxF, hasNaN, hasNaN, hasTiny, hasZero, false);
        QscPitch64DbStoreTile(qPtr, (p == 0U) ? out0 : out1, r0, nr, C, firstC, width, p);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace QuantV4
#endif

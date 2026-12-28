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

#include "qsc_boundary_fix.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE void ExactDivSym4B(
    uint32_t scOff, uint32_t rOff, uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint8_t nVecs, float qHiF, float qLoDivF)
{
    vand(UbU16Dyn(t1Off), UbU16Dyn(rOff), UbU16Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t2Off), UbF32Dyn(rOff), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32Dyn(scOff), UbF32Dyn(t1Off), qHiF, nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t1Off), UbF32Dyn(t2Off), qHiF, nVecs, 1, 1, 8, 8);
    vmuls(UbF32Dyn(t0Off), UbF32Dyn(rOff), qLoDivF, nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(t2Off), UbF32Dyn(t1Off), UbF32Dyn(t0Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(t2Off), nVecs, 1, 1, 1, 8, 8, 8);
}

QSC_INLINE void RefineInvDekker(
    uint32_t offInv, uint32_t offScale, uint32_t offOne,
    uint32_t offT0, uint32_t offT1, uint32_t offT2, uint32_t offT3, uint32_t offPre,
    uint8_t nVecsC)
{
    vand(UbU16Dyn(offT0), UbU16Dyn(offScale), UbU16Dyn(offT3), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(offT1), UbF32Dyn(offScale), UbF32Dyn(offT0), nVecsC, 1, 1, 1, 8, 8, 8);
    vand(UbU16Dyn(offT2), UbU16Dyn(offInv), UbU16Dyn(offT3), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(offPre), UbF32Dyn(offInv), UbF32Dyn(offT2), nVecsC, 1, 1, 1, 8, 8, 8);
    vmul(UbF32Dyn(offT3), UbF32Dyn(offT0), UbF32Dyn(offT2), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(offT3), UbF32Dyn(offOne), UbF32Dyn(offT3), nVecsC, 1, 1, 1, 8, 0, 8);
    vmul(UbF32Dyn(offT0), UbF32Dyn(offT0), UbF32Dyn(offPre), nVecsC, 1, 1, 1, 8, 8, 8);
    vmul(UbF32Dyn(offT2), UbF32Dyn(offT1), UbF32Dyn(offT2), nVecsC, 1, 1, 1, 8, 8, 8);
    vmul(UbF32Dyn(offT1), UbF32Dyn(offT1), UbF32Dyn(offPre), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(offT0), UbF32Dyn(offT0), UbF32Dyn(offT2), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(offT3), UbF32Dyn(offT3), UbF32Dyn(offT0), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(offT3), UbF32Dyn(offT3), UbF32Dyn(offT1), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32Dyn(offT3), UbF32Dyn(offInv), UbF32Dyn(offT3), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(offInv), UbF32Dyn(offInv), UbF32Dyn(offT3), nVecsC, 1, 1, 1, 8, 8, 8);
}

QSC_INLINE void QscSymDivNewton(
    uint32_t outOff, uint32_t scOff, uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint8_t nVecs, float invDenomHi, float denomF)
{
    vmuls(UbF32Dyn(scOff), UbF32Dyn(t0Off), invDenomHi, nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16Dyn(t1Off), UbU16Dyn(scOff), UbU16Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t2Off), UbF32Dyn(scOff), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t1Off), UbF32Dyn(t1Off), denomF, nVecs, 1, 1, 8, 8);
    vmuls(UbF32Dyn(t2Off), UbF32Dyn(t2Off), denomF, nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t1Off), UbF32Dyn(t0Off), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t1Off), UbF32Dyn(t1Off), UbF32Dyn(t2Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t1Off), UbF32Dyn(t1Off), invDenomHi, nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(outOff), UbF32Dyn(scOff), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPadTailVec(uint32_t bufOff, float padVal, uint32_t width, uint8_t nVecs)
{
    if (nVecs == 1U && width < 64U) {
        set_vector_mask(0ULL, ~((1ULL << width) - 1ULL));
        vector_dup(UbF32Dyn(bufOff), padVal, 1, 1, 1, 8, 0);
        SetFullMask();
        pipe_barrier(PIPE_V);
    } else if (nVecs == 2U && width < 128U) {
        if (width < 64U) {
            set_vector_mask(0ULL, ~((1ULL << width) - 1ULL));
            vector_dup(UbF32Dyn(bufOff), padVal, 1, 1, 1, 8, 0);
            SetFullMask();
            vector_dup(UbF32Dyn(bufOff + 256U), padVal, 1, 1, 1, 8, 0);
        } else {
            set_vector_mask(0ULL, ~((1ULL << (width - 64U)) - 1ULL));
            vector_dup(UbF32Dyn(bufOff + 256U), padVal, 1, 1, 1, 8, 0);
            SetFullMask();
        }
        pipe_barrier(PIPE_V);
    }
}

QUANT_NOINLINE void FixSymTinyReciprocalCold(uint32_t scOff, uint32_t invOff, uint32_t preOff, uint32_t width)
{
    const __ubuf__ float* scales = UbF32Dyn(scOff);
    __ubuf__ float* inverse = UbF32Dyn(invOff);
    __ubuf__ float* prescale = UbF32Dyn(preOff);
    for (uint32_t c = 0U; c < width; ++c) {
        float sc = scales[c];
        if (sc < TINY_THRESH) {
            prescale[c] = PRE_MUL_F32;
            inverse[c] = (sc == 0.0f) ? BitsToFloat(0x7F800000U) : (1.0f / (sc * PRE_MUL_F32));
        }
    }
}

QSC_INLINE void QscSymPreparePreScaled(
    uint32_t hiOff, uint32_t t0Off, uint32_t t3Off, uint32_t tMaskOff, uint32_t cmpSlotOff, uint8_t nVecs)
{
    vector_dup(UbU32Dyn(t3Off), 0xFFFFF000U, nVecs, 1, 1, 8, 0);
    vcmpvs_lt(UbU8Dyn(tMaskOff), UbF32Dyn(hiOff), static_cast<float>(TINY_THRESH), nVecs, 1, 1, 8, 8);
    vmuls(UbF32Dyn(t0Off), UbF32Dyn(hiOff), static_cast<float>(PRE_MUL_F32), nVecs, 1, 1, 8, 8);
    SetCmpMaskAddr(cmpSlotOff, tMaskOff);
    vsel(UbF32Dyn(t0Off), UbF32Dyn(t0Off), UbF32Dyn(hiOff), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
}

QSC_INLINE void CalibVecSymZeroStall(
    uint32_t hiOff, uint32_t scOff, uint32_t zpiOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, uint8_t nVecs, float invDenomHi, float denomF)
{
    QscSymPreparePreScaled(hiOff, t0Off, t3Off, cmaskOff + 64U, cmpSlotOff, nVecs);
    pipe_barrier(PIPE_V);
    QscSymDivNewton(scOff, scOff, t0Off, t1Off, t2Off, t3Off, nVecs, invDenomHi, denomF);
    vmuls(UbF32Dyn(t0Off), UbF32Dyn(scOff), static_cast<float>(PRE_INV_F32), nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(t0Off), UbF32Dyn(scOff), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vcmpvs_gt(UbU8Dyn(cmaskOff), UbF32Dyn(hiOff), 0.0f, nVecs, 1, 1, 8, 8);
    vector_dup(UbI32Dyn(zpiOff), 0, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    QscPadTailVec(scOff, 1.0f, width, nVecs);
}

QSC_INLINE void QscCalibM3Finish(
    uint32_t hiOff, uint32_t scOff, uint32_t zpiOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, uint8_t nVecs, float denomF)
{
    vector_dup(UbU32Dyn(t3Off), 0x7F800000U, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vand(UbU16Dyn(t1Off), UbU16Dyn(scOff), UbU16Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t2Off), UbF32Dyn(t1Off), denomF, nVecs, 1, 1, 8, 8);
    vmuls(UbF32Dyn(scOff), UbF32Dyn(t1Off), 2.0f, nVecs, 1, 1, 8, 8);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vcmpv_lt(UbU8Dyn(cmaskOff), UbF32Dyn(t2Off), UbF32Dyn(t0Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(t1Off), UbF32Dyn(scOff), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vector_dup(UbU32Dyn(t3Off), 0x7F000000U, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsub(UbI32Dyn(invOff), UbI32Dyn(t3Off), UbI32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32Dyn(t0Off), UbF32Dyn(t1Off), static_cast<float>(PRE_INV_F32), nVecs, 1, 1, 8, 8);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff + 64U);
    vsel(UbF32Dyn(scOff), UbF32Dyn(t0Off), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vcmpvs_gt(UbU8Dyn(cmaskOff), UbF32Dyn(hiOff), 0.0f, nVecs, 1, 1, 8, 8);
    vector_dup(UbI32Dyn(zpiOff), 0, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32Dyn(invOff), UbF32Dyn(invOff), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32Dyn(preOff), UbF32Dyn(preOff), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8Dyn(cmaskOff), UbF32Dyn(scOff), 0.0f, nVecs, 1, 1, 8, 8);
    vector_dup(UbU32Dyn(t3Off), 0x7F800000U, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(invOff), UbF32Dyn(t3Off), UbF32Dyn(invOff), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    QscPadTailVec(invOff, 0.0f, width, nVecs);
    QscPadTailVec(preOff, 1.0f, width, nVecs);
    QscPadTailVec(scOff, 1.0f, width, nVecs);
}

QSC_INLINE void CalibVecM3ZeroStall(
    uint32_t hiOff, uint32_t scOff, uint32_t zpiOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, uint8_t nVecs, float invDenomHi, float denomF)
{
    QscSymPreparePreScaled(hiOff, t0Off, t3Off, cmaskOff + 64U, cmpSlotOff, nVecs);
    vector_dup(UbF32Dyn(t1Off), static_cast<float>(PRE_MUL_F32), nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(preOff), UbF32Dyn(t1Off), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    QscSymDivNewton(scOff, scOff, t0Off, t1Off, t2Off, t3Off, nVecs, invDenomHi, denomF);
    QscCalibM3Finish(hiOff, scOff, zpiOff, invOff, preOff, t0Off, t1Off, t2Off, t3Off,
                     oneOff, cmaskOff, cmpSlotOff, width, nVecs, denomF);
}

QSC_INLINE void QscSymFixTinyPre(
    uint32_t hiOff, uint32_t scOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t3Off, uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, uint8_t nVecs)
{
    vector_dup(UbF32Dyn(t0Off), static_cast<float>(PRE_MUL_F32), nVecs, 1, 1, 8, 0);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff + 64U);
    vsel(UbF32Dyn(preOff), UbF32Dyn(t0Off), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vcmpvs_gt(UbU8Dyn(cmaskOff), UbF32Dyn(hiOff), 0.0f, nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(preOff), UbF32Dyn(preOff), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8Dyn(cmaskOff), UbF32Dyn(scOff), 0.0f, nVecs, 1, 1, 8, 8);
    vector_dup(UbU32Dyn(t3Off), 0x7F800000U, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(invOff), UbF32Dyn(t3Off), UbF32Dyn(invOff), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    FixSymTinyReciprocalCold(scOff, invOff, preOff, width);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

QSC_INLINE void QscSymInvRefineAndTinyFix(
    uint32_t hiOff, uint32_t scOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, uint8_t nVecs, bool& hasTiny, bool& hasZero)
{
    vcmpvs_lt(UbU8Dyn(cmaskOff), UbF32Dyn(scOff), static_cast<float>(TINY_THRESH), nVecs, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vdiv(UbF32Dyn(invOff), UbF32Dyn(oneOff), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16Dyn(t0Off), UbU16Dyn(t1Off), UbU16Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    vand(UbU16Dyn(t2Off), UbU16Dyn(invOff), UbU16Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t1Off), UbF32Dyn(t1Off), UbF32Dyn(t0Off), nVecs, 1, 1, 1, 8, 8, 8);
    vsub(UbF32Dyn(t3Off), UbF32Dyn(invOff), UbF32Dyn(t2Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32Dyn(preOff), UbF32Dyn(t0Off), UbF32Dyn(t2Off), nVecs, 1, 1, 1, 8, 8, 8);
    vmul(UbF32Dyn(t0Off), UbF32Dyn(t0Off), UbF32Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    vmul(UbF32Dyn(t2Off), UbF32Dyn(t1Off), UbF32Dyn(t2Off), nVecs, 1, 1, 1, 8, 8, 8);
    vmul(UbF32Dyn(t1Off), UbF32Dyn(t1Off), UbF32Dyn(t3Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(preOff), UbF32Dyn(oneOff), UbF32Dyn(preOff), nVecs, 1, 1, 1, 8, 0, 8);
    vadd(UbF32Dyn(t0Off), UbF32Dyn(t0Off), UbF32Dyn(t2Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(preOff), UbF32Dyn(preOff), UbF32Dyn(t0Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(preOff), UbF32Dyn(preOff), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32Dyn(preOff), UbF32Dyn(invOff), UbF32Dyn(preOff), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(invOff), UbF32Dyn(invOff), UbF32Dyn(preOff), nVecs, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    QscPadTailVec(invOff, 0.0f, width, nVecs);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t tinyBits = 0ULL;
    for (uint32_t vi = 0U; vi < nVecs; ++vi) {
        tinyBits |= UbU64Dyn(cmaskOff)[vi];
    }
    if (__builtin_expect(tinyBits != 0ULL, 0)) {
        hasTiny = true;
        hasZero = true;
        QscSymFixTinyPre(hiOff, scOff, invOff, preOff, t0Off, t3Off, oneOff, cmaskOff, cmpSlotOff, width, nVecs);
    }
}

QSC_INLINE void CalibVecSymWithInv(
    uint32_t hiOff, uint32_t scOff, uint32_t zpiOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, uint8_t nVecs, uint32_t mode, float invDenomHi, float denomF,
    bool& hasTiny, bool& hasZero)
{
    hasTiny = false;
    hasZero = false;
    if (mode == 3U) {
        CalibVecM3ZeroStall(hiOff, scOff, zpiOff, invOff, preOff, t0Off, t1Off, t2Off, t3Off,
                            oneOff, cmaskOff, cmpSlotOff, width, nVecs, invDenomHi, denomF);
        vcmpvs_lt(UbU8Dyn(cmaskOff), UbF32Dyn(scOff), static_cast<float>(TINY_THRESH), nVecs, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint64_t tb = 0ULL;
        for (uint32_t vi = 0U; vi < nVecs; ++vi) {
            tb |= UbU64Dyn(cmaskOff)[vi];
        }
        if (__builtin_expect(tb != 0ULL, 0)) {
            hasTiny = true;
            hasZero = true;
        }
        return;
    }
    QscSymPreparePreScaled(hiOff, t0Off, t3Off, cmaskOff + 64U, cmpSlotOff, nVecs);
    pipe_barrier(PIPE_V);
    QscSymDivNewton(t1Off, scOff, t0Off, t1Off, t2Off, t3Off, nVecs, invDenomHi, denomF);
    vmuls(UbF32Dyn(t0Off), UbF32Dyn(t1Off), static_cast<float>(PRE_INV_F32), nVecs, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(t0Off), UbF32Dyn(t1Off), nVecs, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vcmpvs_gt(UbU8Dyn(cmaskOff), UbF32Dyn(hiOff), 0.0f, nVecs, 1, 1, 8, 8);
    vector_dup(UbI32Dyn(zpiOff), 0, nVecs, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32Dyn(t1Off), UbF32Dyn(t1Off), UbF32Dyn(oneOff), nVecs, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    QscPadTailVec(scOff, 1.0f, width, nVecs);
    QscPadTailVec(t1Off, 1.0f, width, nVecs);
    QscSymInvRefineAndTinyFix(hiOff, scOff, invOff, preOff, t0Off, t1Off, t2Off, t3Off,
                              oneOff, cmaskOff, cmpSlotOff, width, nVecs, hasTiny, hasZero);
}

}  // namespace QuantV4
#endif

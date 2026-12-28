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

#include "qsc_calib.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QUANT_NOINLINE void FixCalibColdScalar(
    uint32_t loOff, uint32_t hiOff, uint32_t scOff, uint32_t zpiOff,
    uint32_t zpfOff, uint32_t invOff, uint32_t preOff,
    uint32_t width, uint32_t mode, int32_t qmin, int32_t qmax,
    uint64_t fixMask, bool& hasTiny, bool& hasZero)
{
    const __ubuf__ float* loP = UbF32Dyn(loOff);
    const __ubuf__ float* hiP = UbF32Dyn(hiOff);
    __ubuf__ float* scP = UbF32Dyn(scOff);
    __ubuf__ int32_t* zpiP = UbI32Dyn(zpiOff);
    __ubuf__ float* zpfP = UbF32Dyn(zpfOff);
    __ubuf__ float* invP = UbF32Dyn(invOff);
    __ubuf__ float* preP = UbF32Dyn(preOff);
    while (fixMask != 0ULL) {
        uint32_t c = Ctz64Fast(fixMask);
        fixMask &= (fixMask - 1ULL);
        if (c >= width) {
            break;
        }
        float sc = 1.0f;
        int32_t z = 0;
        if (mode == 1U) {
            CalibChannelScalarCold(loP[c] == SENTINEL_POS, loP[c], hiP[c], 0ULL, 1U, qmin, qmax, sc, z);
        } else {
            CalibChannelScalarCold(hiP[c] < 0.0f, 0.0f, hiP[c], 0ULL, mode, qmin, qmax, sc, z);
        }
        scP[c] = sc;
        zpiP[c] = z;
        zpfP[c] = static_cast<float>(z);
        if (sc == 0.0f) {
            hasTiny = true;
            hasZero = true;
            preP[c] = PRE_MUL_F32;
            invP[c] = BitsToFloat(0x7F800000U);
        } else if (sc < TINY_THRESH) {
            hasTiny = true;
            preP[c] = PRE_MUL_F32;
            invP[c] = 1.0f / (sc * PRE_MUL_F32);
        } else {
            preP[c] = 1.0f;
            invP[c] = 1.0f / sc;
        }
    }
}

QSC_INLINE void QscAsymScaleStage(
    uint32_t loOff, uint32_t hiOff, uint32_t scOff, uint32_t zpfOff, uint32_t invOff,
    uint32_t preOff, uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff, float invDenomHi, float denomF)
{
    vector_dup(UbF32Dyn(preOff), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbU32Dyn(t3Off), 0xFFFFF000U, 1, 1, 1, 8, 0);
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vmins(UbF32Dyn(t0Off), UbF32Dyn(loOff), 0.0f, 1, 1, 1, 8, 8);
    vmaxs(UbF32Dyn(t1Off), UbF32Dyn(hiOff), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t2Off), UbF32Dyn(t0Off), -1.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32Dyn(scOff), UbF32Dyn(t1Off), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8);
    vmin(UbF32Dyn(invOff), UbF32Dyn(t1Off), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(t1Off), UbF32Dyn(scOff), UbF32Dyn(invOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t2Off), UbF32Dyn(t1Off), UbF32Dyn(scOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t2Off), UbF32Dyn(invOff), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32Dyn(scOff), UbF32Dyn(t1Off), invDenomHi, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16Dyn(invOff), UbU16Dyn(scOff), UbU16Dyn(t3Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(zpfOff), UbF32Dyn(scOff), UbF32Dyn(invOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(invOff), UbF32Dyn(invOff), denomF, 1, 1, 1, 8, 8);
    vmuls(UbF32Dyn(zpfOff), UbF32Dyn(zpfOff), denomF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(invOff), UbF32Dyn(t1Off), UbF32Dyn(invOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(invOff), UbF32Dyn(invOff), UbF32Dyn(zpfOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(invOff), UbF32Dyn(invOff), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(invOff), UbF32Dyn(invOff), invDenomHi, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(invOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8Dyn(cmaskOff), UbF32Dyn(t1Off), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(oneOff), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscAsymZpCompute(
    uint32_t loOff, uint32_t scOff, uint32_t zpiOff, uint32_t zpfOff, uint32_t invOff,
    uint32_t t0Off, uint32_t t2Off, uint32_t t3Off, uint32_t zeroOff, uint32_t oneOff,
    uint32_t cmaskOff, float qminF, float qmaxF)
{
    vcmpvs_lt(UbU8Dyn(cmaskOff), UbF32Dyn(loOff), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(scOff), UbF32Dyn(scOff), UbF32Dyn(oneOff), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vdiv(UbF32Dyn(invOff), UbF32Dyn(oneOff), UbF32Dyn(scOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32Dyn(t2Off), UbF32Dyn(t0Off), UbF32Dyn(invOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t2Off), UbF32Dyn(t2Off), -1.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32Dyn(t2Off), UbF32Dyn(t2Off), qminF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32Dyn(t3Off), UbF32Dyn(t2Off), qminF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32Dyn(t3Off), UbF32Dyn(t3Off), qmaxF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(t3Off), UbF32Dyn(t3Off), UbF32Dyn(zeroOff), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(UbI32Dyn(zpiOff), UbF32Dyn(t3Off), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322f32r(UbF32Dyn(zpfOff), UbI32Dyn(zpiOff), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t2Off), UbF32Dyn(t2Off), UbF32Dyn(zpfOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32Dyn(t2Off), UbF32Dyn(t2Off), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(UbU8Dyn(cmaskOff), UbF32Dyn(t2Off), 0.495f, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(cmaskOff + 32U), UbF32Dyn(scOff), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
}

QSC_INLINE void CalibVec64Asym(
    uint32_t loOff, uint32_t hiOff, uint32_t scOff, uint32_t zpiOff,
    uint32_t zpfOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t zeroOff, uint32_t oneOff, uint32_t cmaskOff, uint32_t cmpSlotOff,
    uint32_t width, int32_t qmin, int32_t qmax,
    float invDenomHi, float denomF, float qminF, float qmaxF, bool& hasTiny, bool& hasZero)
{
    hasTiny = false;
    hasZero = false;
    uint64_t colMask = (width == 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
    QscAsymScaleStage(loOff, hiOff, scOff, zpfOff, invOff, preOff, t0Off, t1Off, t2Off, t3Off,
                      oneOff, cmaskOff, cmpSlotOff, invDenomHi, denomF);
    QscAsymZpCompute(loOff, scOff, zpiOff, zpfOff, invOff, t0Off, t2Off, t3Off, zeroOff, oneOff,
                     cmaskOff, qminF, qmaxF);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t fixBits = (UbU64Dyn(cmaskOff)[0] | UbU64Dyn(cmaskOff + 32U)[0]) & colMask;
    if (__builtin_expect(fixBits != 0ULL, 0)) {
        FixCalibColdScalar(loOff, hiOff, scOff, zpiOff, zpfOff, invOff, preOff,
                           width, 1U, qmin, qmax, fixBits, hasTiny, hasZero);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        SetFullMask();
    }
    if (width < 64U) {
        set_vector_mask(0ULL, ~colMask);
        vector_dup(UbF32Dyn(invOff), 0.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32Dyn(zpfOff), 0.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32Dyn(scOff), 1.0f, 1, 1, 1, 8, 0);
        SetFullMask();
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void LerpPctRadiusVec64(
    uint32_t a0Off, uint32_t b0Off, uint32_t a1Off, uint32_t b1Off,
    uint32_t w0Off, uint32_t w1RemOff, uint32_t radOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t cmaskOff, uint32_t cmpSlotOff)
{
    SetCmpMaskAddr(cmpSlotOff, cmaskOff);
    vsub(UbF32Dyn(t0Off), UbF32Dyn(b0Off), UbF32Dyn(a0Off), 1, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32Dyn(t3Off), UbF32Dyn(w0Off), -1.0f, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(cmaskOff), UbF32Dyn(w0Off), 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32Dyn(t3Off), UbF32Dyn(t3Off), 1.0f, 1, 1, 1, 8, 8);
    vmul(UbF32Dyn(t1Off), UbF32Dyn(t0Off), UbF32Dyn(w0Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32Dyn(t2Off), UbF32Dyn(t0Off), UbF32Dyn(t3Off), 1, 1, 1, 1, 8, 8, 8);
    vadd(UbF32Dyn(t1Off), UbF32Dyn(a0Off), UbF32Dyn(t1Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32Dyn(t2Off), UbF32Dyn(b0Off), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(radOff), UbF32Dyn(t1Off), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vabs(UbF32Dyn(radOff), UbF32Dyn(radOff), 1, 1, 1, 8, 8);
    vsub(UbF32Dyn(t0Off), UbF32Dyn(b1Off), UbF32Dyn(a1Off), 1, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32Dyn(t3Off), UbF32Dyn(w1RemOff), -1.0f, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(cmaskOff), UbF32Dyn(w1RemOff), 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbF32Dyn(t3Off), UbF32Dyn(t3Off), 1.0f, 1, 1, 1, 8, 8);
    vmul(UbF32Dyn(t1Off), UbF32Dyn(t0Off), UbF32Dyn(w1RemOff), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(UbF32Dyn(t2Off), UbF32Dyn(t0Off), UbF32Dyn(t3Off), 1, 1, 1, 1, 8, 8, 8);
    vsub(UbF32Dyn(t1Off), UbF32Dyn(b1Off), UbF32Dyn(t1Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32Dyn(t2Off), UbF32Dyn(a1Off), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32Dyn(t1Off), UbF32Dyn(t1Off), UbF32Dyn(t2Off), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vabs(UbF32Dyn(t1Off), UbF32Dyn(t1Off), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32Dyn(radOff), UbF32Dyn(radOff), UbF32Dyn(t1Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

}  // namespace QuantV4
#endif

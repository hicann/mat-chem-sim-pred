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

#include "qsc_calib_asym.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE void QscPitchMulInv(
    uint32_t xOff, uint32_t w0Off, uint32_t preTmpOff, uint32_t invVecOff, uint32_t preVecOff,
    uint32_t nr, uint8_t reps, bool hasTiny, bool pitch128)
{
    if (!pitch128) {
        if (__builtin_expect(hasTiny, 0)) {
            vmul(UbF32Dyn(preTmpOff), UbF32Dyn(xOff), UbF32Dyn(preVecOff), reps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vmul(UbF32Dyn(w0Off), UbF32Dyn(preTmpOff), UbF32Dyn(invVecOff), reps, 1, 1, 1, 8, 8, 0);
        } else {
            vmul(UbF32Dyn(w0Off), UbF32Dyn(xOff), UbF32Dyn(invVecOff), reps, 1, 1, 1, 8, 8, 0);
        }
        return;
    }
    uint8_t nr8 = static_cast<uint8_t>(nr);
    if (__builtin_expect(hasTiny, 0)) {
        vmul(UbF32Dyn(preTmpOff), UbF32Dyn(xOff), UbF32Dyn(preVecOff), nr8, 1, 1, 1, 16, 16, 0);
        vmul(UbF32Dyn(preTmpOff + 256U), UbF32Dyn(xOff + 256U), UbF32Dyn(preVecOff + 256U), nr8, 1, 1, 1, 16, 16, 0);
        pipe_barrier(PIPE_V);
        vmul(UbF32Dyn(w0Off), UbF32Dyn(preTmpOff), UbF32Dyn(invVecOff), nr8, 1, 1, 1, 16, 16, 0);
        vmul(UbF32Dyn(w0Off + 256U), UbF32Dyn(preTmpOff + 256U), UbF32Dyn(invVecOff + 256U), nr8, 1, 1, 1, 16, 16, 0);
    } else {
        vmul(UbF32Dyn(w0Off), UbF32Dyn(xOff), UbF32Dyn(invVecOff), nr8, 1, 1, 1, 16, 16, 0);
        vmul(UbF32Dyn(w0Off + 256U), UbF32Dyn(xOff + 256U), UbF32Dyn(invVecOff + 256U), nr8, 1, 1, 1, 16, 16, 0);
    }
}

QSC_INLINE void QscPitchFastInterleave128(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off, uint32_t outOff,
    uint32_t bMaskOff, uint32_t bTreeOff, uint32_t scaleArrOff, uint32_t invVecOff,
    uint32_t preVecOff, uint32_t zpiOff, uint32_t width, uint32_t mode,
    int32_t qmin, int32_t qmax, bool hasTiny, bool pitch128, float symThresh)
{
    vsub(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(w1Off), 128, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(UbU8Dyn(bMaskOff), UbF32Dyn(w0Off), symThresh, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16Dyn(w0Off), UbF32Dyn(w1Off), 128, 1, 1, 4, 8);
    vor(UbU16Dyn(bTreeOff), UbU16Dyn(bMaskOff), UbU16Dyn(bMaskOff + 512U), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w0Off), 64, 1, 1, 4, 8);
    vor(UbU16Dyn(bTreeOff + 512U), UbU16Dyn(bTreeOff), UbU16Dyn(bTreeOff + 256U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    QscReduceBitTreeTail(bTreeOff);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(ReadBitTree128(bTreeOff) != 0ULL, 0)) {
        FixBoundaryPitchTreeI8Cold(xOff, outOff, bMaskOff, bTreeOff, scaleArrOff, invVecOff, preVecOff, zpiOff,
                                   128U, width, mode, qmin, qmax, hasTiny, pitch128, true);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        SetFullMask();
    }
}

QSC_INLINE void QscPitchApplyZpAndEmit(
    uint32_t w0Off, uint32_t w1Off, uint32_t outOff, uint32_t zeroVecOff, uint32_t zpVecOff,
    uint32_t nr, uint8_t reps, uint8_t reps16, uint32_t mode, int32_t qmin,
    float qminF, float qmaxF, bool needNaNMask, bool pitch128)
{
    if (mode == 1U) {
        if (!pitch128) {
            vadd(UbF32Dyn(w1Off), UbF32Dyn(w1Off), UbF32Dyn(zpVecOff), reps, 1, 1, 1, 8, 8, 0);
        } else {
            uint8_t nr8 = static_cast<uint8_t>(nr);
            vadd(UbF32Dyn(w1Off), UbF32Dyn(w1Off), UbF32Dyn(zpVecOff), nr8, 1, 1, 1, 16, 16, 0);
            vadd(UbF32Dyn(w1Off + 256U), UbF32Dyn(w1Off + 256U), UbF32Dyn(zpVecOff + 256U), nr8, 1, 1, 1, 16, 16, 0);
        }
        pipe_barrier(PIPE_V);
        vmaxs(UbF32Dyn(w1Off), UbF32Dyn(w1Off), qminF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(w1Off), UbF32Dyn(w1Off), qmaxF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (needNaNMask) {
            vsel(UbF32Dyn(w1Off), UbF32Dyn(w1Off), UbF32Dyn(zeroVecOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
            pipe_barrier(PIPE_V);
        }
    } else if (needNaNMask && qmin > 0) {
        vsel(UbF32Dyn(w1Off), UbF32Dyn(w1Off), UbF32Dyn(zeroVecOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    vconv_f322f16r(UbF16Dyn(w0Off), UbF32Dyn(w1Off), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8Dyn(outOff), UbF16Dyn(w0Off), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPitchTileGuardAndEmit(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off, uint32_t outOff,
    uint32_t bMaskOff, uint32_t bTreeOff, uint32_t zeroVecOff, uint32_t invVecOff,
    uint32_t preVecOff, uint32_t zpVecOff, uint32_t zpiOff, uint32_t scaleArrOff,
    uint32_t nr, uint32_t nVecs, uint32_t width, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool needNaNMask, bool hasTiny, bool pitch128,
    bool needGuard, float symThresh)
{
    uint8_t reps = static_cast<uint8_t>(nVecs);
    uint8_t reps16 = static_cast<uint8_t>((nVecs + 1U) >> 1);
    if (needGuard) {
        vsub(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(w1Off), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vabs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_ge(UbU8Dyn(bMaskOff), UbF32Dyn(w0Off),
                  (mode == 1U) ? static_cast<float>(BOUND_VMUL_ASYM) : symThresh, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (nVecs == 128U) {
            EmitBitTree128(bMaskOff, bTreeOff);
        } else {
            EmitAnyBitGeneric(bMaskOff, bTreeOff, nVecs);
        }
    }
    QscPitchApplyZpAndEmit(w0Off, w1Off, outOff, zeroVecOff, zpVecOff, nr, reps, reps16,
                           mode, qmin, qminF, qmaxF, needNaNMask, pitch128);
    if (needGuard) {
        uint64_t anyHit = (nVecs == 128U) ? ReadBitTree128(bTreeOff) : ReadAnyBitGeneric(bMaskOff, bTreeOff, nVecs);
        if (__builtin_expect(anyHit != 0ULL, 0)) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            FixBoundaryPitchTreeI8Cold(xOff, outOff, bMaskOff, bTreeOff, scaleArrOff, invVecOff, preVecOff, zpiOff,
                                       nVecs, width, mode, qmin, qmax, hasTiny, pitch128, nVecs > 4U);
            set_flag(PIPE_S, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
            SetFullMask();
        }
    }
}

QSC_INLINE void EncodePitchTileV4(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off,
    uint32_t outOff, uint32_t nMaskOff, uint32_t bMaskOff, uint32_t bTreeOff,
    uint32_t zeroVecOff, uint32_t invVecOff, uint32_t preVecOff,
    uint32_t zpVecOff, uint32_t zpiOff, uint32_t scaleArrOff,
    uint32_t nr, uint32_t width, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool computeNaNMask, bool applyNaNMask,
    bool hasTiny, bool hasZero, bool pitch128,
    float symThresh = static_cast<float>(BOUND_VMUL_SYM))
{
    uint32_t nVecs = pitch128 ? (nr << 1) : nr;
    uint8_t reps = static_cast<uint8_t>(nVecs);
    bool needNaNMask = applyNaNMask || hasZero;
    if (computeNaNMask) {
        vcmpv_eq(UbU8Dyn(nMaskOff), UbF32Dyn(xOff), UbF32Dyn(xOff), reps, 1, 1, 1, 8, 8, 8);
    }
    QscPitchMulInv(xOff, w0Off, w0Off, invVecOff, preVecOff, nr, reps, hasTiny, pitch128);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(hasZero, 0)) {
        vcmpv_eq(UbU8Dyn(nMaskOff), UbF32Dyn(w0Off), UbF32Dyn(w0Off), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (needNaNMask) {
        vsel(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(zeroVecOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    if ((mode == 2U) || hasZero || (mode == 1U) || (qmin > -qmax)) {
        vmaxs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), (mode != 1U) ? qminF : -260.0f, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(w0Off), UbF32Dyn(w0Off), (mode != 1U) ? qmaxF : 260.0f, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322f32r(UbF32Dyn(w1Off), UbF32Dyn(w0Off), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    bool needGuard = (mode != 3U) || hasTiny;
    if (needGuard && (nVecs == 128U) && (mode != 1U) && !(needNaNMask && qmin > 0)) {
        QscPitchFastInterleave128(xOff, w0Off, w1Off, outOff, bMaskOff, bTreeOff, scaleArrOff, invVecOff,
                                  preVecOff, zpiOff, width, mode, qmin, qmax, hasTiny, pitch128, symThresh);
        return;
    }
    QscPitchTileGuardAndEmit(xOff, w0Off, w1Off, outOff, bMaskOff, bTreeOff, zeroVecOff, invVecOff,
                             preVecOff, zpVecOff, zpiOff, scaleArrOff, nr, nVecs, width, mode, qmin, qmax,
                             qminF, qmaxF, needNaNMask, hasTiny, pitch128, needGuard, symThresh);
}

QSC_INLINE void QscEmitSymGuardOrDirect(
    uint32_t w0Off, uint32_t w1Off, uint32_t diffDst, uint32_t outOff,
    uint32_t bMaskOff, uint32_t bTreeOff, uint32_t nVecs, uint8_t reps, uint8_t reps16,
    bool needGuard, float symThresh, uint32_t evtId)
{
    if (needGuard) {
        vconv_f322f32r(UbF32Dyn(w1Off), UbF32Dyn(w0Off), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(UbF32Dyn(diffDst), UbF32Dyn(w0Off), UbF32Dyn(w1Off), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vabs(UbF32Dyn(w0Off), UbF32Dyn(diffDst), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_ge(UbU8Dyn(bMaskOff), UbF32Dyn(w0Off), symThresh, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        ConvertAndEmitWordMapR45(w1Off, w0Off, outOff, bMaskOff, bTreeOff, nVecs, reps, reps16, evtId);
        return;
    }
    vconv_f322f16o(UbF16Dyn(w1Off), UbF32Dyn(w0Off), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8r(UbI8Dyn(outOff), UbF16Dyn(w1Off), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
}

template <bool SeparateW2>
QSC_INLINE void EncodePitchSymImpl(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off, uint32_t w2Off,
    uint32_t outOff, uint32_t nMaskOff, uint32_t bMaskOff, uint32_t bTreeOff,
    uint32_t zeroVecOff, uint32_t invVecOff, uint32_t preVecOff,
    uint32_t nr, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool hasNaN, bool hasTiny, bool hasZero,
    bool pitch128, uint32_t evtId, float symThresh, int32_t guardOverride)
{
    uint32_t nVecs = pitch128 ? (nr << 1) : nr;
    uint8_t reps = static_cast<uint8_t>(nVecs);
    uint8_t reps16 = static_cast<uint8_t>((nVecs + 1U) >> 1);
    uint32_t tmpBuf = SeparateW2 ? w2Off : w1Off;
    if (hasNaN) {
        vcmpv_eq(UbU8Dyn(nMaskOff), UbF32Dyn(xOff), UbF32Dyn(xOff), reps, 1, 1, 1, 8, 8, 8);
    }
    QscPitchMulInv(xOff, w0Off, tmpBuf, invVecOff, preVecOff, nr, reps, hasTiny, pitch128);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(hasZero, 0)) {
        vcmpv_eq(UbU8Dyn(nMaskOff), UbF32Dyn(w0Off), UbF32Dyn(w0Off), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (qmin > -qmax || hasZero) {
        vmaxs(UbF32Dyn(tmpBuf), UbF32Dyn(w0Off), qminF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(w0Off), UbF32Dyn(tmpBuf), qmaxF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (hasNaN || hasZero) {
        vsel(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(zeroVecOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    bool needGuard = (guardOverride >= 0) ? (guardOverride != 0) : ((mode != 3U) || hasTiny);
    QscEmitSymGuardOrDirect(w0Off, w1Off, SeparateW2 ? w2Off : w0Off, outOff,
                            bMaskOff, bTreeOff, nVecs, reps, reps16, needGuard, symThresh, evtId);
}

QSC_INLINE void EncodePitchSymAsyncR45(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off, uint32_t w2Off,
    uint32_t outOff, uint32_t nMaskOff, uint32_t bMaskOff, uint32_t bTreeOff,
    uint32_t zeroVecOff, uint32_t invVecOff, uint32_t preVecOff,
    uint32_t nr, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool hasNaN, bool hasTiny, bool hasZero,
    bool pitch128, uint32_t evtId,
    float symThresh = static_cast<float>(BOUND_VMUL_SYM), int32_t guardOverride = -1)
{
    EncodePitchSymImpl<true>(xOff, w0Off, w1Off, w2Off, outOff, nMaskOff, bMaskOff, bTreeOff,
                             zeroVecOff, invVecOff, preVecOff, nr, mode, qmin, qmax, qminF, qmaxF,
                             hasNaN, hasTiny, hasZero, pitch128, evtId, symThresh, guardOverride);
}

QSC_INLINE void EncodePitchSym2BufExact(
    uint32_t xOff, uint32_t w0Off, uint32_t w1Off,
    uint32_t outOff, uint32_t nMaskOff, uint32_t bMaskOff, uint32_t bTreeOff,
    uint32_t zeroVecOff, uint32_t invVecOff, uint32_t preVecOff,
    uint32_t nr, uint32_t mode, int32_t qmin, int32_t qmax,
    float qminF, float qmaxF, bool hasNaN, bool hasTiny, bool hasZero,
    bool pitch128, uint32_t evtId,
    float symThresh = static_cast<float>(BOUND_VMUL_SYM), int32_t guardOverride = -1)
{
    EncodePitchSymImpl<false>(xOff, w0Off, w1Off, w1Off, outOff, nMaskOff, bMaskOff, bTreeOff,
                              zeroVecOff, invVecOff, preVecOff, nr, mode, qmin, qmax, qminF, qmaxF,
                              hasNaN, hasTiny, hasZero, pitch128, evtId, symThresh, guardOverride);
}

template <uint32_t StripW>
QSC_INLINE void EncodeStripSymMagicAsync(
    uint32_t inOff, uint32_t w0Off, uint32_t w1Off, uint32_t outOff,
    uint32_t offInv, uint32_t offMask, uint32_t offBmask, uint32_t offBtree,
    uint32_t nr, float qminF, float qmaxF, bool checkBound, bool needClamp, uint32_t evtId)
{
    constexpr uint32_t rowBytes = StripW << 2;
    constexpr uint8_t repStride = static_cast<uint8_t>(StripW >> 3);
    constexpr uint32_t vShift = (StripW == 512U) ? 3U : 2U;
    uint8_t nr8 = static_cast<uint8_t>(nr);
    uint32_t nVecs = nr << vShift;
    uint8_t reps = static_cast<uint8_t>(nVecs);
    uint8_t reps16 = static_cast<uint8_t>(nr << (vShift - 1U));
    for (uint32_t k = 0U; k < rowBytes; k += 256U) {
        vmul(UbF32Dyn(w0Off + k), UbF32Dyn(inOff + k), UbF32Dyn(offInv + k), nr8, 1, 1, 1, repStride, repStride, 0);
    }
    pipe_barrier(PIPE_V);
    if (__builtin_expect(needClamp, 0)) {
        vmaxs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), qminF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(w0Off), UbF32Dyn(w0Off), qmaxF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (checkBound) {
        vadds(UbF32Dyn(w1Off), UbF32Dyn(w0Off), 384.5f, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16Dyn(w1Off), UbU16Dyn(w1Off), UbU16Dyn(offMask), reps, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vcmpvs_eq(UbU8Dyn(offBmask), UbI32Dyn(w1Off), 0, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16o(UbF16Dyn(w1Off), UbF32Dyn(w0Off), reps, 1, 1, 4, 8);
        vcmpvs_eq(UbU8Dyn(offBtree), UbI32Dyn(offBmask), 0, static_cast<uint8_t>((nVecs + 31U) >> 5), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8Dyn(outOff), UbF16Dyn(w1Off), reps16, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        if (evtId == 2U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        } else {
            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        }
    } else {
        vconv_f322f16o(UbF16Dyn(w1Off), UbF32Dyn(w0Off), reps, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8Dyn(outOff), UbF16Dyn(w1Off), reps16, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void Encode256SymAsync(
    uint32_t inOff, uint32_t w0Off, uint32_t w1Off, uint32_t outOff,
    uint32_t offInv, uint32_t offPre,
    uint32_t offNmask, uint32_t offBmask, uint32_t offBtree, uint32_t offZero,
    uint32_t nr, float qminF, float qmaxF, float symThresh,
    bool needGuard, bool hasNaN, bool hasTiny, bool hasZero, bool needClamp, uint32_t evtId)
{
    uint8_t nr8 = static_cast<uint8_t>(nr);
    uint32_t nVecs = nr << 2;
    uint8_t reps = static_cast<uint8_t>(nVecs);
    uint8_t reps16 = static_cast<uint8_t>(nr << 1);
    if (__builtin_expect(hasNaN, 0)) {
        vcmpv_eq(UbU8Dyn(offNmask), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8);
    }
    for (uint32_t k = 0U; k < 1024U; k += 256U) {
        vmul(UbF32Dyn(w0Off + k), UbF32Dyn(inOff + k), UbF32Dyn((hasTiny ? offPre : offInv) + k),
             nr8, 1, 1, 1, 32, 32, 0);
    }
    if (__builtin_expect(hasTiny, 0)) {
        pipe_barrier(PIPE_V);
        for (uint32_t k = 0U; k < 1024U; k += 256U) {
            vmul(UbF32Dyn(w0Off + k), UbF32Dyn(w0Off + k), UbF32Dyn(offInv + k), nr8, 1, 1, 1, 32, 32, 0);
        }
    }
    pipe_barrier(PIPE_V);
    if (__builtin_expect(hasZero, 0)) {
        vcmpv_eq(UbU8Dyn(offNmask), UbF32Dyn(w0Off), UbF32Dyn(w0Off), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (__builtin_expect(needClamp, 0)) {
        vmaxs(UbF32Dyn(w0Off), UbF32Dyn(w0Off), qminF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(w0Off), UbF32Dyn(w0Off), qmaxF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (__builtin_expect(hasNaN || hasZero, 0)) {
        vsel(UbF32Dyn(w0Off), UbF32Dyn(w0Off), UbF32Dyn(offZero), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    QscEmitSymGuardOrDirect(w0Off, w1Off, w0Off, outOff, offBmask, offBtree,
                            nVecs, reps, reps16, needGuard, symThresh, evtId);
}

}  // namespace QuantV4
#endif

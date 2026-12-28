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

#include "qsc_ub_dma.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

enum QscRedOp : int {
    QSC_RED_MAX = 0,
    QSC_RED_MIN = 1,
    QSC_RED_ADD = 2
};

template <int Op>
QSC_INLINE void QscVecBinOp(uint32_t dstOff, uint32_t src0Off, uint32_t src1Off, uint8_t reps)
{
    if constexpr (Op == QSC_RED_MAX) {
        vmax(UbF32Dyn(dstOff), UbF32Dyn(src0Off), UbF32Dyn(src1Off), reps, 1, 1, 1, 8, 8, 8);
    } else if constexpr (Op == QSC_RED_MIN) {
        vmin(UbF32Dyn(dstOff), UbF32Dyn(src0Off), UbF32Dyn(src1Off), reps, 1, 1, 1, 8, 8, 8);
    } else {
        vadd(UbF32Dyn(dstOff), UbF32Dyn(src0Off), UbF32Dyn(src1Off), reps, 1, 1, 1, 8, 8, 8);
    }
}

template <int Op>
QSC_INLINE void QscVecWholeOp(uint32_t bufOff)
{
    if constexpr (Op == QSC_RED_MAX) {
        vcmax(UbF32Dyn(bufOff), UbF32Dyn(bufOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    } else if constexpr (Op == QSC_RED_MIN) {
        vcmin(UbF32Dyn(bufOff), UbF32Dyn(bufOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    } else {
        vcadd(UbF32Dyn(bufOff), UbF32Dyn(bufOff), 1, 1, 1, 8, 0);
    }
}

template <int Op>
QSC_INLINE void VecReduceRange(uint32_t dstOff, uint32_t src0Off, uint32_t src1Off, uint32_t count)
{
    uint32_t fullReps = count >> 6;
    uint32_t tail = count & 63U;
    if (fullReps > 0U) {
        QscVecBinOp<Op>(dstOff, src0Off, src1Off, static_cast<uint8_t>(fullReps));
    }
    if (tail > 0U) {
        uint32_t bOff = fullReps << 8;
        SetF32TailMask(tail);
        QscVecBinOp<Op>(dstOff + bOff, src0Off + bOff, src1Off + bOff, 1);
        SetFullMask();
    }
}

QSC_INLINE void VecMinRange(uint32_t d, uint32_t s0, uint32_t s1, uint32_t n) { VecReduceRange<QSC_RED_MIN>(d, s0, s1, n); }
QSC_INLINE void VecMaxRange(uint32_t d, uint32_t s0, uint32_t s1, uint32_t n) { VecReduceRange<QSC_RED_MAX>(d, s0, s1, n); }

template <uint32_t PitchShift, uint32_t RepShift, int Op>
QSC_INLINE void TreeFoldPitchImpl(uint32_t bufOff, uint32_t nr)
{
    uint32_t cur = nr;
    while (cur > 1U) {
        uint32_t half = cur >> 1;
        uint32_t stride = cur - half;
        QscVecBinOp<Op>(bufOff, bufOff, bufOff + (stride << PitchShift), static_cast<uint8_t>(half << RepShift));
        pipe_barrier(PIPE_V);
        cur = stride;
    }
}

QSC_INLINE void TreeFoldPitch64MaxInPlace(uint32_t bufOff, uint32_t nr) { TreeFoldPitchImpl<8U, 0U, QSC_RED_MAX>(bufOff, nr); }
QSC_INLINE void TreeFoldPitch64Max(uint32_t bufOff, uint32_t nr) { TreeFoldPitchImpl<8U, 0U, QSC_RED_MAX>(bufOff, nr); }
QSC_INLINE void TreeFoldPitch64Min(uint32_t bufOff, uint32_t nr) { TreeFoldPitchImpl<8U, 0U, QSC_RED_MIN>(bufOff, nr); }
QSC_INLINE void TreeFoldPitch64Add(uint32_t bufOff, uint32_t nr) { TreeFoldPitchImpl<8U, 0U, QSC_RED_ADD>(bufOff, nr); }
QSC_INLINE void TreeFoldPitch128Max(uint32_t bufOff, uint32_t nr) { TreeFoldPitchImpl<9U, 1U, QSC_RED_MAX>(bufOff, nr); }
QSC_INLINE void TreeFoldPitch256Max(uint32_t bufOff, uint32_t nr) { TreeFoldPitchImpl<10U, 2U, QSC_RED_MAX>(bufOff, nr); }

QSC_INLINE void TreeFoldPitch64MaxBF(uint32_t bufA, uint32_t bufB, uint32_t nr)
{
    uint32_t s = bufA;
    uint32_t d = bufB;
    uint32_t cur = nr;
    while (cur > 1U) {
        uint32_t pairs = cur >> 1;
        vmax(UbF32Dyn(d), UbF32Dyn(s), UbF32Dyn(s + 256U), static_cast<uint8_t>(pairs), 1, 1, 1, 8, 16, 16);
        if ((cur & 1U) != 0U) {
            uint32_t lastOff = (cur - 1U) << 8;
            vor(UbU16Dyn(d + (pairs << 8)), UbU16Dyn(s + lastOff), UbU16Dyn(s + lastOff), 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        uint32_t tmp = s;
        s = d;
        d = tmp;
        cur = pairs + (cur & 1U);
    }
    if (s != bufA) {
        vor(UbU16Dyn(bufA), UbU16Dyn(s), UbU16Dyn(s), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void FoldRowsContigToAcc(
    uint32_t srcOff, uint32_t dstAccOff, uint32_t nr, uint32_t nVecC, bool& accInit)
{
    uint32_t rowB = nVecC << 8;
    uint32_t cur = nr;
    while (cur > 1U) {
        uint32_t half = cur >> 1;
        uint32_t stride = cur - half;
        uint32_t hVecs = half * nVecC;
        uint32_t sOff = stride * rowB;
        if (hVecs <= 128U) {
            vmax(UbF32Dyn(srcOff), UbF32Dyn(srcOff), UbF32Dyn(srcOff + sOff),
                 static_cast<uint8_t>(hVecs), 1, 1, 1, 8, 8, 8);
        } else {
            vmax(UbF32Dyn(srcOff), UbF32Dyn(srcOff), UbF32Dyn(srcOff + sOff), 128, 1, 1, 1, 8, 8, 8);
            vmax(UbF32Dyn(srcOff + 32768U), UbF32Dyn(srcOff + 32768U), UbF32Dyn(srcOff + sOff + 32768U),
                 static_cast<uint8_t>(hVecs - 128U), 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        cur = stride;
    }
    if (!accInit) {
        vor(UbU16Dyn(dstAccOff), UbU16Dyn(srcOff), UbU16Dyn(srcOff), static_cast<uint8_t>(nVecC), 1, 1, 1, 8, 8, 8);
        accInit = true;
    } else {
        vmax(UbF32Dyn(dstAccOff), UbF32Dyn(dstAccOff), UbF32Dyn(srcOff), static_cast<uint8_t>(nVecC), 1, 1, 1, 8, 8, 8);
    }
}

template <int Op>
QSC_INLINE void QscFoldSmallStep(uint32_t bufOff, uint32_t tmpOff, uint32_t maskOff, uint32_t pat, uint32_t k)
{
    SetFullMask();
    vector_dup(UbU32Dyn(maskOff), pat, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(k << 1));
    vreducev2(UbU32Dyn(tmpOff), UbU32Dyn(bufOff), UbU32Dyn(maskOff), 1, 1, 0, 8, 0);
    set_mask_norm();
    pipe_barrier(PIPE_V);
    SetF32TailMask(k);
    QscVecBinOp<Op>(bufOff, bufOff, tmpOff, 1);
    pipe_barrier(PIPE_V);
}

template <int Op>
QSC_INLINE void Fold64ToPow2Impl(uint32_t bufOff, uint32_t tmpOff, uint32_t maskOff, uint32_t C)
{
    if (C == 64U) {
        return;
    }
    if (C == 1U) {
        QscVecWholeOp<Op>(bufOff);
        pipe_barrier(PIPE_V);
        return;
    }
    for (uint32_t s = 32U; s >= 8U && C <= s; s >>= 1) {
        SetF32TailMask(s);
        QscVecBinOp<Op>(bufOff, bufOff, bufOff + (s << 2), 1);
        pipe_barrier(PIPE_V);
    }
    if (C <= 4U) {
        QscFoldSmallStep<Op>(bufOff, tmpOff, maskOff, 0x000000F0U, 4U);
        if (C == 2U) {
            QscFoldSmallStep<Op>(bufOff, tmpOff, maskOff, 0x0000000CU, 2U);
        }
    }
    SetFullMask();
}

QSC_INLINE void Fold64ToPow2Max(uint32_t b, uint32_t t, uint32_t m, uint32_t c) { Fold64ToPow2Impl<QSC_RED_MAX>(b, t, m, c); }
QSC_INLINE void Fold64ToPow2Min(uint32_t b, uint32_t t, uint32_t m, uint32_t c) { Fold64ToPow2Impl<QSC_RED_MIN>(b, t, m, c); }
QSC_INLINE void Fold64ToPow2Add(uint32_t b, uint32_t t, uint32_t m, uint32_t c) { Fold64ToPow2Impl<QSC_RED_ADD>(b, t, m, c); }
QSC_INLINE void Fold64ToPow2MaxCompact(uint32_t b, uint32_t t, uint32_t m, uint32_t c) { Fold64ToPow2Impl<QSC_RED_MAX>(b, t, m, c); }

QSC_INLINE void QscFoldSmallMinMaxStep(
    uint32_t loOff, uint32_t hiOff, uint32_t s0Off, uint32_t s1Off, uint32_t maskOff, uint32_t pat, uint32_t k)
{
    SetFullMask();
    vector_dup(UbU32Dyn(maskOff), pat, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(k << 1));
    vreducev2(UbU32Dyn(s0Off), UbU32Dyn(loOff), UbU32Dyn(maskOff), 1, 1, 0, 8, 0);
    vreducev2(UbU32Dyn(s1Off), UbU32Dyn(hiOff), UbU32Dyn(maskOff), 1, 1, 0, 8, 0);
    set_mask_norm();
    pipe_barrier(PIPE_V);
    SetF32TailMask(k);
    vmin(UbF32Dyn(loOff), UbF32Dyn(loOff), UbF32Dyn(s0Off), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(hiOff), UbF32Dyn(hiOff), UbF32Dyn(s1Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscGatherFoldMinMaxNoMask(
    uint32_t loOff, uint32_t hiOff, uint32_t s0Off, uint32_t s1Off, uint32_t tblOff, uint32_t k)
{
    SetF32TailMask(k);
    vgather(UbU32Dyn(s0Off), UbU32Dyn(tblOff), loOff, 8U, 1);
    vgather(UbU32Dyn(s1Off), UbU32Dyn(tblOff), hiOff, 8U, 1);
    pipe_barrier(PIPE_V);
    vmin(UbF32Dyn(loOff), UbF32Dyn(loOff), UbF32Dyn(s0Off), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(hiOff), UbF32Dyn(hiOff), UbF32Dyn(s1Off), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool NoMask>
QSC_INLINE void QscFold64ToPow2MinMaxCore(
    uint32_t loOff, uint32_t hiOff, uint32_t s0Off, uint32_t s1Off,
    uint32_t arg0Off, uint32_t arg1Off, uint32_t C)
{
    if (C == 64U) {
        return;
    }
    if (C == 1U) {
        vcmin(UbF32Dyn(loOff), UbF32Dyn(loOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(UbF32Dyn(hiOff), UbF32Dyn(hiOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        return;
    }
    for (uint32_t s = 32U; s >= 8U && C <= s; s >>= 1) {
        uint32_t shB = s << 2;
        if constexpr (!NoMask) {
            SetF32TailMask(s);
        }
        vmin(UbF32Dyn(loOff), UbF32Dyn(loOff), UbF32Dyn(loOff + shB), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(hiOff), UbF32Dyn(hiOff), UbF32Dyn(hiOff + shB), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (C <= 4U) {
        if constexpr (NoMask) {
            QscGatherFoldMinMaxNoMask(loOff, hiOff, s0Off, s1Off, arg0Off, 4U);
            if (C == 2U) {
                QscGatherFoldMinMaxNoMask(loOff, hiOff, s0Off, s1Off, arg1Off, 2U);
            }
            SetFullMaskFast();
            return;
        } else {
            QscFoldSmallMinMaxStep(loOff, hiOff, s0Off, s1Off, arg0Off, 0x000000F0U, 4U);
            if (C == 2U) {
                QscFoldSmallMinMaxStep(loOff, hiOff, s0Off, s1Off, arg0Off, 0x0000000CU, 2U);
            }
        }
    }
    if constexpr (!NoMask) {
        SetFullMask();
    }
}

QSC_INLINE void Fold64ToPow2MinMax(
    uint32_t loOff, uint32_t hiOff, uint32_t s0Off, uint32_t s1Off, uint32_t maskOff, uint32_t C)
{
    QscFold64ToPow2MinMaxCore<false>(loOff, hiOff, s0Off, s1Off, maskOff, 0U, C);
}

QSC_INLINE void Fold64ToPow2MinMaxCompact(
    uint32_t loOff, uint32_t hiOff, uint32_t s0Off, uint32_t s1Off, uint32_t maskOff, uint32_t C)
{
    QscFold64ToPow2MinMaxCore<false>(loOff, hiOff, s0Off, s1Off, maskOff, 0U, C);
}

QSC_INLINE void Fold64ToPow2MaxNoMask(
    uint32_t bufOff, uint32_t tmpOff, uint32_t f4Off, uint32_t f2Off, uint32_t C)
{
    if (C == 64U) {
        return;
    }
    if (C == 1U) {
        vcmax(UbF32Dyn(bufOff), UbF32Dyn(bufOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        return;
    }
    for (uint32_t s = 32U; s >= 8U && C <= s; s >>= 1) {
        vmax(UbF32Dyn(bufOff), UbF32Dyn(bufOff), UbF32Dyn(bufOff + (s << 2)), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (C <= 4U) {
        SetF32TailMask(4U);
        vgather(UbU32Dyn(tmpOff), UbU32Dyn(f4Off), bufOff, 8U, 1);
        pipe_barrier(PIPE_V);
        vmax(UbF32Dyn(bufOff), UbF32Dyn(bufOff), UbF32Dyn(tmpOff), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if (C == 2U) {
            SetF32TailMask(2U);
            vgather(UbU32Dyn(tmpOff), UbU32Dyn(f2Off), bufOff, 8U, 1);
            pipe_barrier(PIPE_V);
            vmax(UbF32Dyn(bufOff), UbF32Dyn(bufOff), UbF32Dyn(tmpOff), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        SetFullMaskFast();
    }
}

QSC_INLINE void Fold64ToPow2MinMaxNoMask(
    uint32_t loOff, uint32_t hiOff, uint32_t s0Off, uint32_t s1Off,
    uint32_t f4Off, uint32_t f2Off, uint32_t C)
{
    QscFold64ToPow2MinMaxCore<true>(loOff, hiOff, s0Off, s1Off, f4Off, f2Off, C);
}

QSC_INLINE uint32_t QscSortNextPow2(uint32_t cnt)
{
    uint32_t padded = 32U;
    while (padded < cnt && padded < 8192U) {
        padded <<= 1;
    }
    return padded;
}

QSC_INLINE void QscSortPadAndBitSort(uint32_t rawOff, uint32_t propA, uint32_t cnt, uint32_t padded)
{
    if (cnt < padded) {
        float negMax = BitsToFloat(0xFF7FFFFFU);
        uint32_t b0 = (cnt >> 6) << 6;
        uint32_t t0 = cnt & 63U;
        if (t0 > 0U) {
            set_vector_mask(0ULL, ~((1ULL << t0) - 1ULL));
            vector_dup(UbF32Dyn(rawOff + (b0 << 2)), negMax, 1, 1, 1, 8, 0);
            SetFullMask();
            b0 += 64U;
        }
        if (b0 < padded) {
            vector_dup(UbF32Dyn(rawOff + (b0 << 2)), negMax, static_cast<uint8_t>((padded - b0) >> 6), 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
    }
    if (padded == 8192U) {
        vbitsort(UbF32Dyn(propA), UbF32Dyn(rawOff), UbU32Dyn(rawOff), 128);
        vbitsort(UbF32Dyn(propA + 32768U), UbF32Dyn(rawOff + 16384U), UbU32Dyn(rawOff + 16384U), 128);
    } else {
        vbitsort(UbF32Dyn(propA), UbF32Dyn(rawOff), UbU32Dyn(rawOff), static_cast<uint8_t>(padded >> 5));
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscMerge4Stage(uint32_t dstOff, uint32_t srcOff, uint32_t segLen, uint32_t padded, bool twoWay)
{
    uint32_t stride = segLen << 3;
    __ubuf__ float* s[4];
    s[0] = UbF32Dyn(srcOff);
    s[1] = UbF32Dyn(srcOff + stride);
    s[2] = twoWay ? UbF32Dyn(srcOff) : UbF32Dyn(srcOff + (stride << 1));
    s[3] = twoWay ? UbF32Dyn(srcOff) : UbF32Dyn(srcOff + stride * 3U);
    uint8_t rep = twoWay ? 1 : static_cast<uint8_t>(padded / (segLen << 2));
    uint16_t e2 = twoWay ? 0 : static_cast<uint16_t>(segLen);
    uint16_t e0 = static_cast<uint16_t>(segLen);
    vmrgsort4(UbF32Dyn(dstOff), s, rep, e0, e0, e2, e2, false, twoWay ? 0x3 : 0xF);
    pipe_barrier(PIPE_V);
}

QSC_INLINE uint32_t SortDescInUB(uint32_t rawOff, uint32_t propA, uint32_t propB, uint32_t cnt)
{
    uint32_t padded = QscSortNextPow2(cnt);
    QscSortPadAndBitSort(rawOff, propA, cnt, padded);
    uint32_t src = propA;
    uint32_t dst = propB;
    for (uint32_t seg = 32U; seg < padded; seg <<= 2) {
        bool twoWay = (padded == (seg << 1));
        QscMerge4Stage(dst, src, seg, padded, twoWay);
        uint32_t tmp = src;
        src = dst;
        dst = tmp;
        if (twoWay) {
            break;
        }
    }
    return src;
}

QSC_INLINE void FoldTop2SmallCCold(
    uint32_t min1Off, uint32_t min2Off, uint32_t max1Off, uint32_t max2Off,
    uint32_t scratchOff, uint32_t cmaskOff, uint32_t C)
{
    uint32_t u0 = scratchOff;
    uint32_t u1 = scratchOff + 256U;
    uint32_t u2 = scratchOff + 512U;
    uint32_t u3 = scratchOff + 768U;
    uint32_t ta = scratchOff + 1024U;
    uint32_t tb = scratchOff + 1280U;
    for (uint32_t k = 4U; k >= C; k >>= 1) {
        uint32_t pat = (k == 4U) ? 0x000000F0U : ((k == 2U) ? 0x0000000CU : 0x00000002U);
        SetFullMask();
        vector_dup(UbU32Dyn(cmaskOff), pat, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(k << 1));
        vreducev2(UbU32Dyn(u0), UbU32Dyn(min1Off), UbU32Dyn(cmaskOff), 1, 1, 0, 8, 0);
        vreducev2(UbU32Dyn(u1), UbU32Dyn(min2Off), UbU32Dyn(cmaskOff), 1, 1, 0, 8, 0);
        vreducev2(UbU32Dyn(u2), UbU32Dyn(max1Off), UbU32Dyn(cmaskOff), 1, 1, 0, 8, 0);
        vreducev2(UbU32Dyn(u3), UbU32Dyn(max2Off), UbU32Dyn(cmaskOff), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        SetF32TailMask(k);
        vmax(UbF32Dyn(ta), UbF32Dyn(min1Off), UbF32Dyn(u0), 1, 1, 1, 1, 8, 8, 8);
        vmin(UbF32Dyn(min2Off), UbF32Dyn(min2Off), UbF32Dyn(u1), 1, 1, 1, 1, 8, 8, 8);
        vmin(UbF32Dyn(tb), UbF32Dyn(max1Off), UbF32Dyn(u2), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(max2Off), UbF32Dyn(max2Off), UbF32Dyn(u3), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmin(UbF32Dyn(min1Off), UbF32Dyn(min1Off), UbF32Dyn(u0), 1, 1, 1, 1, 8, 8, 8);
        vmin(UbF32Dyn(min2Off), UbF32Dyn(min2Off), UbF32Dyn(ta), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(max1Off), UbF32Dyn(max1Off), UbF32Dyn(u2), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(max2Off), UbF32Dyn(max2Off), UbF32Dyn(tb), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    SetFullMask();
}

}  // namespace QuantV4
#endif

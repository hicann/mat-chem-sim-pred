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

#include "qsc_tiny_cold.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE uint32_t QscTinySymBcastParam(uint32_t baseOff, uint32_t C, bool fastMask)
{
    if (C == 1U) {
        vbrcb(UbU32<TinyUb::SCREP>(), UbU32Dyn(baseOff), 1, 8, 1);
        pipe_barrier(PIPE_V);
        return TinyUb::SCREP;
    }
    if (C < 8U) {
        SetF32TailMask(8U);
        vgather(UbU32<TinyUb::T0>(), UbU32<TinyUb::PACK>(), baseOff, 8U, 1);
        SetFullMaskFast();
        pipe_barrier(PIPE_V);
        return TinyUb::T0;
    }
    if (C == 16U || C == 32U) {
        if (fastMask) {
            Broadcast16Or32To64Fast(TinyUb::SCREP, baseOff, C);
        } else {
            Broadcast16Or32To64(TinyUb::SCREP, baseOff, C);
        }
        return TinyUb::SCREP;
    }
    return baseOff;
}

QSC_INLINE void QscTinySymNanCalibEncode(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, const TinyMetaInfo& m, float invDenomHi)
{
    if (!m.isM3) {
        vmuls(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::W1>(), invDenomHi, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vdiv(UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::ONE>(), UbF32<TinyUb::SCALE>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        int32_t denomExp = static_cast<int32_t>(63U - Clz64Fast(static_cast<uint64_t>(m.qmax))) << 23;
        vector_dup(UbI32<TinyUb::T2>(), denomExp, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vand(UbU16<TinyUb::T1>(), UbU16<TinyUb::W1>(), UbU16<TinyUb::T3>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(UbI32<TinyUb::T1>(), UbI32<TinyUb::T1>(), UbI32<TinyUb::T2>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        QscTinyM3CalibCore(m.qmax);
        vcmpvs_gt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        vsel(UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    QscTinyStoreScaleZp(sGm, zGm, m.C, m.alSZ);
    uint32_t srcParam = QscTinySymBcastParam(TinyUb::INV_SYM, m.C, false);
    set_cmpmask(UbU32<TinyUb::CMP_N>());
    vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(srcParam), m.reps, 1, 1, (m.C <= 8U) ? 0 : 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (m.qmin > -m.qmax) {
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), static_cast<float>(m.qmin), m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), static_cast<float>(m.qmax), m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZERO>(), m.reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    QscTinyConvAndStoreI8(qGm, m.N, m.reps, m.reps16, m.alXQ);
    pipe_barrier(PIPE_MTE3);
}

QSC_INLINE void QscTinySymNanReduce(const TinyMetaInfo& m)
{
    if (m.C == 1U && m.N <= 64U) {
        if (m.N < 64U) {
            set_vector_mask(0ULL, (1ULL << m.N) - 1ULL);
        }
        vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::X>(), UbF32<TinyUb::X>(), 1, 1, 1, 1, 8, 8, 8);
        vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32<TinyUb::ZERO>(), 1, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vcmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        if (m.N < 64U) {
            SetFullMask();
        }
        pipe_barrier(PIPE_V);
        return;
    }
    vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::X>(), UbF32<TinyUb::X>(), m.reps, 1, 1, 1, 8, 8, 8);
    vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), m.reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32<TinyUb::ZERO>(), m.reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    if (m.repsU > 1U) {
        TreeFoldPitch64MaxInPlace(TinyUb::W1, m.repsU);
    }
    Fold64ToPow2MaxNoMask(TinyUb::W1, TinyUb::T0, TinyUb::F4_SYM, TinyUb::F2_SYM, m.C);
}

QUANT_NOINLINE void TinySymNanVecFastFromUb()
{
    pipe_barrier(PIPE_MTE3);
    GM_ADDR sGm = nullptr; GM_ADDR zGm = nullptr; GM_ADDR qGm = nullptr;
    uint64_t meta = 0ULL;
    float invDenomHi = 0.0f;
    QscTinyLoadArgsFromUb(sGm, zGm, qGm, meta, invDenomHi);
    TinyMetaInfo m = QscTinyUnpackMeta(meta);
    SetFullMask();
    vector_dup(UbF32<TinyUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<TinyUb::ZPI>(), 0, 1, 1, 1, 8, 0);
    vector_dup(UbU32<TinyUb::CMP_N>(), TinyUb::NMASK, 1, 1, 1, 8, 0);
    vector_dup(UbU32<TinyUb::CMP_C>(), TinyUb::CMASK, 1, 1, 1, 8, 0);
    if (m.isM3) {
        vector_dup(UbU32<TinyUb::T3>(), 0x7F800000U, 1, 1, 1, 8, 0);
        vector_dup(UbU32<TinyUb::INVC>(), 0x7F000000U, 1, 1, 1, 8, 0);
    }
    if (m.C == 2U || m.C == 4U) {
        PrepareSmallCTablesScalar(TinyUb::F4_SYM, TinyUb::F2_SYM, TinyUb::PACK, m.C);
    }
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<TinyUb::CMP_N>());
    pipe_barrier(PIPE_V);
    QscTinySymNanReduce(m);
    set_cmpmask(UbU32<TinyUb::CMP_C>());
    vcmpvs_gt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::W1>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 128U), UbF32<TinyUb::W1>(), 1.0e35f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16<TinyUb::OK2>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK2>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (m.C == 64U) ? ~0ULL : ((1ULL << m.C) - 1ULL);
    if (__builtin_expect((UbU64<TinyUb::OK>()[0] & colMask) != colMask, 0)) {
        QuantTinySymArgs cargs{static_cast<uint16_t>(m.rows), static_cast<uint16_t>(m.C),
                               static_cast<int16_t>(m.qmin), static_cast<int16_t>(m.qmax), 0U,
                               invDenomHi, static_cast<float>(m.qmax), static_cast<float>(m.qmin),
                               static_cast<float>(m.qmax), 0.0f, 0.0f};
        TinyModeColdAll(sGm, zGm, qGm, cargs, m.isM3 ? 3U : 0U, m.N, m.repsU);
        return;
    }
    QscTinySymNanCalibEncode(sGm, zGm, qGm, m, invDenomHi);
}

QSC_INLINE void QscTinyAsymNanCalib(int32_t qmin, int32_t qmax, float qminF, float qmaxF, float invDenomHi)
{
    set_cmpmask(UbU32<TinyUb::CMP_C>());
    vmins(UbF32<TinyUb::T0>(), UbF32<TinyUb::W0>(), 0.0f, 1, 1, 1, 8, 8);
    vmaxs(UbF32<TinyUb::T1>(), UbF32<TinyUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32<TinyUb::T1>(), UbF32<TinyUb::T1>(), UbF32<TinyUb::T0>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    float tinySpan = static_cast<float>(TINY_THRESH) * static_cast<float>(qmax - qmin);
    vcmpvs_gt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::T1>(), 0.0f, 1, 1, 1, 8, 8);
    vcmpvs_gt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T1>(), tinySpan, 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8Dyn(TinyUb::CMASK + 128U), UbF32<TinyUb::T1>(), 0.0f, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 192U), UbF32<TinyUb::T1>(), 1.0e35f, 1, 1, 1, 8, 8);
    vmuls(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::T1>(), invDenomHi, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vor(UbU16<TinyUb::OK2>(), UbU16Dyn(TinyUb::CMASK + 64U), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK2>(), UbU16Dyn(TinyUb::CMASK + 192U), 1, 1, 1, 1, 8, 8, 8);
    vdiv(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), UbF32<TinyUb::SCALE>(), 1, 1, 1, 1, 8, 8, 8);
    vcmpv_le(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::W1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32<TinyUb::T0>(), UbF32<TinyUb::QMINV>(), UbF32<TinyUb::T0>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), qminF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), qmaxF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<TinyUb::ZPF>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), UbF32<TinyUb::ZPF>(), 1, 1, 1, 1, 8, 8, 8);
    vsel(UbF32<TinyUb::ZPF>(), UbF32<TinyUb::ZPF>(), UbF32<TinyUb::ZERO>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vabs(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
    vconv_f322s32r(UbI32<TinyUb::ZPI>(), UbF32<TinyUb::ZPF>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T0>(), 0.4999f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
}

QSC_INLINE void QscTinyAsymNanBcast(uint32_t C, uint32_t& srcParam, uint32_t& srcZp)
{
    srcParam = TinyUb::INV_ASYM;
    srcZp = TinyUb::ZPF;
    if (C == 1U) {
        srcParam = TinyUb::SCREP;
        srcZp = TinyUb::ZPREP;
        vbrcb(UbU32<TinyUb::SCREP>(), UbU32<TinyUb::INV_ASYM>(), 1, 8, 1);
        vbrcb(UbU32<TinyUb::ZPREP>(), UbU32<TinyUb::ZPF>(), 1, 8, 1);
        pipe_barrier(PIPE_V);
    } else if (C < 8U) {
        srcParam = TinyUb::SCREP;
        srcZp = TinyUb::ZPREP;
        SetF32TailMask(8U);
        vgather(UbU32<TinyUb::SCREP>(), UbU32<TinyUb::PACK>(), TinyUb::INV_ASYM, 8U, 1);
        vgather(UbU32<TinyUb::ZPREP>(), UbU32<TinyUb::PACK>(), TinyUb::ZPF, 8U, 1);
        SetFullMaskFast();
        pipe_barrier(PIPE_V);
    } else if (C == 16U || C == 32U) {
        srcParam = TinyUb::SCREP;
        srcZp = TinyUb::ZPREP;
        Broadcast16Or32To64(TinyUb::SCREP, TinyUb::INV_ASYM, C);
        Broadcast16Or32To64(TinyUb::ZPREP, TinyUb::ZPF, C);
    }
}

QSC_INLINE void QscTinyAsymNanEncode(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, const TinyMetaInfo& m, float qminF, float qmaxF)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    QscTinyStoreScaleZp(sGm, zGm, m.C, m.alSZ);
    vdiv(UbF32<TinyUb::INV_ASYM>(), UbF32<TinyUb::ONE>(), UbF32<TinyUb::SCALE>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t srcParam = TinyUb::INV_ASYM;
    uint32_t srcZp = TinyUb::ZPF;
    QscTinyAsymNanBcast(m.C, srcParam, srcZp);
    set_cmpmask(UbU32<TinyUb::CMP_N>());
    uint8_t src1B = (m.C <= 8U) ? 0 : 1;
    vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(srcParam), m.reps, 1, 1, src1B, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), m.reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(srcZp), m.reps, 1, 1, src1B, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (m.qmin > -128 || m.qmax < 127) {
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), qminF, m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), qmaxF, m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZERO>(), m.reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    QscTinyConvAndStoreI8(qGm, m.N, m.reps, m.reps16, true);
    pipe_barrier(PIPE_MTE3);
}

QSC_INLINE void QscTinyAsymNanReduce(const TinyMetaInfo& m)
{
    QscPadNanTail64(TinyUb::X, m.N, m.repsU);
    vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::X>(), UbF32<TinyUb::X>(), m.reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32<TinyUb::SPOS>(), m.reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), UbF32<TinyUb::SNEG>(), m.reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    if (m.C == 1U && m.repsU == 1U) {
        vcmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        return;
    }
    for (uint32_t cur = m.repsU; cur > 1U;) {
        uint32_t h = cur >> 1;
        uint32_t st = cur - h;
        vmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(TinyUb::W0 + (st << 8)), static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + (st << 8)), static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        cur = st;
    }
    Fold64ToPow2MinMaxNoMask(TinyUb::W0, TinyUb::W1, TinyUb::T0, TinyUb::T1, TinyUb::F4_ASYM, TinyUb::F2_ASYM, m.C);
}

QUANT_NOINLINE void TinyAsymNanVecFastFromUb()
{
    pipe_barrier(PIPE_MTE3);
    GM_ADDR sGm = nullptr; GM_ADDR zGm = nullptr; GM_ADDR qGm = nullptr;
    uint64_t meta = 0ULL;
    float invDenomHi = 0.0f;
    QscTinyLoadArgsFromUb(sGm, zGm, qGm, meta, invDenomHi);
    TinyMetaInfo m = QscTinyUnpackMeta(meta);
    float qminF = static_cast<float>(m.qmin);
    float qmaxF = static_cast<float>(m.qmax);
    SetFullMask();
    vector_dup(UbF32<TinyUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::QMINV>(), qminF, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::SPOS>(), 3.402823466e+38f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::SNEG>(), -3.402823466e+38f, 1, 1, 1, 8, 0);
    vector_dup(UbU32<TinyUb::CMP_N>(), TinyUb::NMASK, 1, 1, 1, 8, 0);
    vector_dup(UbU32<TinyUb::CMP_C>(), TinyUb::CMASK, 1, 1, 1, 8, 0);
    if (m.C == 2U || m.C == 4U) {
        PrepareSmallCTablesScalar(TinyUb::F4_ASYM, TinyUb::F2_ASYM, TinyUb::PACK, m.C);
    }
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<TinyUb::CMP_N>());
    pipe_barrier(PIPE_V);
    QscTinyAsymNanReduce(m);
    QscTinyAsymNanCalib(m.qmin, m.qmax, qminF, qmaxF, invDenomHi);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (m.C == 64U) ? ~0ULL : ((1ULL << m.C) - 1ULL);
    if (__builtin_expect((UbU64<TinyUb::OK>()[0] & colMask) != colMask, 0)) {
        QuantTinySymArgs cargs{static_cast<uint16_t>(m.rows), static_cast<uint16_t>(m.C),
                               static_cast<int16_t>(m.qmin), static_cast<int16_t>(m.qmax), 0U,
                               invDenomHi, static_cast<float>(m.qmax - m.qmin), qminF, qmaxF, 0.0f, 0.0f};
        TinyModeColdAll(sGm, zGm, qGm, cargs, 1U, m.N, m.repsU);
        return;
    }
    QscTinyAsymNanEncode(sGm, zGm, qGm, m, qminF, qmaxF);
}

}  // namespace QuantV4
#endif

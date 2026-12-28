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

#include "qsc_tiny_fast.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

QSC_INLINE void QscTinyAsymReduceRows(uint32_t repsU, bool inlineNan2, uint32_t& srcLo, uint32_t& srcHi)
{
    srcLo = TinyUb::W0;
    srcHi = TinyUb::W1;
    if (repsU == 1U) {
        srcLo = TinyUb::X;
        srcHi = TinyUb::X;
        return;
    }
    if (inlineNan2) {
        vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::X>(), UbF32<TinyUb::X>(), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32<TinyUb::SPOS>(), 2, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), UbF32<TinyUb::SNEG>(), 2, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(TinyUb::W0 + 256U), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + 256U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    uint32_t h0 = repsU >> 1;
    uint32_t st0 = repsU - h0;
    uint8_t h08 = static_cast<uint8_t>(h0);
    vmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(TinyUb::X + (st0 << 8)), h08, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), UbF32Dyn(TinyUb::X + (st0 << 8)), h08, 1, 1, 1, 8, 8, 8);
    if (st0 > h0) {
        uint32_t mOff = h0 << 8;
        vor(UbU16Dyn(TinyUb::W0 + mOff), UbU16Dyn(TinyUb::X + mOff), UbU16Dyn(TinyUb::X + mOff), 1, 1, 1, 1, 8, 8, 8);
        vor(UbU16Dyn(TinyUb::W1 + mOff), UbU16Dyn(TinyUb::X + mOff), UbU16Dyn(TinyUb::X + mOff), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t cur = st0; cur > 1U;) {
        uint32_t h = cur >> 1;
        uint32_t st = cur - h;
        uint8_t h8 = static_cast<uint8_t>(h);
        vmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(TinyUb::W0 + (st << 8)), h8, 1, 1, 1, 8, 8, 8);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + (st << 8)), h8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        cur = st;
    }
}

QSC_INLINE void QscTinyAsymVcMinMaxC24(uint32_t srcLo, uint32_t srcHi, uint32_t C)
{
    if (C == 4U) {
        const uint64_t m0 = 0x1111111111111111ULL;
        for (uint32_t k = 0U; k < 4U; ++k) {
            set_vector_mask(0ULL, m0 << k);
            vcmin(UbF32Dyn(TinyUb::T0 + (k << 5)), UbF32Dyn(srcLo), 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmax(UbF32Dyn(TinyUb::T1 + (k << 5)), UbF32Dyn(srcHi), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        }
    } else {
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vcmin(UbF32<TinyUb::T0>(), UbF32Dyn(srcLo), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(UbF32<TinyUb::T1>(), UbF32Dyn(srcHi), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
        vcmin(UbF32Dyn(TinyUb::T0 + 32U), UbF32Dyn(srcLo), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(UbF32Dyn(TinyUb::T1 + 32U), UbF32Dyn(srcHi), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    SetF32TailMask(8U);
    vgather(UbU32<TinyUb::W0>(), UbU32<TinyUb::PACK>(), TinyUb::T0, 8U, 1);
    vgather(UbU32<TinyUb::W1>(), UbU32<TinyUb::PACK>(), TinyUb::T1, 8U, 1);
    SetFullMaskFast();
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscTinyAsymFoldChannels(uint32_t srcLo, uint32_t srcHi, uint32_t C, uint32_t repsU)
{
    if (C == 4U || C == 2U) {
        QscTinyAsymVcMinMaxC24(srcLo, srcHi, C);
        return;
    }
    if (C == 1U) {
        vcmin(UbF32<TinyUb::W0>(), UbF32Dyn(srcLo), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(UbF32<TinyUb::W1>(), UbF32Dyn(srcHi), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        return;
    }
    if (C == 64U) {
        if (repsU == 1U) {
            vor(UbU16<TinyUb::W0>(), UbU16<TinyUb::X>(), UbU16<TinyUb::X>(), 1, 1, 1, 1, 8, 8, 8);
            vor(UbU16<TinyUb::W1>(), UbU16<TinyUb::X>(), UbU16<TinyUb::X>(), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        return;
    }
    vmin(UbF32<TinyUb::W0>(), UbF32Dyn(srcLo), UbF32Dyn(srcLo + 128U), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<TinyUb::W1>(), UbF32Dyn(srcHi), UbF32Dyn(srcHi + 128U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t s = 16U; s >= 8U && C <= s; s >>= 1) {
        uint32_t shB = s << 2;
        vmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(TinyUb::W0 + shB), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + shB), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscTinyAsymCalib(int32_t qmin, int32_t qmax, float invDenomHi, bool inlineNan2)
{
    vmins(UbF32<TinyUb::T0>(), UbF32<TinyUb::W0>(), 0.0f, 1, 1, 1, 8, 8);
    vmaxs(UbF32<TinyUb::T1>(), UbF32<TinyUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32<TinyUb::T1>(), UbF32<TinyUb::T1>(), UbF32<TinyUb::T0>(), 1, 1, 1, 1, 8, 8, 8);
    vabs(UbF32<TinyUb::W2>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    float tinySpan = static_cast<float>(TINY_THRESH) * static_cast<float>(qmax - qmin);
    vmuls(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::T1>(), invDenomHi, 1, 1, 1, 8, 8);
    vcmpvs_gt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::T1>(), tinySpan, 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 128U), UbF32<TinyUb::T1>(), 1.0e35f, 1, 1, 1, 8, 8);
    if (inlineNan2) {
        set_cmpmask(UbU32<TinyUb::CMP_C>());
        vcmpvs_eq(UbU8Dyn(TinyUb::CMASK + 192U), UbF32<TinyUb::T1>(), 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16<TinyUb::OK2>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 192U), 1, 1, 1, 1, 8, 8, 8);
        vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK2>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
        vdiv(UbF32<TinyUb::INV_ASYM>(), UbF32<TinyUb::ONE>(), UbF32<TinyUb::SCALE>(), 1, 1, 1, 1, 8, 8, 8);
        vcmpv_le(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::W1>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        vdiv(UbF32<TinyUb::INV_ASYM>(), UbF32<TinyUb::DENOM>(), UbF32<TinyUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    }
}

QSC_INLINE void QscTinyAsymMulAndZp(uint32_t C, uint8_t reps, bool inlineNan2)
{
    uint32_t zpSrcOff = TinyUb::QMINV;
    if (C >= 2U && C <= 8U) {
        vmla(UbF32<TinyUb::QMINV>(), UbF32<TinyUb::W2>(), UbF32<TinyUb::INV_ASYM>(), 1, 1, 1, 1, 8, 8, 8);
        vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32<TinyUb::INV_ASYM>(), reps, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    } else {
        zpSrcOff = TinyUb::T0;
        uint32_t srcParam = TinyUb::INV_ASYM;
        vmul(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), UbF32<TinyUb::INV_ASYM>(), 1, 1, 1, 1, 8, 8, 8);
        if (C == 1U) {
            srcParam = TinyUb::SCREP;
            vbrcb(UbU32<TinyUb::SCREP>(), UbU32<TinyUb::INV_ASYM>(), 1, 8, 1);
            pipe_barrier(PIPE_V);
        } else if (C == 16U || C == 32U) {
            srcParam = TinyUb::SCREP;
            Broadcast16Or32To64Fast(TinyUb::SCREP, TinyUb::INV_ASYM, C);
        } else {
            pipe_barrier(PIPE_V);
        }
        vsub(UbF32<TinyUb::T0>(), UbF32<TinyUb::QMINV>(), UbF32<TinyUb::T0>(), 1, 1, 1, 1, 8, 8, 8);
        vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(srcParam), reps, 1, 1, (C <= 8U) ? 0 : 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    vconv_f322f32r(UbF32<TinyUb::ZPF>(), UbF32Dyn(zpSrcOff), 1, 1, 1, 8, 8);
    if (inlineNan2) {
        pipe_barrier(PIPE_V);
        vsub(UbF32<TinyUb::T0>(), UbF32Dyn(zpSrcOff), UbF32<TinyUb::ZPF>(), 1, 1, 1, 1, 8, 8, 8);
        vsel(UbF32<TinyUb::ZPF>(), UbF32<TinyUb::ZPF>(), UbF32<TinyUb::ZERO>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(UbI32<TinyUb::ZPI>(), UbF32<TinyUb::ZPF>(), 1, 1, 1, 8, 8);
    } else {
        vconv_f322s32r(UbI32<TinyUb::ZPI>(), UbF32Dyn(zpSrcOff), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscTinyAsymFinishStore(GM_ADDR qGm, uint32_t N, uint8_t reps, uint8_t reps16)
{
    vconv_f322f16o(UbF16<TinyUb::W2>(), UbF32<TinyUb::W0>(), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    vconv_f162s8r(UbI8<TinyUb::OUT>(), UbF16<TinyUb::W2>(), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(qGm, UbI8<TinyUb::OUT>(), 0, 1, static_cast<uint16_t>(N >> 5), 0, 0);
}

QSC_INLINE void QscTinyAsymEmitSmallC(
    GM_ADDR qGm, const TinyMetaInfo& m, float qminF, float qmaxF, bool inlineNan2)
{
    if (!inlineNan2) {
        vsub(UbF32<TinyUb::T0>(), UbF32<TinyUb::QMINV>(), UbF32<TinyUb::ZPF>(), 1, 1, 1, 1, 8, 8, 8);
        vadd(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZPF>(), m.reps, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vabs(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
        if (__builtin_expect(m.qmin > -128 || m.qmax < 127, 0)) {
            vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), qminF, m.reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T0>(), 0.4999f, 1, 1, 1, 8, 8);
            vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), qmaxF, m.reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            QscTinyConvAndStoreI8(qGm, m.N, m.reps, m.reps16, true);
            return;
        }
        vconv_f322f16o(UbF16<TinyUb::W2>(), UbF32<TinyUb::W0>(), m.reps, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T0>(), 0.4999f, 1, 1, 1, 8, 8);
        vconv_f162s8r(UbI8<TinyUb::OUT>(), UbF16<TinyUb::W2>(), m.reps16, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(qGm, UbI8<TinyUb::OUT>(), 0, 1, static_cast<uint16_t>(m.N >> 5), 0, 0);
        vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        return;
    }
    set_cmpmask(UbU32<TinyUb::CMP_N>());
    vabs(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
    vadd(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZPF>(), m.reps, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(m.qmin > -128 || m.qmax < 127, 0)) {
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), qminF, m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), qmaxF, m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZERO>(), 2, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T0>(), 0.4999f, 1, 1, 1, 8, 8);
    QscTinyAsymFinishStore(qGm, m.N, m.reps, m.reps16);
}

QSC_INLINE void QscTinyAsymEmitOtherC(
    GM_ADDR qGm, const TinyMetaInfo& m, float qminF, float qmaxF, bool inlineNan2)
{
    uint32_t srcZp = TinyUb::ZPF;
    if (!inlineNan2) {
        vsub(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), UbF32<TinyUb::ZPF>(), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vabs(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
    }
    if (m.C == 1U) {
        srcZp = TinyUb::ZPREP;
        vbrcb(UbU32<TinyUb::ZPREP>(), UbU32<TinyUb::ZPF>(), 1, 8, 1);
        pipe_barrier(PIPE_V);
    } else if (m.C == 16U || m.C == 32U) {
        srcZp = TinyUb::ZPREP;
        Broadcast16Or32To64Fast(TinyUb::ZPREP, TinyUb::ZPF, m.C);
    } else {
        pipe_barrier(PIPE_V);
    }
    if (!inlineNan2) {
        vabs(UbF32<TinyUb::T0>(), UbF32<TinyUb::T0>(), 1, 1, 1, 8, 8);
    } else {
        set_cmpmask(UbU32<TinyUb::CMP_N>());
        vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T0>(), 0.4999f, 1, 1, 1, 8, 8);
    }
    vadd(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(srcZp), m.reps, 1, 1, (m.C <= 8U) ? 0 : 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (!inlineNan2) {
        vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::T0>(), 0.4999f, 1, 1, 1, 8, 8);
    }
    if (__builtin_expect(m.qmin > -128 || m.qmax < 127, 0)) {
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), qminF, m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), qmaxF, m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (inlineNan2) {
        vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZERO>(), 2, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    QscTinyAsymFinishStore(qGm, m.N, m.reps, m.reps16);
}

QSC_INLINE void QscTinyAsymInit(const TinyMetaInfo& m, float qminF, bool inlineNan2)
{
    vector_dup(UbF32<TinyUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::QMINV>(), qminF, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::DENOM>(), static_cast<float>(m.qmax - m.qmin), 1, 1, 1, 8, 0);
    if (m.C == 2U || m.C == 4U) {
        PrepareVcGatherPackAsync(TinyUb::PACK, m.C);
    }
    if (inlineNan2) {
        vector_dup(UbF32<TinyUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32<TinyUb::SPOS>(), 3.402823466e+38f, 1, 1, 1, 8, 0);
        vector_dup(UbF32<TinyUb::SNEG>(), -3.402823466e+38f, 1, 1, 1, 8, 0);
        vector_dup(UbU32<TinyUb::CMP_N>(), TinyUb::NMASK, 1, 1, 1, 8, 0);
        vector_dup(UbU32<TinyUb::CMP_C>(), TinyUb::CMASK, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_cmpmask(UbU32<TinyUb::CMP_N>());
    }
}

QSC_INLINE void QuantTinyAsymBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    copy_gm_to_ubuf(UbF32<TinyUb::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(xGm)),
                    0, 1, static_cast<uint16_t>((meta >> 35) & 0x1FFFULL), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    AscendC::ICachePreLoad(2);
    SetFullMask();
    TinyMetaInfo m = QscTinyUnpackMeta(meta);
    float qminF = static_cast<float>(m.qmin);
    float qmaxF = static_cast<float>(m.qmax);
    bool inlineNan2 = (m.repsU == 2U);
    QscTinyAsymInit(m, qminF, inlineNan2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect((m.N & 63U) != 0U, 0)) {
        if (m.C == 2U || m.C == 4U) {
            wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        }
        QscTinySaveArgsToUb(sGm, zGm, qGm, meta, invDenomHi);
        TinyAsymNanVecFastFromUb();
        return;
    }
    uint32_t srcLo = TinyUb::W0;
    uint32_t srcHi = TinyUb::W1;
    QscTinyAsymReduceRows(m.repsU, inlineNan2, srcLo, srcHi);
    QscTinyAsymFoldChannels(srcLo, srcHi, m.C, m.repsU);
    QscTinyAsymCalib(m.qmin, m.qmax, invDenomHi, inlineNan2);
    QscTinyAsymMulAndZp(m.C, m.reps, inlineNan2);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    QscTinyStoreScaleZp(sGm, zGm, m.C, m.alSZ);
    if (m.C >= 2U && m.C <= 8U) {
        QscTinyAsymEmitSmallC(qGm, m, qminF, qmaxF, inlineNan2);
    } else {
        QscTinyAsymEmitOtherC(qGm, m, qminF, qmaxF, inlineNan2);
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (m.C == 64U) ? ~0ULL : ((1ULL << m.C) - 1ULL);
    if (__builtin_expect((UbU64<TinyUb::OK>()[0] & colMask) == colMask, 1)) {
        return;
    }
    QscTinySaveArgsToUb(sGm, zGm, qGm, meta, invDenomHi);
    TinyAsymNanVecFastFromUb();
}

}  // namespace QuantV4
#endif

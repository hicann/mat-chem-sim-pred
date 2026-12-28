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

#include "qsc_tiny_nan.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct TinyGenUb : PackedUbBase {
    static constexpr uint32_t ZERO = 0x24100U;
    static constexpr uint32_t ONE = 0x24200U;
    static constexpr uint32_t SPOS = 0x24300U;
    static constexpr uint32_t SNEG = 0x24400U;
    static constexpr uint32_t INV = 0x24500U;
    static constexpr uint32_t PRE = 0x24600U;
    static constexpr uint32_t ZPF = 0x24700U;
    static constexpr uint32_t SCALE = 0x24800U;
    static constexpr uint32_t ZPI = 0x24900U;
    static constexpr uint32_t CMP = 0x24A00U;
    static constexpr uint32_t T0 = 0x24C00U;
    static constexpr uint32_t T1 = 0x24F00U;
    static constexpr uint32_t T2 = 0x25000U;
    static constexpr uint32_t T3 = 0x25300U;
};

QSC_INLINE uint32_t QscTinyGenVecFold(uint32_t R, uint32_t C, uint8_t reps, uint32_t mode)
{
    uint32_t rowUnit = RowAlignUnit(C);
    uint32_t curR = R;
    if (mode == 1U) {
        vsel(UbF32<TinyGenUb::W0>(), UbF32<TinyGenUb::X>(), UbF32<TinyGenUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        vsel(UbF32<TinyGenUb::W1>(), UbF32<TinyGenUb::X>(), UbF32<TinyGenUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    } else {
        vabs(UbF32<TinyGenUb::W1>(), UbF32<TinyGenUb::X>(), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32<TinyGenUb::W1>(), UbF32<TinyGenUb::W1>(), UbF32<TinyGenUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    }
    pipe_barrier(PIPE_V);
    while (curR > rowUnit) {
        uint32_t halfR = (curR + 1U) >> 1;
        uint32_t strideR = (halfR <= rowUnit) ? rowUnit : (((halfR + rowUnit - 1U) / rowUnit) * rowUnit);
        uint32_t cnt = (curR - strideR) * C;
        uint32_t off1 = (strideR * C) << 2;
        if (mode == 1U) {
            VecMinRange(TinyGenUb::W0, TinyGenUb::W0, TinyGenUb::W0 + off1, cnt);
        }
        VecMaxRange(TinyGenUb::W1, TinyGenUb::W1, TinyGenUb::W1 + off1, cnt);
        pipe_barrier(PIPE_V);
        curR = strideR;
    }
    return curR;
}

QSC_INLINE void QscTinyGenScalarTail(uint32_t curR, uint32_t C, uint32_t mode)
{
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ float* w0p = UbF32<TinyGenUb::W0>();
    __ubuf__ float* w1p = UbF32<TinyGenUb::W1>();
    for (uint32_t c = 0U; c < C; ++c) {
        float lo = (mode == 1U) ? w0p[c] : 0.0f;
        float hi = w1p[c];
        for (uint32_t r = 1U; r < curR; ++r) {
            if (mode == 1U && w0p[r * C + c] < lo) {
                lo = w0p[r * C + c];
            }
            if (w1p[r * C + c] > hi) {
                hi = w1p[r * C + c];
            }
        }
        if (mode == 1U) {
            w0p[c] = lo;
        }
        w1p[c] = hi;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

QSC_INLINE void QscTinyGenCalib(QuantArgs args, uint32_t C, bool& hasTiny, bool& hasZero)
{
    if (args.mode == 1U) {
        CalibVec64Asym(TinyGenUb::W0, TinyGenUb::W1, TinyGenUb::SCALE, TinyGenUb::ZPI, TinyGenUb::ZPF,
                       TinyGenUb::INV, TinyGenUb::PRE, TinyGenUb::T0, TinyGenUb::T1, TinyGenUb::T2,
                       TinyGenUb::T3, TinyGenUb::ZERO, TinyGenUb::ONE, TinyGenUb::CMASK, TinyGenUb::CMP,
                       C, args.qmin, args.qmax, args.invDenomHi, args.denomF, args.qminF, args.qmaxF, hasTiny, hasZero);
    } else {
        CalibVecSymWithInv(TinyGenUb::W1, TinyGenUb::SCALE, TinyGenUb::ZPI, TinyGenUb::INV, TinyGenUb::PRE,
                           TinyGenUb::T0, TinyGenUb::T1, TinyGenUb::T2, TinyGenUb::T3, TinyGenUb::ONE,
                           TinyGenUb::CMASK, TinyGenUb::CMP, C, 1U, args.mode, args.invDenomHi, args.denomF,
                           hasTiny, hasZero);
    }
}

QSC_INLINE void QuantTinyGeneralBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    uint32_t R = args.rows;
    uint32_t C = args.channels;
    uint32_t N = R * C;
    uint32_t repsU = (N + 63U) >> 6;
    uint8_t reps = static_cast<uint8_t>(repsU);
    SetFullMask();
    LoadAlignF32(TinyGenUb::X, reinterpret_cast<const __gm__ float*>(xGm), N);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vector_dup(UbF32<TinyGenUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyGenUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    if (args.mode == 1U) {
        vector_dup(UbF32<TinyGenUb::SPOS>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
        vector_dup(UbF32<TinyGenUb::SNEG>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    } else {
        vector_dup(UbF32<TinyGenUb::SNEG>(), -1.0f, 1, 1, 1, 8, 0);
    }
    SetCmpMaskAddr(TinyGenUb::CMP, TinyGenUb::NMASK);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QscPadNanTail64(TinyGenUb::X, N, repsU);
    vcmpv_eq(UbU8<TinyGenUb::NMASK>(), UbF32<TinyGenUb::X>(), UbF32<TinyGenUb::X>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t curR = QscTinyGenVecFold(R, C, reps, args.mode);
    if (curR > 1U) {
        QscTinyGenScalarTail(curR, C, args.mode);
    }
    bool hasTiny = false;
    bool hasZero = false;
    QscTinyGenCalib(args, C, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreAlignB32(sGm, TinyGenUb::SCALE, C);
    StoreAlignB32(zGm, TinyGenUb::ZPI, C);
    EncodePackedGeneralInUB(TinyGenUb::X, TinyGenUb::W0, TinyGenUb::W1, TinyGenUb::W2, TinyGenUb::OUT,
                            TinyGenUb::NMASK, TinyGenUb::BMASK, TinyGenUb::BTREE, TinyGenUb::ZERO,
                            TinyGenUb::INV, TinyGenUb::PRE, TinyGenUb::ZPF, TinyGenUb::ZPI, TinyGenUb::SCALE,
                            TinyGenUb::T0, TinyGenUb::T1, TinyGenUb::T2, TinyGenUb::CMASK, TinyGenUb::CMP,
                            R, C, args.mode, args.qmin, args.qmax, args.qminF, args.qmaxF, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm), TinyGenUb::OUT, N);
    pipe_barrier(PIPE_MTE3);
}

QSC_INLINE void QscTinyVcMaxC2OrC4(uint32_t C)
{
    if (C == 2U) {
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vcmax(UbF32<TinyUb::T0>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
        vcmax(UbF32Dyn(TinyUb::T0 + 32U), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    } else {
        set_vector_mask(0ULL, 0x1111111111111111ULL);
        vcmax(UbF32<TinyUb::T0>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_vector_mask(0ULL, 0x2222222222222222ULL);
        vcmax(UbF32Dyn(TinyUb::T0 + 32U), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_vector_mask(0ULL, 0x4444444444444444ULL);
        vcmax(UbF32Dyn(TinyUb::T0 + 64U), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_vector_mask(0ULL, 0x8888888888888888ULL);
        vcmax(UbF32Dyn(TinyUb::T0 + 96U), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    SetF32TailMask(8U);
    vgather(UbU32<TinyUb::W1>(), UbU32<TinyUb::PACK>(), TinyUb::T0, 8U, 1);
    SetFullMaskFast();
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscTinyM0SmallReduce(uint32_t C, uint32_t N, uint32_t repsU, uint8_t reps)
{
    if (C == 1U && N <= 64U) {
        if (N < 64U) {
            set_vector_mask(0ULL, (1ULL << N) - 1ULL);
        }
        vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        if (N < 64U) {
            SetFullMaskFast();
        }
        pipe_barrier(PIPE_V);
        return;
    }
    if (__builtin_expect((N & 32U) != 0U, 0)) {
        set_vector_mask(0ULL, 0xFFFFFFFF00000000ULL);
        vector_dup(UbF32Dyn(TinyUb::X + ((repsU - 1U) << 8)), 0.0f, 1, 1, 1, 8, 0);
        SetFullMaskFast();
        pipe_barrier(PIPE_V);
    }
    vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (repsU == 2U) {
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + 256U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (C == 8U) {
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + 128U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + 64U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + 32U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (C == 1U) {
        vcmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
    } else {
        QscTinyVcMaxC2OrC4(C);
    }
}

QSC_INLINE void QscTinyM0SmallCalibEncode(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, const TinyMetaInfo& m, float invDenomHi)
{
    vcmpvs_gt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::W1>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 128U), UbF32<TinyUb::W1>(), 1.0e35f, 1, 1, 1, 8, 8);
    vmuls(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::W1>(), invDenomHi, 1, 1, 1, 8, 8);
    if (m.C == 2U) {
        vcmpvs_eq(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16<TinyUb::OK2>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
        vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK2>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    } else {
        pipe_barrier(PIPE_V);
        vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    QscTinyStoreScaleZp(sGm, zGm, m.C, m.alSZ);
    uint32_t srcParam = TinyUb::SCALE;
    if (m.C == 1U) {
        srcParam = TinyUb::SCREP;
        vbrcb(UbU32<TinyUb::SCREP>(), UbU32<TinyUb::SCALE>(), 1, 8, 1);
        pipe_barrier(PIPE_V);
    }
    vdiv(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(srcParam), m.reps, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(m.qmin > -m.qmax, 0)) {
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), static_cast<float>(m.qmin), m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), static_cast<float>(m.qmax), m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    QscTinyConvAndStoreI8(qGm, m.N, m.reps, 1, m.alXQ);
}

QSC_INLINE void QuantTinyM0SmallBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    TinyMetaInfo m = QscTinyUnpackMeta(meta);
    if (__builtin_expect(m.alXQ, 1)) {
        copy_gm_to_ubuf(UbF32<TinyUb::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(xGm)),
                        0, 1, static_cast<uint16_t>((meta >> 35) & 0x1FFFULL), 0, 0);
    } else {
        LoadAlignF32(TinyUb::X, reinterpret_cast<const __gm__ float*>(xGm), m.N);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    AscendC::ICachePreLoad(2);
    SetFullMask();
    vector_dup(UbI32<TinyUb::ZPI>(), 0, 1, 1, 1, 8, 0);
    if (m.C == 2U || m.C == 4U) {
        PrepareVcGatherPackAsync(TinyUb::PACK, m.C);
    }
    if (m.C == 2U) {
        vector_dup(UbF32<TinyUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbU32<TinyUb::CMP_C>(), TinyUb::CMASK, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_cmpmask(UbU32<TinyUb::CMP_C>());
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QscTinyM0SmallReduce(m.C, m.N, m.repsU, m.reps);
    QscTinyM0SmallCalibEncode(sGm, zGm, qGm, m, invDenomHi);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (1ULL << m.C) - 1ULL;
    if (__builtin_expect((UbU64<TinyUb::OK>()[0] & colMask) == colMask, 1)) {
        return;
    }
    QscTinySaveArgsToUb(sGm, zGm, qGm, meta, invDenomHi);
    TinySymNanVecFastFromUb();
}

QSC_INLINE void QscTinySymFastReduce(uint32_t C, uint32_t N, uint32_t repsU, uint8_t reps, bool inlineNan)
{
    if (__builtin_expect((N & 32U) != 0U, 0)) {
        set_vector_mask(0ULL, 0xFFFFFFFF00000000ULL);
        vector_dup(UbF32Dyn(TinyUb::X + ((repsU - 1U) << 8)), 0.0f, 1, 1, 1, 8, 0);
        SetFullMaskFast();
        pipe_barrier(PIPE_V);
    }
    if (inlineNan) {
        set_cmpmask(UbU32<TinyUb::CMP_N>());
        vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::X>(), UbF32<TinyUb::X>(), reps, 1, 1, 1, 8, 8, 8);
        vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32<TinyUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        set_cmpmask(UbU32<TinyUb::CMP_C>());
    } else {
        vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (repsU == 2U) {
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + 256U), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (repsU > 2U) {
        TreeFoldPitch64MaxBF(TinyUb::W1, TinyUb::W2, repsU);
    }
    if (C == 2U || C == 4U) {
        QscTinyVcMaxC2OrC4(C);
    } else if (C == 1U) {
        vcmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
    } else if (C < 64U) {
        for (uint32_t s = 32U; s >= 8U && C <= s; s >>= 1) {
            vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + (s << 2)), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

QSC_INLINE void QscTinySymFastCalib(bool isM3, bool useDirectDiv, int32_t qmax, float invDenomHi)
{
    vcmpvs_gt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::W1>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(TinyUb::CMASK + 128U), UbF32<TinyUb::W1>(), 1.0e35f, 1, 1, 1, 8, 8);
    if (!isM3) {
        vcmpvs_eq(UbU8Dyn(TinyUb::CMASK + 64U), UbF32<TinyUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
        vmuls(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::W1>(), invDenomHi, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vor(UbU16<TinyUb::OK2>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 64U), 1, 1, 1, 1, 8, 8, 8);
        vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::ONE>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::OK2>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (!useDirectDiv) {
            vdiv(UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::ONE>(), UbF32<TinyUb::SCALE>(), 1, 1, 1, 1, 8, 8, 8);
        }
        return;
    }
    vand(UbU16<TinyUb::T1>(), UbU16<TinyUb::W1>(), UbU16<TinyUb::T3>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<TinyUb::OK>(), UbU16<TinyUb::CMASK>(), UbU16Dyn(TinyUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    vsub(UbI32<TinyUb::T1>(), UbI32<TinyUb::T1>(), UbI32<TinyUb::T2>(), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    pipe_barrier(PIPE_V);
    QscTinyM3CalibCore(qmax);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
}

QSC_INLINE void QscTinySymFastInit(const TinyMetaInfo& m, bool inlineNan)
{
    vector_dup(UbI32<TinyUb::ZPI>(), 0, 1, 1, 1, 8, 0);
    vector_dup(UbU32<TinyUb::CMP_C>(), TinyUb::CMASK, 1, 1, 1, 8, 0);
    if (m.isM3) {
        int32_t denomExp = static_cast<int32_t>(63U - Clz64Fast(static_cast<uint64_t>(m.qmax))) << 23;
        vector_dup(UbU32<TinyUb::T3>(), 0x7F800000U, 1, 1, 1, 8, 0);
        vector_dup(UbU32<TinyUb::INVC>(), 0x7F000000U, 1, 1, 1, 8, 0);
        vector_dup(UbI32<TinyUb::T2>(), denomExp, 1, 1, 1, 8, 0);
    } else {
        vector_dup(UbF32<TinyUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
        if (inlineNan) {
            vector_dup(UbF32<TinyUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(UbU32<TinyUb::CMP_N>(), TinyUb::NMASK, 1, 1, 1, 8, 0);
        }
    }
    if (m.C == 2U || m.C == 4U) {
        PrepareVcGatherPackAsync(TinyUb::PACK, m.C);
    }
    pipe_barrier(PIPE_V);
    set_cmpmask(UbU32<TinyUb::CMP_C>());
}

QSC_INLINE void QscTinySymFastEncode(
    GM_ADDR qGm, const TinyMetaInfo& m, bool useDirectDiv, bool inlineNan)
{
    uint32_t baseP = useDirectDiv ? TinyUb::SCALE : TinyUb::INV_SYM;
    uint32_t srcParam = baseP;
    if (m.C == 1U) {
        srcParam = TinyUb::SCREP;
        vbrcb(UbU32<TinyUb::SCREP>(), UbU32Dyn(baseP), 1, 8, 1);
        pipe_barrier(PIPE_V);
    } else if (m.C == 16U || m.C == 32U) {
        srcParam = TinyUb::SCREP;
        Broadcast16Or32To64Fast(TinyUb::SCREP, baseP, m.C);
    }
    if (inlineNan) {
        set_cmpmask(UbU32<TinyUb::CMP_N>());
    }
    uint8_t s1B = (m.C <= 8U) ? 0 : 1;
    if (useDirectDiv) {
        vdiv(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(srcParam), m.reps, 1, 1, s1B, 8, 8, 0);
    } else {
        vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(srcParam), m.reps, 1, 1, s1B, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    if (__builtin_expect(m.qmin > -m.qmax, 0)) {
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), static_cast<float>(m.qmin), m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), static_cast<float>(m.qmax), m.reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (inlineNan) {
        vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZERO>(), m.reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    QscTinyConvAndStoreI8(qGm, m.N, m.reps, m.reps16, true);
}

QSC_INLINE void QuantTinySymFastBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    copy_gm_to_ubuf(UbF32<TinyUb::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(xGm)),
                    0, 1, static_cast<uint16_t>((meta >> 35) & 0x1FFFULL), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    AscendC::ICachePreLoad(2);
    SetFullMask();
    TinyMetaInfo m = QscTinyUnpackMeta(meta);
    bool inlineNan = (!m.isM3) && (m.repsU >= 4U) && (m.repsU <= 16U);
    QscTinySymFastInit(m, inlineNan);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QscTinySymFastReduce(m.C, m.N, m.repsU, m.reps, inlineNan);
    bool useDirectDiv = (!m.isM3) && (m.repsU <= 2U);
    QscTinySymFastCalib(m.isM3, useDirectDiv, m.qmax, invDenomHi);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    QscTinyStoreScaleZp(sGm, zGm, m.C, m.alSZ);
    if (!m.isM3 && !useDirectDiv) {
        pipe_barrier(PIPE_V);
    }
    QscTinySymFastEncode(qGm, m, useDirectDiv, inlineNan);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (m.C == 64U) ? ~0ULL : ((1ULL << m.C) - 1ULL);
    if (__builtin_expect((UbU64<TinyUb::OK>()[0] & colMask) == colMask, 1)) {
        return;
    }
    QscTinySaveArgsToUb(sGm, zGm, qGm, meta, invDenomHi);
    TinySymNanVecFastFromUb();
}

}  // namespace QuantV4
#endif

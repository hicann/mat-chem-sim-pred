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

#include "qsc_tiny_asym.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct Pct2AColdUb : PackedUbBase {
    static constexpr uint32_t ZERO = 0x24800U;
    static constexpr uint32_t ONE = 0x24900U;
    static constexpr uint32_t NEG1 = 0x24A00U;
    static constexpr uint32_t SPOS = 0x24B00U;
    static constexpr uint32_t SNEG = 0x24C00U;
    static constexpr uint32_t CNTV = 0x24D00U;
    static constexpr uint32_t MIN1 = 0x24E00U;
    static constexpr uint32_t MAX1 = 0x24F00U;
    static constexpr uint32_t MIN2 = 0x25000U;
    static constexpr uint32_t MAX2 = 0x25100U;
    static constexpr uint32_t EQMN = 0x25200U;
    static constexpr uint32_t EQMX = 0x25300U;
    static constexpr uint32_t W0V = 0x25400U;
    static constexpr uint32_t W1V = 0x25500U;
    static constexpr uint32_t RAD = 0x25600U;
    static constexpr uint32_t SCREP = 0x25700U;
    static constexpr uint32_t SCALE = 0x25800U;
    static constexpr uint32_t ZPI = 0x25900U;
    static constexpr uint32_t CMP = 0x25A00U;
    static constexpr uint32_t T0 = 0x25C00U;
    static constexpr uint32_t T1 = 0x25F00U;
    static constexpr uint32_t T2 = 0x26000U;
    static constexpr uint32_t T3 = 0x26300U;
};

QSC_INLINE void QscPct2AColdFindExtrema(uint32_t C, uint32_t N, uint32_t repsU, uint8_t reps)
{
    SetFullMask();
    vector_dup(UbF32<Pct2AColdUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2AColdUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2AColdUb::NEG1>(), -1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2AColdUb::SPOS>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2AColdUb::SNEG>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    QscPadNanTail64(Pct2AColdUb::X, N, repsU);
    SetCmpMaskAddr(Pct2AColdUb::CMP, Pct2AColdUb::NMASK);
    vcmpv_eq(UbU8<Pct2AColdUb::NMASK>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::X>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::ONE>(), UbF32<Pct2AColdUb::ZERO>(), reps, 1, 1, 1, 8, 0, 0, VSEL_TENSOR);
    vsel(UbF32<Pct2AColdUb::W1>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32<Pct2AColdUb::W2>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    if (repsU > 1U) {
        TreeFoldPitch64Add(Pct2AColdUb::W0, repsU);
        TreeFoldPitch64Min(Pct2AColdUb::W1, repsU);
        TreeFoldPitch64Max(Pct2AColdUb::W2, repsU);
    }
    Fold64ToPow2Add(Pct2AColdUb::W0, Pct2AColdUb::T0, Pct2AColdUb::CMASK, C);
    Fold64ToPow2MinMax(Pct2AColdUb::W1, Pct2AColdUb::W2, Pct2AColdUb::T0, Pct2AColdUb::T1, Pct2AColdUb::CMASK, C);
    vadds(UbF32<Pct2AColdUb::CNTV>(), UbF32<Pct2AColdUb::W0>(), 0.0f, 1, 1, 1, 8, 8);
    vadds(UbF32<Pct2AColdUb::MIN1>(), UbF32<Pct2AColdUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
    vadds(UbF32<Pct2AColdUb::MAX1>(), UbF32<Pct2AColdUb::W2>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ReplicateAnyPow2InV(Pct2AColdUb::MIN1, Pct2AColdUb::T0, Pct2AColdUb::T1, Pct2AColdUb::T2, Pct2AColdUb::CMASK, Pct2AColdUb::CMP, C);
    ReplicateAnyPow2InV(Pct2AColdUb::MAX1, Pct2AColdUb::T0, Pct2AColdUb::T1, Pct2AColdUb::T2, Pct2AColdUb::CMASK, Pct2AColdUb::CMP, C);
}

QSC_INLINE void QscPct2AColdFindSecond(uint32_t C, uint32_t repsU, uint8_t reps)
{
    SetCmpMaskAddr(Pct2AColdUb::CMP, Pct2AColdUb::CMASK);
    vcmpv_gt(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::MIN1>(), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::MIN1>(), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::W1>(), UbF32<Pct2AColdUb::ONE>(), UbF32<Pct2AColdUb::ZERO>(), reps, 1, 1, 1, 8, 0, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    if (repsU > 1U) {
        TreeFoldPitch64Min(Pct2AColdUb::W0, repsU);
        TreeFoldPitch64Add(Pct2AColdUb::W1, repsU);
    }
    Fold64ToPow2Min(Pct2AColdUb::W0, Pct2AColdUb::T0, Pct2AColdUb::CMASK, C);
    Fold64ToPow2Add(Pct2AColdUb::W1, Pct2AColdUb::T0, Pct2AColdUb::CMASK, C);
    vadds(UbF32<Pct2AColdUb::MIN2>(), UbF32<Pct2AColdUb::W0>(), 0.0f, 1, 1, 1, 8, 8);
    vadds(UbF32<Pct2AColdUb::EQMN>(), UbF32<Pct2AColdUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    SetCmpMaskAddr(Pct2AColdUb::CMP, Pct2AColdUb::CMASK);
    vcmpv_lt(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::MAX1>(), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::MAX1>(), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::W1>(), UbF32<Pct2AColdUb::ONE>(), UbF32<Pct2AColdUb::ZERO>(), reps, 1, 1, 1, 8, 0, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    if (repsU > 1U) {
        TreeFoldPitch64Max(Pct2AColdUb::W0, repsU);
        TreeFoldPitch64Add(Pct2AColdUb::W1, repsU);
    }
    Fold64ToPow2Max(Pct2AColdUb::W0, Pct2AColdUb::T0, Pct2AColdUb::CMASK, C);
    Fold64ToPow2Add(Pct2AColdUb::W1, Pct2AColdUb::T0, Pct2AColdUb::CMASK, C);
    vadds(UbF32<Pct2AColdUb::MAX2>(), UbF32<Pct2AColdUb::W0>(), 0.0f, 1, 1, 1, 8, 8);
    vadds(UbF32<Pct2AColdUb::EQMX>(), UbF32<Pct2AColdUb::W1>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2AColdLerpCalib(QuantPctFastArgs args, uint32_t R, uint32_t C)
{
    SetCmpMaskAddr(Pct2AColdUb::CMP, Pct2AColdUb::CMASK);
    vcmpvs_ge(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::EQMN>(), 1.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::MIN2>(), UbF32<Pct2AColdUb::MIN1>(), UbF32<Pct2AColdUb::MIN2>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::EQMX>(), 1.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::MAX2>(), UbF32<Pct2AColdUb::MAX1>(), UbF32<Pct2AColdUb::MAX2>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vadds(UbF32<Pct2AColdUb::T0>(), UbF32<Pct2AColdUb::CNTV>(), -1.0f, 1, 1, 1, 8, 8);
    vector_dup(UbF32<Pct2AColdUb::T1>(), args.w0FullF, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2AColdUb::T2>(), args.w1RemFullF, 1, 1, 1, 8, 0);
    vcmpvs_eq(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::CNTV>(), static_cast<float>(static_cast<int32_t>(R)), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2AColdUb::W0V>(), UbF32<Pct2AColdUb::T0>(), args.qLoF, 1, 1, 1, 8, 8);
    vmuls(UbF32<Pct2AColdUb::W1V>(), UbF32<Pct2AColdUb::T0>(), args.oneMinusQHiF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::W0V>(), UbF32<Pct2AColdUb::T1>(), UbF32<Pct2AColdUb::W0V>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    vsel(UbF32<Pct2AColdUb::W1V>(), UbF32<Pct2AColdUb::T2>(), UbF32<Pct2AColdUb::W1V>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    LerpPctRadiusVec64(Pct2AColdUb::MIN1, Pct2AColdUb::MIN2, Pct2AColdUb::MAX2, Pct2AColdUb::MAX1,
                       Pct2AColdUb::W0V, Pct2AColdUb::W1V, Pct2AColdUb::RAD,
                       Pct2AColdUb::T0, Pct2AColdUb::T1, Pct2AColdUb::T2, Pct2AColdUb::T3,
                       Pct2AColdUb::CMASK, Pct2AColdUb::CMP);
    vabs(UbF32<Pct2AColdUb::T0>(), UbF32<Pct2AColdUb::MAX1>(), 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::CNTV>(), 1.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::RAD>(), UbF32<Pct2AColdUb::T0>(), UbF32<Pct2AColdUb::RAD>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8<Pct2AColdUb::CMASK>(), UbF32<Pct2AColdUb::CNTV>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<Pct2AColdUb::RAD>(), UbF32<Pct2AColdUb::NEG1>(), UbF32<Pct2AColdUb::RAD>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    CalibVecSymZeroStall(Pct2AColdUb::RAD, Pct2AColdUb::SCALE, Pct2AColdUb::ZPI,
                         Pct2AColdUb::T0, Pct2AColdUb::T1, Pct2AColdUb::T2, Pct2AColdUb::T3,
                         Pct2AColdUb::ONE, Pct2AColdUb::CMASK, Pct2AColdUb::CMP,
                         C, 1U, args.invDenomHi, args.denomF);
}

QSC_INLINE void QscPct2AColdEncode(
    GM_ADDR qGm, QuantPctFastArgs args, uint32_t C, uint32_t N, uint32_t repsU, uint8_t reps, uint8_t reps16)
{
    vadds(UbF32<Pct2AColdUb::SCREP>(), UbF32<Pct2AColdUb::SCALE>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    ReplicateAnyPow2InV(Pct2AColdUb::SCREP, Pct2AColdUb::T0, Pct2AColdUb::T1, Pct2AColdUb::T2,
                        Pct2AColdUb::CMASK, Pct2AColdUb::CMP, C);
    SetCmpMaskAddr(Pct2AColdUb::CMP, Pct2AColdUb::NMASK);
    vdiv(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::X>(), UbF32<Pct2AColdUb::SCREP>(), reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8<Pct2AColdUb::NMASK>(), UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W0>(), reps, 1, 1, 1, 8, 8, 8);
    vmaxs(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W0>(), args.qminF, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W0>(), args.qmaxF, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<Pct2AColdUb::W1>(), UbF32<Pct2AColdUb::W0>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W0>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(UbU8<Pct2AColdUb::BMASK>(), UbF32<Pct2AColdUb::W0>(), static_cast<float>(BOUND_VDIV_SYM), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    EmitAnyBitGeneric(Pct2AColdUb::BMASK, Pct2AColdUb::BTREE, repsU);
    vsel(UbF32<Pct2AColdUb::W1>(), UbF32<Pct2AColdUb::W1>(), UbF32<Pct2AColdUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16<Pct2AColdUb::W0>(), UbF32<Pct2AColdUb::W1>(), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8<Pct2AColdUb::OUT>(), UbF16<Pct2AColdUb::W0>(), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(ReadAnyBitGeneric(Pct2AColdUb::BMASK, Pct2AColdUb::BTREE, repsU) != 0ULL, 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        FixBoundaryPackedDirectI8Cold(Pct2AColdUb::X, Pct2AColdUb::OUT, Pct2AColdUb::BMASK, Pct2AColdUb::BTREE,
                                      Pct2AColdUb::SCALE, Pct2AColdUb::ZPI, N, C, 2U, args.qmin, args.qmax, true);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        SetFullMask();
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm), Pct2AColdUb::OUT, N);
    pipe_barrier(PIPE_MTE3);
}

QUANT_NOINLINE void Pct2AColdAll(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctFastArgs args, uint32_t N, uint32_t repsU)
{
    uint32_t R = args.rows;
    uint32_t C = args.channels;
    uint8_t reps = static_cast<uint8_t>(repsU);
    uint8_t reps16 = static_cast<uint8_t>((N + 127U) >> 7);
    QscPct2AColdFindExtrema(C, N, repsU, reps);
    QscPct2AColdFindSecond(C, repsU, reps);
    QscPct2AColdLerpCalib(args, R, C);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreAlignB32(sGm, Pct2AColdUb::SCALE, C);
    StoreAlignB32(zGm, Pct2AColdUb::ZPI, C);
    QscPct2AColdEncode(qGm, args, C, N, repsU, reps, reps16);
}

QUANT_NOINLINE void Pct2AColdFromUb()
{
    constexpr uint32_t OFF_SAVED = 0x24C00U;
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(OFF_SAVED));
    volatile __ubuf__ float* svF = reinterpret_cast<volatile __ubuf__ float*>(static_cast<uint64_t>(OFF_SAVED + 32U));
    GM_ADDR sGm = reinterpret_cast<GM_ADDR>(svU[0]);
    GM_ADDR zGm = reinterpret_cast<GM_ADDR>(svU[1]);
    GM_ADDR qGm = reinterpret_cast<GM_ADDR>(svU[2]);
    uint64_t meta = svU[3];
    float invDenomHi = svF[0];
    float denomF = svF[1];
    float w0mF = svF[2];
    float w1mF = svF[3];
    float qLoF = svF[4];
    float oneMinusQHiF = svF[5];
    uint32_t rows = static_cast<uint32_t>(meta & 0xFFFFULL);
    uint32_t C = static_cast<uint32_t>((meta >> 16) & 0xFFULL);
    uint32_t lerpFlags = static_cast<uint32_t>((meta >> 24) & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>((meta >> 32) & 0xFFFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>((meta >> 48) & 0xFFFFULL));
    uint32_t N = rows * C;
    uint32_t repsU = (N + 63U) >> 6;
    pipe_barrier(PIPE_MTE3);
    float w0FullF = ((lerpFlags & 1U) != 0U) ? w0mF : (1.0f - w0mF);
    float w1RemFullF = ((lerpFlags & 2U) != 0U) ? w1mF : (1.0f - w1mF);
    QuantPctFastArgs fargs{
        static_cast<uint16_t>(rows), static_cast<uint16_t>(C),
        static_cast<int16_t>(qmin), static_cast<int16_t>(qmax),
        0U, static_cast<uint16_t>(rows - 2U),
        lerpFlags, 0U, invDenomHi, denomF, static_cast<float>(qmin), static_cast<float>(qmax),
        static_cast<float>(qmax - 1), qLoF, oneMinusQHiF, w0FullF, w1RemFullF, w0mF, w1mF, 0.0f, 0.0f
    };
    Pct2AColdAll(sGm, zGm, qGm, fargs, N, repsU);
}

struct Pct2AFastUb {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t MIN1 = 0x08100U;
    static constexpr uint32_t MIN2 = 0x0C200U;
    static constexpr uint32_t W0 = 0x08100U;
    static constexpr uint32_t MAX1 = 0x10200U;
    static constexpr uint32_t MAX2 = 0x14300U;
    static constexpr uint32_t W1 = 0x10200U;
    static constexpr uint32_t TMPA = 0x18300U;
    static constexpr uint32_t TMPB = 0x1C400U;
    static constexpr uint32_t W2 = 0x18300U;
    static constexpr uint32_t OUT = 0x20400U;
    static constexpr uint32_t CMASK = 0x23600U;
    static constexpr uint32_t DENOM = 0x23800U;
    static constexpr uint32_t INV = 0x23C00U;
    static constexpr uint32_t SCREP = 0x23D00U;
    static constexpr uint32_t SCALE = 0x23F00U;
    static constexpr uint32_t ZPI = 0x24000U;
    static constexpr uint32_t T0 = 0x24200U;
    static constexpr uint32_t T1 = 0x24300U;
    static constexpr uint32_t PACK = 0x24600U;
    static constexpr uint32_t SAVED = 0x24C00U;
};

QSC_INLINE void QscPct2ATop2InitFold(uint32_t repsU, uint32_t& cur)
{
    uint32_t half = repsU >> 1;
    uint32_t stride = repsU - half;
    uint8_t h8 = static_cast<uint8_t>(half);
    uint32_t rOff = Pct2AFastUb::X + (stride << 8);
    vmin(UbF32<Pct2AFastUb::MIN1>(), UbF32<Pct2AFastUb::X>(), UbF32Dyn(rOff), h8, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2AFastUb::MAX1>(), UbF32<Pct2AFastUb::X>(), UbF32Dyn(rOff), h8, 1, 1, 1, 8, 8, 8);
    if (stride != half) {
        vmax(UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::X>(), UbF32Dyn(rOff), h8, 1, 1, 1, 8, 8, 8);
        vmin(UbF32<Pct2AFastUb::MAX2>(), UbF32<Pct2AFastUb::X>(), UbF32Dyn(rOff), h8, 1, 1, 1, 8, 8, 8);
        uint32_t mOff = half << 8;
        vor(UbU16Dyn(Pct2AFastUb::MIN1 + mOff), UbU16Dyn(Pct2AFastUb::X + mOff), UbU16Dyn(Pct2AFastUb::X + mOff), 1, 1, 1, 1, 8, 8, 8);
        vector_dup(UbU32Dyn(Pct2AFastUb::MIN2 + mOff), 0x7F800000U, 1, 1, 1, 8, 0);
        vor(UbU16Dyn(Pct2AFastUb::MAX1 + mOff), UbU16Dyn(Pct2AFastUb::X + mOff), UbU16Dyn(Pct2AFastUb::X + mOff), 1, 1, 1, 1, 8, 8, 8);
        vector_dup(UbU32Dyn(Pct2AFastUb::MAX2 + mOff), 0xFF800000U, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        cur = stride;
        return;
    }
    pipe_barrier(PIPE_V);
    cur = stride;
    if (cur == 1U) {
        vor(UbU16<Pct2AFastUb::MIN2>(), UbU16<Pct2AFastUb::MAX1>(), UbU16<Pct2AFastUb::MAX1>(), 1, 1, 1, 1, 8, 8, 8);
        vor(UbU16<Pct2AFastUb::MAX2>(), UbU16<Pct2AFastUb::MIN1>(), UbU16<Pct2AFastUb::MIN1>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        return;
    }
    uint32_t h = cur >> 1;
    uint32_t st = cur - h;
    uint8_t hb = static_cast<uint8_t>(h);
    uint32_t d = st << 8;
    vmax(UbF32<Pct2AFastUb::TMPA>(), UbF32<Pct2AFastUb::MIN1>(), UbF32Dyn(Pct2AFastUb::MIN1 + d), hb, 1, 1, 1, 8, 8, 8);
    vmin(UbF32<Pct2AFastUb::TMPB>(), UbF32<Pct2AFastUb::MAX1>(), UbF32Dyn(Pct2AFastUb::MAX1 + d), hb, 1, 1, 1, 8, 8, 8);
    if (st > h) {
        uint32_t mOff = h << 8;
        vor(UbU16Dyn(Pct2AFastUb::MIN2 + mOff), UbU16Dyn(Pct2AFastUb::MAX1 + mOff), UbU16Dyn(Pct2AFastUb::MAX1 + mOff), 1, 1, 1, 1, 8, 8, 8);
        vor(UbU16Dyn(Pct2AFastUb::MAX2 + mOff), UbU16Dyn(Pct2AFastUb::MIN1 + mOff), UbU16Dyn(Pct2AFastUb::MIN1 + mOff), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmin(UbF32<Pct2AFastUb::MIN1>(), UbF32<Pct2AFastUb::MIN1>(), UbF32Dyn(Pct2AFastUb::MIN1 + d), hb, 1, 1, 1, 8, 8, 8);
    vmin(UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::TMPA>(), UbF32<Pct2AFastUb::TMPB>(), hb, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2AFastUb::MAX1>(), UbF32<Pct2AFastUb::MAX1>(), UbF32Dyn(Pct2AFastUb::MAX1 + d), hb, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2AFastUb::MAX2>(), UbF32<Pct2AFastUb::TMPA>(), UbF32<Pct2AFastUb::TMPB>(), hb, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    cur = st;
}

QSC_INLINE void QscPct2ATop2MergeStep(uint32_t deltaBytes, uint8_t hb)
{
    vmax(UbF32<Pct2AFastUb::TMPA>(), UbF32<Pct2AFastUb::MIN1>(), UbF32Dyn(Pct2AFastUb::MIN1 + deltaBytes), hb, 1, 1, 1, 8, 8, 8);
    vmin(UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::MIN2>(), UbF32Dyn(Pct2AFastUb::MIN2 + deltaBytes), hb, 1, 1, 1, 8, 8, 8);
    vmin(UbF32<Pct2AFastUb::TMPB>(), UbF32<Pct2AFastUb::MAX1>(), UbF32Dyn(Pct2AFastUb::MAX1 + deltaBytes), hb, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2AFastUb::MAX2>(), UbF32<Pct2AFastUb::MAX2>(), UbF32Dyn(Pct2AFastUb::MAX2 + deltaBytes), hb, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(UbF32<Pct2AFastUb::MIN1>(), UbF32<Pct2AFastUb::MIN1>(), UbF32Dyn(Pct2AFastUb::MIN1 + deltaBytes), hb, 1, 1, 1, 8, 8, 8);
    vmin(UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::TMPA>(), hb, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2AFastUb::MAX1>(), UbF32<Pct2AFastUb::MAX1>(), UbF32Dyn(Pct2AFastUb::MAX1 + deltaBytes), hb, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2AFastUb::MAX2>(), UbF32<Pct2AFastUb::MAX2>(), UbF32<Pct2AFastUb::TMPB>(), hb, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2AFastLerpCalib(uint32_t lerpFlags, volatile __ubuf__ float* svF)
{
    vsub(UbF32<Pct2AFastUb::T0>(), UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::MIN1>(), 1, 1, 1, 1, 8, 8, 8);
    vsub(UbF32<Pct2AFastUb::T1>(), UbF32<Pct2AFastUb::MAX1>(), UbF32<Pct2AFastUb::MAX2>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2AFastUb::T0>(), UbF32<Pct2AFastUb::T0>(), static_cast<float>(svF[2]), 1, 1, 1, 8, 8);
    vmuls(UbF32<Pct2AFastUb::T1>(), UbF32<Pct2AFastUb::T1>(), static_cast<float>(svF[3]), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if ((lerpFlags & 1U) != 0U) {
        vadd(UbF32<Pct2AFastUb::T0>(), UbF32<Pct2AFastUb::MIN1>(), UbF32<Pct2AFastUb::T0>(), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vsub(UbF32<Pct2AFastUb::T0>(), UbF32<Pct2AFastUb::MIN2>(), UbF32<Pct2AFastUb::T0>(), 1, 1, 1, 1, 8, 8, 8);
    }
    if ((lerpFlags & 2U) != 0U) {
        vsub(UbF32<Pct2AFastUb::T1>(), UbF32<Pct2AFastUb::MAX1>(), UbF32<Pct2AFastUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vadd(UbF32<Pct2AFastUb::T1>(), UbF32<Pct2AFastUb::MAX2>(), UbF32<Pct2AFastUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vabs(UbF32<Pct2AFastUb::T0>(), UbF32<Pct2AFastUb::T0>(), 1, 1, 1, 8, 8);
    vabs(UbF32<Pct2AFastUb::T1>(), UbF32<Pct2AFastUb::T1>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32<Pct2AFastUb::W1>(), UbF32<Pct2AFastUb::T0>(), UbF32<Pct2AFastUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2AFastUb::SCALE>(), UbF32<Pct2AFastUb::W1>(), static_cast<float>(svF[0]), 1, 1, 1, 8, 8);
    vdiv(UbF32<Pct2AFastUb::INV>(), UbF32<Pct2AFastUb::DENOM>(), UbF32<Pct2AFastUb::W1>(), 1, 1, 1, 1, 8, 8, 8);
    vcmpvs_gt(UbU8Dyn(Pct2AFastUb::CMASK + 64U), UbF32<Pct2AFastUb::W1>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(Pct2AFastUb::CMASK + 128U), UbF32<Pct2AFastUb::W1>(), 1.0e35f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<0x24900U>(), UbU16Dyn(Pct2AFastUb::CMASK + 64U), UbU16Dyn(Pct2AFastUb::CMASK + 128U), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
}

QSC_INLINE void QscPct2AFastEncode(volatile __ubuf__ uint64_t* svU, volatile __ubuf__ float* svF)
{
    uint64_t mCur = svU[3];
    uint32_t rowsL = static_cast<uint32_t>(mCur & 0xFFFFULL);
    uint32_t cL = static_cast<uint32_t>((mCur >> 16) & 0xFFULL);
    uint32_t lerpFlags = static_cast<uint32_t>((mCur >> 24) & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>((mCur >> 32) & 0xFFFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>((mCur >> 48) & 0xFFFFULL));
    uint32_t nL = rowsL * cL;
    uint8_t reps = static_cast<uint8_t>((nL + 63U) >> 6);
    uint8_t reps16 = static_cast<uint8_t>((nL + 127U) >> 7);
    QscPct2AFastLerpCalib(lerpFlags, svF);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    QscTinyStoreScaleZp(reinterpret_cast<GM_ADDR>(svU[0]), reinterpret_cast<GM_ADDR>(svU[1]), cL, cL >= 8U);
    uint32_t srcParam = QscTinySymBcastParam(Pct2AFastUb::INV, cL, true);
    vmul(UbF32<Pct2AFastUb::W0>(), UbF32<Pct2AFastUb::X>(), UbF32Dyn(srcParam), reps, 1, 1, (cL <= 8U) ? 0 : 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(qmin > -128 || qmax < 127, 0)) {
        vmaxs(UbF32<Pct2AFastUb::W2>(), UbF32<Pct2AFastUb::W0>(), static_cast<float>(qmin), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<Pct2AFastUb::W0>(), UbF32<Pct2AFastUb::W2>(), static_cast<float>(qmax), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    QscTinyConvAndStoreI8(reinterpret_cast<GM_ADDR>(svU[2]), nL, reps, reps16, true);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (cL == 64U) ? ~0ULL : ((1ULL << cL) - 1ULL);
    if (__builtin_expect((UbU64<0x24900U>()[0] & colMask) != colMask, 0)) {
        Pct2AColdFromUb();
    }
}

QSC_INLINE void QscPct2ASaveAndInit(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, uint32_t C,
    float invDenomHi, float denomF, float w0mF, float w1mF, float qLoF, float oneMinusQHiF,
    volatile __ubuf__ uint64_t*& svU, volatile __ubuf__ float*& svF)
{
    svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(Pct2AFastUb::SAVED));
    svF = reinterpret_cast<volatile __ubuf__ float*>(static_cast<uint64_t>(Pct2AFastUb::SAVED + 32U));
    svU[0] = reinterpret_cast<uint64_t>(sGm);
    svU[1] = reinterpret_cast<uint64_t>(zGm);
    svU[2] = reinterpret_cast<uint64_t>(qGm);
    svU[3] = meta;
    svF[0] = invDenomHi;
    svF[1] = denomF;
    svF[2] = w0mF;
    svF[3] = w1mF;
    svF[4] = qLoF;
    svF[5] = oneMinusQHiF;
    vector_dup(UbF32<Pct2AFastUb::DENOM>(), denomF, 1, 1, 1, 8, 0);
    vector_dup(UbI32<Pct2AFastUb::ZPI>(), 0, 1, 1, 1, 8, 0);
    if (C == 2U || C == 4U) {
        PreparePackOnlyScalar(Pct2AFastUb::PACK, C);
    }
}

QSC_INLINE void QuantPct2ABody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta, float invDenomHi, float denomF,
    float w0mF, float w1mF, float qLoF, float oneMinusQHiF)
{
    uint32_t rows = static_cast<uint32_t>(meta & 0xFFFFULL);
    uint32_t C = static_cast<uint32_t>((meta >> 16) & 0xFFULL);
    uint32_t N = rows * C;
    uint32_t repsU = (N + 63U) >> 6;
    copy_gm_to_ubuf(UbF32<Pct2AFastUb::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(xGm)),
                    0, 1, static_cast<uint16_t>(N >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    AscendC::ICachePreLoad(2);
    SetFullMask();
    volatile __ubuf__ uint64_t* svU = nullptr;
    volatile __ubuf__ float* svF = nullptr;
    QscPct2ASaveAndInit(sGm, zGm, qGm, meta, C, invDenomHi, denomF, w0mF, w1mF, qLoF, oneMinusQHiF, svU, svF);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect((N & 63U) != 0U, 0)) {
        Pct2AColdFromUb();
        return;
    }
    if (repsU >= 2U) {
        uint32_t cur = 1U;
        QscPct2ATop2InitFold(repsU, cur);
        while (cur > 1U) {
            uint32_t h = cur >> 1;
            uint32_t st = cur - h;
            QscPct2ATop2MergeStep(st << 8, static_cast<uint8_t>(h));
            cur = st;
        }
    } else {
        vor(UbU16<Pct2AFastUb::MIN1>(), UbU16<Pct2AFastUb::X>(), UbU16<Pct2AFastUb::X>(), 1, 1, 1, 1, 8, 8, 8);
        vector_dup(UbU32<Pct2AFastUb::MIN2>(), 0x7F800000U, 1, 1, 1, 8, 0);
        vor(UbU16<Pct2AFastUb::MAX1>(), UbU16<Pct2AFastUb::X>(), UbU16<Pct2AFastUb::X>(), 1, 1, 1, 1, 8, 8, 8);
        vector_dup(UbU32<Pct2AFastUb::MAX2>(), 0xFF800000U, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    for (uint32_t s = 32U; s >= 8U && C <= s; s >>= 1) {
        QscPct2ATop2MergeStep(s << 2, 1);
    }
    if (C <= 4U) {
        FoldTop2SmallCCold(Pct2AFastUb::MIN1, Pct2AFastUb::MIN2, Pct2AFastUb::MAX1, Pct2AFastUb::MAX2,
                           Pct2AFastUb::W2, Pct2AFastUb::CMASK, C);
    }
    QscPct2AFastEncode(svU, svF);
}

}  // namespace QuantV4
#endif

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

#include "qsc_pct_2c.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct Pct2BUb {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t PROPA = 0x08100U;
    static constexpr uint32_t PROPB = 0x18300U;
    static constexpr uint32_t W0 = 0x08100U;
    static constexpr uint32_t W1 = 0x10200U;
    static constexpr uint32_t W2 = 0x18300U;
    static constexpr uint32_t OUT = 0x20400U;
    static constexpr uint32_t OVF_MASK = 0x27100U;
    static constexpr uint32_t NMASK = 0x28400U;
    static constexpr uint32_t BMASK = 0x28C00U;
    static constexpr uint32_t CMASK = 0x29C00U;
    static constexpr uint32_t BTREE = 0x2A400U;
    static constexpr uint32_t PACK = 0x2A500U;
    static constexpr uint32_t ZERO = 0x2A800U;
    static constexpr uint32_t ONE_COLD = 0x2A900U;
    static constexpr uint32_t THI = 0x2A900U;
    static constexpr uint32_t ONE_OVF = 0x2AA00U;
    static constexpr uint32_t DENOM = 0x2AA00U;
    static constexpr uint32_t TLO = 0x2AB00U;
    static constexpr uint32_t A0 = 0x2AC00U;
    static constexpr uint32_t B0 = 0x2AD00U;
    static constexpr uint32_t A1 = 0x2AE00U;
    static constexpr uint32_t B1 = 0x2AF00U;
    static constexpr uint32_t W0V = 0x2B000U;
    static constexpr uint32_t W1V = 0x2B100U;
    static constexpr uint32_t RAD = 0x2B200U;
    static constexpr uint32_t INV = 0x2B300U;
    static constexpr uint32_t PRE = 0x2B400U;
    static constexpr uint32_t SCALE = 0x2B500U;
    static constexpr uint32_t ZPI = 0x2B600U;
    static constexpr uint32_t CMP = 0x2B700U;
    static constexpr uint32_t T0_COLD = 0x2B800U;
    static constexpr uint32_t T0_FAST = 0x2B900U;
    static constexpr uint32_t T1 = 0x2BB00U;
    static constexpr uint32_t T2 = 0x2BC00U;
    static constexpr uint32_t T3 = 0x2BF00U;
};

QSC_INLINE uint32_t QscPct2BChannelPat32(uint32_t C, uint32_t c)
{
    if (C == 1U) {
        return 0xFFFFFFFFU;
    }
    if (C == 2U) {
        return 0x55555555U << c;
    }
    if (C == 4U) {
        return 0x11111111U << c;
    }
    if (C == 8U) {
        return 0x01010101U << c;
    }
    return 0x00010001U << c;
}

QSC_INLINE void QscPct2BComputePartialK(
    QuantPctFastArgs args, uint32_t cnt, uint32_t& k0, uint32_t& k0b, uint32_t& k1, uint32_t& k1b,
    float& w0Out, float& w1Out)
{
    float nm = static_cast<float>(static_cast<int32_t>(cnt - 1U));
    float p0f = nm * args.qLoF;
    k0 = static_cast<uint32_t>(static_cast<int32_t>(p0f));
    k0 = (k0 >= cnt - 1U) ? (cnt - 1U) : k0;
    k0b = (k0 + 1U < cnt) ? (k0 + 1U) : k0;
    w0Out = p0f - static_cast<float>(static_cast<int32_t>(k0));
    float d1f = nm * args.oneMinusQHiF;
    uint32_t df = static_cast<uint32_t>(static_cast<int32_t>(d1f));
    float rem = d1f - static_cast<float>(static_cast<int32_t>(df));
    if (df >= cnt - 1U) {
        k1 = 0U; k1b = 0U; w1Out = 0.0f;
    } else if (rem <= 0.0f) {
        k1 = cnt - 1U - df; k1b = k1; w1Out = 0.0f;
    } else {
        k1b = cnt - 1U - df; k1 = k1b - 1U; w1Out = rem;
    }
}

QSC_INLINE void QscPct2BColdSortChannel(
    QuantPctFastArgs args, uint32_t N, uint8_t mReps, uint32_t c, bool& isEmpty)
{
    __ubuf__ float* a0P = UbF32<Pct2BUb::A0>();
    __ubuf__ float* b0P = UbF32<Pct2BUb::B0>();
    __ubuf__ float* a1P = UbF32<Pct2BUb::A1>();
    __ubuf__ float* b1P = UbF32<Pct2BUb::B1>();
    __ubuf__ float* w0P = UbF32<Pct2BUb::W0V>();
    __ubuf__ float* w1P = UbF32<Pct2BUb::W1V>();
    isEmpty = false;
    vector_dup(UbU32<Pct2BUb::CMASK>(), QscPct2BChannelPat32(args.channels, c), mReps, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vand(UbU16<Pct2BUb::CMASK>(), UbU16<Pct2BUb::CMASK>(), UbU16<Pct2BUb::NMASK>(), mReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    vreducev2(UbU32<Pct2BUb::PROPB>(), UbU32<Pct2BUb::X>(), UbU32<Pct2BUb::CMASK>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    SetFullMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
    if (cnt <= 1U) {
        isEmpty = (cnt == 0U);
        float v = (cnt == 1U) ? UbF32<Pct2BUb::PROPB>()[0] : 0.0f;
        a0P[c] = v; b0P[c] = v; a1P[c] = v; b1P[c] = v; w0P[c] = 0.0f; w1P[c] = 0.0f;
        return;
    }
    uint32_t sortedOff = SortDescInUB(Pct2BUb::PROPB, Pct2BUb::PROPA, Pct2BUb::PROPB, cnt);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t k0 = args.k0Full; uint32_t k1 = args.k1Full;
    uint32_t k0b = (k0 + 1U < cnt) ? (k0 + 1U) : k0;
    uint32_t k1b = (k1 + 1U < cnt) ? (k1 + 1U) : k1;
    float w0Val = args.w0FullF; float w1Val = args.w1RemFullF;
    if (cnt != args.rows) { QscPct2BComputePartialK(args, cnt, k0, k0b, k1, k1b, w0Val, w1Val); }
    w0P[c] = w0Val; w1P[c] = w1Val;
    const __ubuf__ float* sp = UbF32Dyn(sortedOff);
    a0P[c] = sp[(cnt - 1U - k0) << 1]; b0P[c] = sp[(cnt - 1U - k0b) << 1];
    a1P[c] = sp[(cnt - 1U - k1) << 1]; b1P[c] = sp[(cnt - 1U - k1b) << 1];
}

QSC_INLINE void QscPct2BColdScaleRound(
    QuantPctFastArgs args, uint32_t C, uint8_t reps, bool hasTiny, bool hasZero)
{
    ReplicateAnyPow2InV(Pct2BUb::INV, Pct2BUb::T0_COLD, Pct2BUb::T1, Pct2BUb::T2, Pct2BUb::CMASK, Pct2BUb::CMP, C);
    if (__builtin_expect(hasTiny, 0)) {
        ReplicateAnyPow2InV(Pct2BUb::PRE, Pct2BUb::T0_COLD, Pct2BUb::T1, Pct2BUb::T2, Pct2BUb::CMASK, Pct2BUb::CMP, C);
    }
    SetCmpMaskAddr(Pct2BUb::CMP, Pct2BUb::NMASK);
    if (__builtin_expect(hasTiny, 0)) {
        vmul(UbF32<Pct2BUb::W2>(), UbF32<Pct2BUb::X>(), UbF32<Pct2BUb::PRE>(), reps, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W2>(), UbF32<Pct2BUb::INV>(), reps, 1, 1, 1, 8, 8, 0);
    } else {
        vmul(UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::X>(), UbF32<Pct2BUb::INV>(), reps, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    if (__builtin_expect(hasZero, 0)) {
        vcmpv_eq(UbU8<Pct2BUb::NMASK>(), UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W0>(), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsel(UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32<Pct2BUb::W2>(), UbF32<Pct2BUb::W0>(), args.qminF, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W2>(), args.qmaxF, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<Pct2BUb::W1>(), UbF32<Pct2BUb::W0>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BColdEncode(
    GM_ADDR qGm, QuantPctFastArgs args, uint32_t N, uint32_t repsU, bool hasTiny, bool hasZero)
{
    uint32_t C = args.channels;
    uint8_t reps = static_cast<uint8_t>(repsU);
    uint8_t reps16 = static_cast<uint8_t>((N + 127U) >> 7);
    QscPct2BColdScaleRound(args, C, reps, hasTiny, hasZero);
    vsub(UbF32<Pct2BUb::W2>(), UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W1>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vabs(UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W2>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(UbU8<Pct2BUb::BMASK>(), UbF32<Pct2BUb::W0>(), static_cast<float>(BOUND_VMUL_SYM), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (args.qmin > 0) {
        vsel(UbF32<Pct2BUb::W1>(), UbF32<Pct2BUb::W1>(), UbF32<Pct2BUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
    }
    ConvertAndEmitBitTreeFast(Pct2BUb::W1, Pct2BUb::W2, Pct2BUb::OUT, Pct2BUb::BMASK, Pct2BUb::BTREE, repsU, reps, reps16, 0U);
    if (__builtin_expect(ReadBitTreeFastEvt(Pct2BUb::BMASK, Pct2BUb::BTREE, repsU, 0U) != 0ULL, 0)) {
        FixBoundaryPackedDirectI8Cold(Pct2BUb::X, Pct2BUb::OUT, Pct2BUb::BMASK, Pct2BUb::BTREE,
                                      Pct2BUb::SCALE, Pct2BUb::ZPI, N, C, 2U, args.qmin, args.qmax, true);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm), Pct2BUb::OUT, N);
    pipe_barrier(PIPE_MTE3);
}

QUANT_NOINLINE void Pct2BColdAll(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctFastArgs args, uint32_t N, uint32_t repsU)
{
    uint32_t C = args.channels;
    uint8_t reps = static_cast<uint8_t>(repsU);
    uint8_t mReps = static_cast<uint8_t>((((repsU << 3) + 255U) >> 8));
    SetFullMask();
    vector_dup(UbF32<Pct2BUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2BUb::ONE_COLD>(), 1.0f, 1, 1, 1, 8, 0);
    QscPadNanTail64(Pct2BUb::X, N, repsU);
    vcmpv_eq(UbU8<Pct2BUb::NMASK>(), UbF32<Pct2BUb::X>(), UbF32<Pct2BUb::X>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    bool emptyArr[16];
    for (uint32_t c = 0U; c < C; ++c) {
        QscPct2BColdSortChannel(args, N, mReps, c, emptyArr[c]);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    LerpPctRadiusVec64(Pct2BUb::A0, Pct2BUb::B0, Pct2BUb::A1, Pct2BUb::B1, Pct2BUb::W0V, Pct2BUb::W1V,
                       Pct2BUb::RAD, Pct2BUb::T0_COLD, Pct2BUb::T1, Pct2BUb::T2, Pct2BUb::T3,
                       Pct2BUb::CMASK, Pct2BUb::CMP);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    __ubuf__ float* radP = UbF32<Pct2BUb::RAD>();
    for (uint32_t c = 0U; c < C; ++c) {
        if (emptyArr[c]) {
            radP[c] = -1.0f;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    bool hasTiny = false;
    bool hasZero = false;
    CalibVecSymWithInv(Pct2BUb::RAD, Pct2BUb::SCALE, Pct2BUb::ZPI, Pct2BUb::INV, Pct2BUb::PRE,
                       Pct2BUb::T0_COLD, Pct2BUb::T1, Pct2BUb::T2, Pct2BUb::T3, Pct2BUb::ONE_COLD,
                       Pct2BUb::CMASK, Pct2BUb::CMP, C, 1U, 0U, args.invDenomHi, args.denomF, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreAlignB32(sGm, Pct2BUb::SCALE, C);
    StoreAlignB32(zGm, Pct2BUb::ZPI, C);
    QscPct2BColdEncode(qGm, args, N, repsU, hasTiny, hasZero);
}

QSC_INLINE void QscPct2BOvfSortSide(
    uint32_t C, uint32_t N, uint8_t mReps, uint32_t pat32, uint32_t bmaskOff,
    uint32_t idxA, uint32_t idxB, bool isHi, float fallback, float& outA, float& outB)
{
    if (C > 1U) {
        vector_dup(UbU32<Pct2BUb::CMASK>(), pat32, mReps, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vand(UbU16<Pct2BUb::CMASK>(), UbU16<Pct2BUb::CMASK>(), UbU16Dyn(bmaskOff), mReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    vreducev2(UbU32<Pct2BUb::PROPB>(), UbU32<Pct2BUb::X>(),
              (C > 1U) ? UbU32<Pct2BUb::CMASK>() : UbU32Dyn(bmaskOff), 1, 1, 0, 8, 0);
    set_mask_norm();
    SetFullMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
    outA = fallback;
    outB = fallback;
    if (cnt == 1U) {
        float v = UbF32<Pct2BUb::PROPB>()[0];
        if (idxA == 0U) { outA = v; }
        if (idxB == 0U) { outB = v; }
        return;
    }
    if (cnt > 1U) {
        uint32_t sOff = SortDescInUB(Pct2BUb::PROPB, Pct2BUb::PROPA, Pct2BUb::PROPB, cnt);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const __ubuf__ float* sp = UbF32Dyn(sOff);
        if (idxA < cnt) {
            outA = sp[(isHi ? idxA : (cnt - 1U - idxA)) << 1];
        }
        if (idxB < cnt) {
            outB = sp[(isHi ? idxB : (cnt - 1U - idxB)) << 1];
        }
    }
}

QSC_INLINE void QscPct2BLerpRadius(uint32_t t0Off, uint32_t lerpFlags, float w0mF, float w1mF)
{
    vsub(UbF32Dyn(t0Off), UbF32<Pct2BUb::B0>(), UbF32<Pct2BUb::A0>(), 1, 1, 1, 1, 8, 8, 8);
    vsub(UbF32<Pct2BUb::T1>(), UbF32<Pct2BUb::B1>(), UbF32<Pct2BUb::A1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32Dyn(t0Off), UbF32Dyn(t0Off), w0mF, 1, 1, 1, 8, 8);
    vmuls(UbF32<Pct2BUb::T1>(), UbF32<Pct2BUb::T1>(), w1mF, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if ((lerpFlags & 1U) != 0U) {
        vadd(UbF32<Pct2BUb::RAD>(), UbF32<Pct2BUb::A0>(), UbF32Dyn(t0Off), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vsub(UbF32<Pct2BUb::RAD>(), UbF32<Pct2BUb::B0>(), UbF32Dyn(t0Off), 1, 1, 1, 1, 8, 8, 8);
    }
    if ((lerpFlags & 2U) != 0U) {
        vsub(UbF32<Pct2BUb::T1>(), UbF32<Pct2BUb::B1>(), UbF32<Pct2BUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    } else {
        vadd(UbF32<Pct2BUb::T1>(), UbF32<Pct2BUb::A1>(), UbF32<Pct2BUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vabs(UbF32<Pct2BUb::RAD>(), UbF32<Pct2BUb::RAD>(), 1, 1, 1, 8, 8);
    vabs(UbF32<Pct2BUb::T1>(), UbF32<Pct2BUb::T1>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32<Pct2BUb::RAD>(), UbF32<Pct2BUb::RAD>(), UbF32<Pct2BUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE bool QscPct2BOvfLerpCalib(QuantPctFastArgs args, uint32_t C)
{
    QscPct2BLerpRadius(Pct2BUb::T0_COLD, args.lerpFlags, args.w0mF, args.w1mF);
    vcmpvs_gt(UbU8Dyn(Pct2BUb::OVF_MASK + 192U), UbF32<Pct2BUb::RAD>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(Pct2BUb::OVF_MASK + 224U), UbF32<Pct2BUb::RAD>(), 1.0e35f, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t colMask = (1ULL << C) - 1ULL;
    uint64_t okRad = (UbU64Dyn(Pct2BUb::OVF_MASK + 192U)[0] & UbU64Dyn(Pct2BUb::OVF_MASK + 224U)[0]) & colMask;
    if (okRad != colMask) {
        return false;
    }
    vector_dup(UbF32<Pct2BUb::ONE_OVF>(), args.denomF, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2BUb::SCALE>(), UbF32<Pct2BUb::RAD>(), args.invDenomHi, 1, 1, 1, 8, 8);
    vdiv(UbF32<Pct2BUb::INV>(), UbF32<Pct2BUb::ONE_OVF>(), UbF32<Pct2BUb::RAD>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return true;
}

QUANT_NOINLINE bool Pct2BCandOverflowCold(
    QuantPctFastArgs args, uint32_t N, uint32_t repsAllU,
    uint32_t d1, uint32_t d1b, uint32_t k0, uint32_t k0b)
{
    uint32_t C = static_cast<uint32_t>(args.channels);
    uint8_t repsAll = static_cast<uint8_t>(repsAllU);
    uint8_t mReps = static_cast<uint8_t>((((repsAllU << 3) + 255U) >> 8));
    SetFullMask();
    pipe_barrier(PIPE_V);
    vcmpv_gt(UbU8<Pct2BUb::BMASK>(), UbF32<Pct2BUb::X>(), UbF32<Pct2BUb::THI>(), repsAll, 1, 1, 1, 8, 8, 0);
    vcmpv_lt(UbU8Dyn(Pct2BUb::BMASK + 1024U), UbF32<Pct2BUb::X>(), UbF32<Pct2BUb::TLO>(), repsAll, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    const __ubuf__ float* thiP = UbF32<Pct2BUb::THI>();
    const __ubuf__ float* tloP = UbF32<Pct2BUb::TLO>();
    __ubuf__ float* a0P = UbF32<Pct2BUb::A0>();
    __ubuf__ float* b0P = UbF32<Pct2BUb::B0>();
    __ubuf__ float* a1P = UbF32<Pct2BUb::A1>();
    __ubuf__ float* b1P = UbF32<Pct2BUb::B1>();
    for (uint32_t c = 0U; c < C; ++c) {
        uint32_t pat32 = QscPct2BChannelPat32(C, c);
        float a1 = 0.0f;
        float b1 = 0.0f;
        float a0 = 0.0f;
        float b0 = 0.0f;
        QscPct2BOvfSortSide(C, N, mReps, pat32, Pct2BUb::BMASK, d1, d1b, true, thiP[c], a1, b1);
        QscPct2BOvfSortSide(C, N, mReps, pat32, Pct2BUb::BMASK + 1024U, k0, k0b, false, tloP[c], a0, b0);
        a0P[c] = a0; b0P[c] = b0; a1P[c] = a1; b1P[c] = b1;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    return QscPct2BOvfLerpCalib(args, C);
}

QSC_INLINE QuantPctFastArgs QscPct2BUnpackArgs(
    uint64_t meta1, uint64_t meta2, float invDenomHi, float w0mF, float w1mF, float qLoF, float oneMinusQHiF)
{
    uint32_t R = static_cast<uint32_t>(meta1 & 0xFFFFULL);
    uint32_t C = static_cast<uint32_t>((meta1 >> 16) & 0xFFULL);
    uint32_t k0 = static_cast<uint32_t>((meta1 >> 24) & 0xFFFFULL);
    uint32_t k1 = static_cast<uint32_t>((meta1 >> 40) & 0xFFFFULL);
    uint32_t lerpFlags = static_cast<uint32_t>((meta1 >> 56) & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>(meta2 & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((meta2 >> 8) & 0xFFULL));
    float w0FullF = ((lerpFlags & 1U) != 0U) ? w0mF : (1.0f - w0mF);
    float w1RemFullF = ((lerpFlags & 2U) != 0U) ? w1mF : (1.0f - w1mF);
    return QuantPctFastArgs{
        static_cast<uint16_t>(R), static_cast<uint16_t>(C),
        static_cast<int16_t>(qmin), static_cast<int16_t>(qmax),
        static_cast<uint16_t>(k0), static_cast<uint16_t>(k1),
        lerpFlags, 0U, invDenomHi, static_cast<float>(qmax), static_cast<float>(qmin),
        static_cast<float>(qmax), static_cast<float>(qmax - 1), qLoF, oneMinusQHiF,
        w0FullF, w1RemFullF, w0mF, w1mF, 0.0f, 0.0f
    };
}

QUANT_NOINLINE void Pct2BRunColdAll(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta1, uint64_t meta2, float invDenomHi, float w0mF, float w1mF, float qLoF, float oneMinusQHiF)
{
    QuantPctFastArgs fargs = QscPct2BUnpackArgs(meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF);
    uint32_t N = static_cast<uint32_t>(fargs.rows) * static_cast<uint32_t>(fargs.channels);
    Pct2BColdAll(sGm, zGm, qGm, fargs, N, (N + 63U) >> 6);
}

QSC_INLINE uint32_t QscPct2BPackInv(uint32_t C)
{
    if (C == 1U) {
        vbrcb(UbU32<Pct2BUb::T0_FAST>(), UbU32<Pct2BUb::INV>(), 1, 8, 1);
        pipe_barrier(PIPE_V);
        return Pct2BUb::T0_FAST;
    }
    if (C < 8U) {
        vgather(UbU32<Pct2BUb::T0_FAST>(), UbU32<Pct2BUb::PACK>(), Pct2BUb::INV, 8U, 1);
        pipe_barrier(PIPE_V);
        return Pct2BUb::T0_FAST;
    }
    if (C == 16U) {
        Broadcast16Or32To64(Pct2BUb::T0_FAST, Pct2BUb::INV, 16U);
        return Pct2BUb::T0_FAST;
    }
    return Pct2BUb::INV;
}

QSC_INLINE void QscPct2BOvfEmitTile(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctFastArgs fargs,
    uint32_t N, uint32_t block, uint32_t activeBlk)
{
    uint32_t C = fargs.channels;
    vector_dup(UbI32<Pct2BUb::ZPI>(), 0, 1, 1, 1, 8, 0);
    if (C < 8U && C > 1U) {
        PrepareTinyPackedOffsets(Pct2BUb::PACK, C);
    }
    pipe_barrier(PIPE_V);
    uint32_t packedInv = QscPct2BPackInv(C);
    uint32_t qCount = (activeBlk > 1U) ? (N / activeBlk) : N;
    uint32_t qStart = block * qCount;
    uint8_t qReps = static_cast<uint8_t>((qCount + 63U) >> 6);
    uint8_t qReps16 = static_cast<uint8_t>((qCount + 127U) >> 7);
    vmul(UbF32<Pct2BUb::W0>(), UbF32Dyn(Pct2BUb::X + (qStart << 2)), UbF32Dyn(packedInv), qReps, 1, 1, (C <= 8U) ? 0 : 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32<Pct2BUb::W2>(), UbF32<Pct2BUb::W0>(), fargs.qminF, qReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32<Pct2BUb::W0>(), UbF32<Pct2BUb::W2>(), fargs.qmaxF, qReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<Pct2BUb::W1>(), UbF32<Pct2BUb::W0>(), qReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16<Pct2BUb::W2>(), UbF32<Pct2BUb::W1>(), qReps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8<Pct2BUb::OUT>(), UbF16<Pct2BUb::W2>(), qReps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if (block == 0U) {
        StoreAlignB32(sGm, Pct2BUb::SCALE, C);
        StoreAlignB32(zGm, Pct2BUb::ZPI, C);
    }
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm) + qStart, Pct2BUb::OUT, qCount);
    pipe_barrier(PIPE_MTE3);
}

QUANT_NOINLINE void Pct2BRunCandOvf(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta1, uint64_t meta2, float invDenomHi, float w0mF, float w1mF, float qLoF, float oneMinusQHiF,
    uint32_t block, uint32_t activeBlk)
{
    QuantPctFastArgs fargs = QscPct2BUnpackArgs(meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF);
    uint32_t R = fargs.rows;
    uint32_t k0 = fargs.k0Full;
    uint32_t k1 = fargs.k1Full;
    uint32_t k0b = (k0 + 1U < R) ? (k0 + 1U) : k0;
    uint32_t k1b = (k1 + 1U < R) ? (k1 + 1U) : k1;
    uint32_t N = R * static_cast<uint32_t>(fargs.channels);
    uint32_t repsU = (N + 63U) >> 6;
    bool okRec = Pct2BCandOverflowCold(fargs, N, repsU, R - 1U - k1, R - 1U - k1b, k0, k0b);
    SetFullMask();
    if (!okRec) {
        if (block == 0U) {
            Pct2BColdAll(sGm, zGm, qGm, fargs, N, repsU);
        }
        return;
    }
    QscPct2BOvfEmitTile(sGm, zGm, qGm, fargs, N, block, activeBlk);
}

}  // namespace QuantV4
#endif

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

#include "qsc_encode_packed.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct TinyUb {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t W0 = 0x08100U;
    static constexpr uint32_t W1 = 0x10200U;
    static constexpr uint32_t W2 = 0x18300U;
    static constexpr uint32_t OUT = 0x20400U;
    static constexpr uint32_t NMASK = 0x22500U;
    static constexpr uint32_t BMASK = 0x22D00U;
    static constexpr uint32_t BT = 0x23500U;
    static constexpr uint32_t CMASK = 0x23600U;
    static constexpr uint32_t ZERO = 0x23700U;
    static constexpr uint32_t ONE = 0x23800U;
    static constexpr uint32_t SPOS = 0x23900U;
    static constexpr uint32_t SNEG = 0x23A00U;
    static constexpr uint32_t F4_SYM = 0x23900U;
    static constexpr uint32_t F2_SYM = 0x23A00U;
    static constexpr uint32_t F4_ASYM = 0x23B00U;
    static constexpr uint32_t INV_SYM = 0x23C00U;
    static constexpr uint32_t QMINV = 0x23C00U;
    static constexpr uint32_t SCREP = 0x23D00U;
    static constexpr uint32_t INV_COLD = 0x23D00U;
    static constexpr uint32_t ZPF = 0x23E00U;
    static constexpr uint32_t SCALE = 0x23F00U;
    static constexpr uint32_t ZPI = 0x24000U;
    static constexpr uint32_t CMP_N = 0x24100U;
    static constexpr uint32_t T0 = 0x24200U;
    static constexpr uint32_t T1 = 0x24300U;
    static constexpr uint32_t T2 = 0x24400U;
    static constexpr uint32_t F2_ASYM = 0x24400U;
    static constexpr uint32_t T3 = 0x24500U;
    static constexpr uint32_t INV_ASYM = 0x24500U;
    static constexpr uint32_t PACK = 0x24600U;
    static constexpr uint32_t PRE_COLD = 0x24700U;
    static constexpr uint32_t INVC = 0x24700U;
    static constexpr uint32_t ZPREP = 0x24700U;
    static constexpr uint32_t CMP_C = 0x24800U;
    static constexpr uint32_t OK = 0x24900U;
    static constexpr uint32_t OK2 = 0x24A00U;
    static constexpr uint32_t DENOM = 0x24B00U;
    static constexpr uint32_t SAVED = 0x24C00U;
};

struct PackedUbBase {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t W0 = 0x08300U;
    static constexpr uint32_t W1 = 0x10400U;
    static constexpr uint32_t W2 = 0x18700U;
    static constexpr uint32_t OUT = 0x20800U;
    static constexpr uint32_t NMASK = 0x22C00U;
    static constexpr uint32_t BMASK = 0x23400U;
    static constexpr uint32_t BTREE = 0x23C00U;
    static constexpr uint32_t CMASK = 0x24000U;
};

struct TinyMetaInfo {
    uint32_t rows;
    uint32_t C;
    int32_t qmin;
    int32_t qmax;
    uint32_t N;
    uint32_t repsU;
    uint8_t reps;
    uint8_t reps16;
    bool isM3;
    bool alXQ;
    bool alSZ;
};

QSC_INLINE TinyMetaInfo QscTinyUnpackMeta(uint64_t meta)
{
    TinyMetaInfo m;
    m.rows = static_cast<uint32_t>(meta & 0x1FFFULL) + 1U;
    m.C = 1U << static_cast<uint32_t>((meta >> 13) & 7ULL);
    m.qmin = static_cast<int32_t>(static_cast<int8_t>((meta >> 16) & 0xFFULL));
    m.qmax = static_cast<int32_t>(static_cast<int8_t>((meta >> 24) & 0xFFULL));
    m.N = m.rows * m.C;
    m.repsU = (m.N + 63U) >> 6;
    m.reps = static_cast<uint8_t>(m.repsU);
    m.reps16 = static_cast<uint8_t>((m.N + 127U) >> 7);
    m.isM3 = ((meta & (1ULL << 32)) != 0ULL);
    m.alXQ = ((meta & (1ULL << 33)) != 0ULL);
    m.alSZ = ((meta & (1ULL << 34)) != 0ULL);
    return m;
}

QSC_INLINE void QscTinySaveArgsToUb(GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(TinyUb::SAVED));
    volatile __ubuf__ float* svF = reinterpret_cast<volatile __ubuf__ float*>(static_cast<uint64_t>(TinyUb::SAVED + 32U));
    svU[0] = reinterpret_cast<uint64_t>(sGm);
    svU[1] = reinterpret_cast<uint64_t>(zGm);
    svU[2] = reinterpret_cast<uint64_t>(qGm);
    svU[3] = meta;
    svF[0] = invDenomHi;
}

QSC_INLINE void QscTinyLoadArgsFromUb(GM_ADDR& sGm, GM_ADDR& zGm, GM_ADDR& qGm, uint64_t& meta, float& invDenomHi)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(TinyUb::SAVED));
    volatile __ubuf__ float* svF = reinterpret_cast<volatile __ubuf__ float*>(static_cast<uint64_t>(TinyUb::SAVED + 32U));
    sGm = reinterpret_cast<GM_ADDR>(svU[0]);
    zGm = reinterpret_cast<GM_ADDR>(svU[1]);
    qGm = reinterpret_cast<GM_ADDR>(svU[2]);
    meta = svU[3];
    invDenomHi = svF[0];
}

QSC_INLINE void QscTinyStoreScaleZp(GM_ADDR sGm, GM_ADDR zGm, uint32_t C, bool alSZ)
{
    if (alSZ) {
        copy_ubuf_to_gm(sGm, UbF32<TinyUb::SCALE>(), 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
        copy_ubuf_to_gm(zGm, UbI32<TinyUb::ZPI>(), 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    } else {
        StoreAlignB32(sGm, TinyUb::SCALE, C);
        StoreAlignB32(zGm, TinyUb::ZPI, C);
    }
}

QSC_INLINE void QscTinyM3CalibCore(int32_t qmax)
{
    vmuls(UbF32<TinyUb::T2>(), UbF32<TinyUb::T1>(), static_cast<float>(qmax), 1, 1, 1, 8, 8);
    vmuls(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::T1>(), 2.0f, 1, 1, 1, 8, 8);
    vsub(UbI32<TinyUb::T0>(), UbI32<TinyUb::INVC>(), UbI32<TinyUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpv_lt(UbU8<TinyUb::CMASK>(), UbF32<TinyUb::T2>(), UbF32<TinyUb::W1>(), 1, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::T0>(), 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<TinyUb::SCALE>(), UbF32<TinyUb::SCALE>(), UbF32<TinyUb::T1>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    vsel(UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::INV_SYM>(), UbF32<TinyUb::T0>(), 1, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscTinyConvAndStoreI8(GM_ADDR qGm, uint32_t N, uint8_t reps, uint8_t reps16, bool alXQ)
{
    vconv_f322f16o(UbF16<TinyUb::W2>(), UbF32<TinyUb::W0>(), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8r(UbI8<TinyUb::OUT>(), UbF16<TinyUb::W2>(), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect(alXQ, 1)) {
        copy_ubuf_to_gm(qGm, UbI8<TinyUb::OUT>(), 0, 1, static_cast<uint16_t>(N >> 5), 0, 0);
    } else {
        StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm), TinyUb::OUT, N);
    }
}

QSC_INLINE void QscPadNanTail64(uint32_t xOff, uint32_t N, uint32_t repsU)
{
    uint32_t tail = N & 63U;
    if (tail > 0U) {
        set_vector_mask(0ULL, ~((1ULL << tail) - 1ULL));
        vector_dup(UbU32Dyn(xOff + ((repsU - 1U) << 8)), 0x7FC00000U, 1, 1, 1, 8, 0);
        SetFullMask();
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscTinyColdReduceAsym(
    QuantTinySymArgs args, uint32_t repsU, uint8_t reps, bool& hasTiny, bool& hasZero)
{
    pipe_barrier(PIPE_V);
    vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32<TinyUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), UbF32<TinyUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    for (uint32_t cur = repsU; cur > 1U;) {
        uint32_t h = cur >> 1;
        uint32_t st = cur - h;
        vmin(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32Dyn(TinyUb::W0 + (st << 8)), static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        vmax(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32Dyn(TinyUb::W1 + (st << 8)), static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        cur = st;
    }
    Fold64ToPow2MinMaxCompact(TinyUb::W0, TinyUb::W1, TinyUb::T0, TinyUb::T1, TinyUb::CMASK, args.channels);
    CalibVec64Asym(TinyUb::W0, TinyUb::W1, TinyUb::SCALE, TinyUb::ZPI, TinyUb::ZPF, TinyUb::INV_COLD,
                   TinyUb::PRE_COLD, TinyUb::T0, TinyUb::T1, TinyUb::T2, TinyUb::T3, TinyUb::ZERO,
                   TinyUb::ONE, TinyUb::CMASK, TinyUb::CMP_N, args.channels, args.qmin, args.qmax,
                   args.invDenomHi, args.denomF, args.qminF, args.qmaxF, hasTiny, hasZero);
}

QSC_INLINE void QscTinyColdReduceCalib(
    QuantTinySymArgs args, uint32_t mode, uint32_t N, uint32_t repsU, bool& hasTiny, bool& hasZero)
{
    uint32_t C = args.channels;
    uint8_t reps = static_cast<uint8_t>(repsU);
    SetFullMask();
    vector_dup(UbF32<TinyUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::SPOS>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
    vector_dup(UbF32<TinyUb::SNEG>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    QscPadNanTail64(TinyUb::X, N, repsU);
    SetCmpMaskAddr(TinyUb::CMP_N, TinyUb::NMASK);
    vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::X>(), UbF32<TinyUb::X>(), reps, 1, 1, 1, 8, 8, 8);
    if (mode == 1U) {
        QscTinyColdReduceAsym(args, repsU, reps, hasTiny, hasZero);
        return;
    }
    vabs(UbF32<TinyUb::W1>(), UbF32<TinyUb::X>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32<TinyUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    if (repsU > 1U) {
        TreeFoldPitch64Max(TinyUb::W1, repsU);
    }
    Fold64ToPow2MaxCompact(TinyUb::W1, TinyUb::T0, TinyUb::CMASK, C);
    if (mode == 3U) {
        CalibVecM3ZeroStall(TinyUb::W1, TinyUb::SCALE, TinyUb::ZPI, TinyUb::INV_COLD, TinyUb::PRE_COLD,
                            TinyUb::T0, TinyUb::T1, TinyUb::T2, TinyUb::T3, TinyUb::ONE, TinyUb::CMASK,
                            TinyUb::CMP_N, C, 1U, args.invDenomHi, args.denomF);
        hasTiny = true;
        hasZero = true;
    } else {
        CalibVecSymWithInv(TinyUb::W1, TinyUb::SCALE, TinyUb::ZPI, TinyUb::INV_COLD, TinyUb::PRE_COLD,
                           TinyUb::T0, TinyUb::T1, TinyUb::T2, TinyUb::T3, TinyUb::ONE, TinyUb::CMASK,
                           TinyUb::CMP_N, C, 1U, 0U, args.invDenomHi, args.denomF, hasTiny, hasZero);
    }
}

QSC_INLINE void QscTinyColdPackParams(
    uint32_t C, uint32_t mode, bool hasTiny, uint32_t& packedInv, uint32_t& packedZp, uint32_t& packedPre)
{
    packedInv = TinyUb::INV_COLD;
    packedZp = TinyUb::ZPF;
    packedPre = TinyUb::PRE_COLD;
    if (C < 8U) {
        PrepareTinyPackedOffsets(TinyUb::PACK, C);
        pipe_barrier(PIPE_V);
        packedInv = TinyUb::T0;
        vgather(UbU32<TinyUb::T0>(), UbU32<TinyUb::PACK>(), TinyUb::INV_COLD, 8U, 1);
        if (mode == 1U) {
            packedZp = TinyUb::T1;
            vgather(UbU32<TinyUb::T1>(), UbU32<TinyUb::PACK>(), TinyUb::ZPF, 8U, 1);
        }
        if (hasTiny) {
            packedPre = TinyUb::T2;
            vgather(UbU32<TinyUb::T2>(), UbU32<TinyUb::PACK>(), TinyUb::PRE_COLD, 8U, 1);
        }
        pipe_barrier(PIPE_V);
    } else {
        ReplicateGe8Batch(TinyUb::INV_COLD, C, (mode == 1U) ? 2U : 1U);
        if (hasTiny) {
            ReplicateGe8Batch(TinyUb::PRE_COLD, C, 1U);
        }
    }
}

QSC_INLINE void QscTinyColdScaleClamp(
    QuantTinySymArgs args, uint32_t mode, uint8_t reps, bool hasTiny, bool hasZero,
    uint32_t packedInv, uint32_t packedPre)
{
    if (hasTiny) {
        vmul(UbF32<TinyUb::W2>(), UbF32<TinyUb::X>(), UbF32Dyn(packedPre), reps, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), UbF32Dyn(packedInv), reps, 1, 1, 1, 8, 8, 0);
    } else {
        vmul(UbF32<TinyUb::W0>(), UbF32<TinyUb::X>(), UbF32Dyn(packedInv), reps, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    if (hasZero) {
        vcmpv_eq(UbU8<TinyUb::NMASK>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    SetCmpMaskAddr(TinyUb::CMP_N, TinyUb::NMASK);
    vsel(UbF32<TinyUb::W0>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), (mode != 1U) ? args.qminF : -260.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), (mode != 1U) ? args.qmaxF : 260.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<TinyUb::W1>(), UbF32<TinyUb::W0>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE uint64_t QscTinyColdReadGuardHit(uint32_t repsU)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t anyHit = 0ULL;
    if (repsU <= 4U) {
        const __ubuf__ uint64_t* bm = UbU64<TinyUb::BMASK>();
        for (uint32_t wi = 0U; wi < repsU; ++wi) {
            anyHit |= bm[wi];
        }
        return anyHit;
    }
    const __ubuf__ uint64_t* z = UbU64<TinyUb::BT>();
    uint32_t n32 = repsU << 1;
    for (uint32_t i = 0U; i < ((n32 + 63U) >> 6); ++i) {
        anyHit |= QscWordMapHitMask(z, i, n32);
    }
    return anyHit;
}

QSC_INLINE void QscTinyColdEmitGuardAndConv(
    QuantTinySymArgs args, uint32_t mode, uint32_t repsU, uint8_t reps, uint8_t reps16,
    uint32_t packedZp, bool needGuard)
{
    if (needGuard) {
        vsub(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), UbF32<TinyUb::W1>(), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vabs(UbF32<TinyUb::W0>(), UbF32<TinyUb::W2>(), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        float thresh = (mode == 1U) ? static_cast<float>(BOUND_VMUL_ASYM) : static_cast<float>(BOUND_VMUL_VDIV_SYM);
        vcmpvs_ge(UbU8<TinyUb::BMASK>(), UbF32<TinyUb::W0>(), thresh, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (repsU > 4U) {
            vcmpvs_eq(UbU8<TinyUb::BT>(), UbI32<TinyUb::BMASK>(), 0, static_cast<uint8_t>((repsU + 31U) >> 5), 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    if (mode == 1U) {
        vadd(UbF32<TinyUb::W0>(), UbF32<TinyUb::W1>(), UbF32Dyn(packedZp), reps, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmaxs(UbF32<TinyUb::W2>(), UbF32<TinyUb::W0>(), args.qminF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<TinyUb::W1>(), UbF32<TinyUb::W2>(), args.qmaxF, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsel(UbF32<TinyUb::W1>(), UbF32<TinyUb::W1>(), UbF32<TinyUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(UbF16<TinyUb::W2>(), UbF32<TinyUb::W1>(), reps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8<TinyUb::OUT>(), UbF16<TinyUb::W2>(), reps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
}

QUANT_NOINLINE void TinyModeColdAll(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantTinySymArgs args,
    uint32_t mode, uint32_t N, uint32_t repsU)
{
    uint32_t C = args.channels;
    uint8_t reps = static_cast<uint8_t>(repsU);
    uint8_t reps16 = static_cast<uint8_t>((N + 127U) >> 7);
    bool hasTiny = false;
    bool hasZero = false;
    QscTinyColdReduceCalib(args, mode, N, repsU, hasTiny, hasZero);
    uint32_t packedInv = TinyUb::INV_COLD;
    uint32_t packedZp = TinyUb::ZPF;
    uint32_t packedPre = TinyUb::PRE_COLD;
    QscTinyColdPackParams(C, mode, hasTiny, packedInv, packedZp, packedPre);
    QscTinyColdScaleClamp(args, mode, reps, hasTiny, hasZero, packedInv, packedPre);
    bool needGuard = (mode != 3U) || hasTiny;
    QscTinyColdEmitGuardAndConv(args, mode, repsU, reps, reps16, packedZp, needGuard);
    if (needGuard && __builtin_expect(QscTinyColdReadGuardHit(repsU) != 0ULL, 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        FixBoundaryWordMapPackedCold(TinyUb::X, TinyUb::OUT, TinyUb::BMASK, TinyUb::BT, TinyUb::SCALE, TinyUb::ZPI,
                                     N, C, repsU, mode, args.qmin, args.qmax);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreAlignB32(sGm, TinyUb::SCALE, C);
    StoreAlignB32(zGm, TinyUb::ZPI, C);
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm), TinyUb::OUT, N);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace QuantV4
#endif

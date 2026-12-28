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

#include "qsc_wide_db_asym.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct SmallCUb : WideDbAsymUb {
    static constexpr uint32_t T1_ELEMS = WideDbAsymUb::R1_TILE * 64U;
    static constexpr uint32_t T2_ELEMS = 128U * 64U;
};

QSC_INLINE void QscSmallCPass1TileReduce(uint32_t inOff, uint32_t cnt, uint32_t mode)
{
    uint32_t fullVecs = cnt >> 6;
    uint32_t tail = cnt & 63U;
    uint8_t reps = static_cast<uint8_t>((cnt + 63U) >> 6);
    vcmpv_eq(UbU8<SmallCUb::NMASK>(), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (mode == 1U) {
        vsel(UbF32<SmallCUb::P1_TMP>(), UbF32Dyn(inOff), UbF32<SmallCUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        vsel(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32<SmallCUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        if (fullVecs > 0U) {
            TreeFoldPitch64Min(SmallCUb::P1_TMP, fullVecs); TreeFoldPitch64Max(inOff, fullVecs);
            vmin(UbF32<SmallCUb::CHMIN>(), UbF32<SmallCUb::CHMIN>(), UbF32<SmallCUb::P1_TMP>(), 1, 1, 1, 1, 8, 8, 8);
            vmax(UbF32<SmallCUb::CHMAX>(), UbF32<SmallCUb::CHMAX>(), UbF32Dyn(inOff), 1, 1, 1, 1, 8, 8, 8);
        }
        if (tail > 0U) {
            if (fullVecs > 0U) { pipe_barrier(PIPE_V); }
            SetF32TailMask(tail);
            vmin(UbF32<SmallCUb::CHMIN>(), UbF32<SmallCUb::CHMIN>(), UbF32Dyn(SmallCUb::P1_TMP + (fullVecs << 8)), 1, 1, 1, 1, 8, 8, 8);
            vmax(UbF32<SmallCUb::CHMAX>(), UbF32<SmallCUb::CHMAX>(), UbF32Dyn(inOff + (fullVecs << 8)), 1, 1, 1, 1, 8, 8, 8);
            SetFullMask();
        }
    } else {
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32<SmallCUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        if (fullVecs > 0U) {
            TreeFoldPitch64Max(inOff, fullVecs);
            vmax(UbF32<SmallCUb::CHMAX>(), UbF32<SmallCUb::CHMAX>(), UbF32Dyn(inOff), 1, 1, 1, 1, 8, 8, 8);
        }
        if (tail > 0U) {
            if (fullVecs > 0U) { pipe_barrier(PIPE_V); }
            SetF32TailMask(tail);
            vmax(UbF32<SmallCUb::CHMAX>(), UbF32<SmallCUb::CHMAX>(), UbF32Dyn(inOff + (fullVecs << 8)), 1, 1, 1, 1, 8, 8, 8);
            SetFullMask();
        }
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscSmallCPass1(const __gm__ float* xPtr, uint32_t N, uint32_t mode)
{
    uint32_t nTiles1 = (N + SmallCUb::T1_ELEMS - 1U) / SmallCUb::T1_ELEMS;
    CopyGmToUbContigF32(SmallCUb::P1_IN0, xPtr, (N < SmallCUb::T1_ELEMS) ? N : SmallCUb::T1_ELEMS);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    for (uint32_t ti = 0U; ti < nTiles1; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? SmallCUb::P1_IN0 : SmallCUb::P1_IN1;
        uint32_t off0 = ti * SmallCUb::T1_ELEMS;
        uint32_t cnt = (N - off0 < SmallCUb::T1_ELEMS) ? (N - off0) : SmallCUb::T1_ELEMS;
        if (ti + 1U < nTiles1) {
            uint32_t np = 1U - p;
            uint32_t cntNxt = (N - (off0 + SmallCUb::T1_ELEMS) < SmallCUb::T1_ELEMS) ? (N - (off0 + SmallCUb::T1_ELEMS)) : SmallCUb::T1_ELEMS;
            if (np == 0U) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); } else { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
            CopyGmToUbContigF32((np == 0U) ? SmallCUb::P1_IN0 : SmallCUb::P1_IN1, xPtr + off0 + SmallCUb::T1_ELEMS, cntNxt);
            if (np == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        }
        if (p == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        QscSmallCPass1TileReduce(inOff, cnt, mode);
        if (p == 0U) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); } else { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

QSC_INLINE void QscSmallCPass2ScaleRound(
    QuantArgs args, uint32_t inOff, uint32_t cnt, uint32_t repsU, uint8_t reps, bool hasTiny, bool hasZero)
{
    QscPadNanTail64(inOff, cnt, repsU);
    vcmpv_eq(UbU8<SmallCUb::NMASK>(), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8);
    if (__builtin_expect(hasTiny, 0)) {
        vmul(UbF32<SmallCUb::P2_W0>(), UbF32Dyn(inOff), UbF32<SmallCUb::PRE>(), reps, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        vmul(UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::INV>(), reps, 1, 1, 1, 8, 8, 0);
    } else {
        vmul(UbF32<SmallCUb::P2_W0>(), UbF32Dyn(inOff), UbF32<SmallCUb::INV>(), reps, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    if (__builtin_expect(hasZero, 0)) {
        vcmpv_eq(UbU8<SmallCUb::NMASK>(), UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    }
    vsel(UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
    vmaxs(UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), (args.mode != 1U) ? args.qminF : -260.0f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmins(UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), (args.mode != 1U) ? args.qmaxF : 260.0f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::P2_W0>(), reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}

QSC_INLINE void QscSmallCPass2EncodeTile(
    QuantArgs args, uint32_t inOff, uint32_t outOff, uint32_t cnt, uint32_t C, bool hasTiny, bool hasZero)
{
    uint32_t repsU = (cnt + 63U) >> 6;
    uint8_t reps = static_cast<uint8_t>(repsU);
    uint8_t reps16 = static_cast<uint8_t>((cnt + 127U) >> 7);
    QscSmallCPass2ScaleRound(args, inOff, cnt, repsU, reps, hasTiny, hasZero);
    bool needGuard = (args.mode != 3U) || hasTiny;
    if (needGuard) {
        vsub(UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W1>(), reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vabs(UbF32<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W0>(), reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vcmpvs_ge(UbU8<SmallCUb::BMASK>(), UbF32<SmallCUb::P2_W0>(),
                  (args.mode == 1U) ? static_cast<float>(BOUND_VMUL_ASYM) : static_cast<float>(BOUND_VMUL_SYM), reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        if (repsU == 128U) { EmitBitTree128(SmallCUb::BMASK, SmallCUb::BTREE); } else { EmitAnyBitGeneric(SmallCUb::BMASK, SmallCUb::BTREE, repsU); }
    }
    if (args.mode == 1U) {
        vadd(UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::ZPF>(), reps, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        vmaxs(UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::P2_W1>(), args.qminF, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::P2_W1>(), args.qmaxF, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    }
    if (args.mode == 1U || args.qmin > 0) {
        vsel(UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::P2_W1>(), UbF32<SmallCUb::ZERO>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
    }
    vconv_f322f16r(UbF16<SmallCUb::P2_W0>(), UbF32<SmallCUb::P2_W1>(), reps, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    vconv_f162s8z(UbI8Dyn(outOff), UbF16<SmallCUb::P2_W0>(), reps16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    if (needGuard) {
        uint64_t anyHit = (repsU == 128U) ? ReadBitTree128(SmallCUb::BTREE) : ReadAnyBitGeneric(SmallCUb::BMASK, SmallCUb::BTREE, repsU);
        if (__builtin_expect(anyHit != 0ULL, 0)) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            FixBoundaryPackedDirectI8Cold(inOff, outOff, SmallCUb::BMASK, SmallCUb::BTREE, SmallCUb::SCALE, SmallCUb::ZPI, cnt, C, args.mode, args.qmin, args.qmax, true);
            set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1); SetFullMask();
        }
    }
}

QSC_INLINE void QscSmallCPass2(
    const __gm__ float* xPtr, __gm__ int8_t* qPtr, QuantArgs args, uint32_t N, uint32_t C, bool hasTiny, bool hasZero)
{
    SetCmpMaskAddr(SmallCUb::CMP, SmallCUb::NMASK);
    uint32_t nTiles2 = (N + SmallCUb::T2_ELEMS - 1U) / SmallCUb::T2_ELEMS;
    CopyGmToUbContigF32(SmallCUb::P2_IN0, xPtr, (N < SmallCUb::T2_ELEMS) ? N : SmallCUb::T2_ELEMS);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    for (uint32_t ti = 0U; ti < nTiles2; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? SmallCUb::P2_IN0 : SmallCUb::P2_IN1;
        uint32_t outOff = (p == 0U) ? SmallCUb::P2_OUT0 : SmallCUb::P2_OUT1;
        uint32_t off0 = ti * SmallCUb::T2_ELEMS;
        uint32_t cnt = (N - off0 < SmallCUb::T2_ELEMS) ? (N - off0) : SmallCUb::T2_ELEMS;
        if (ti + 1U < nTiles2) {
            uint32_t np = 1U - p;
            uint32_t cntNxt = (N - (off0 + SmallCUb::T2_ELEMS) < SmallCUb::T2_ELEMS) ? (N - (off0 + SmallCUb::T2_ELEMS)) : SmallCUb::T2_ELEMS;
            if (np == 0U) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); } else { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
            CopyGmToUbContigF32((np == 0U) ? SmallCUb::P2_IN0 : SmallCUb::P2_IN1, xPtr + off0 + SmallCUb::T2_ELEMS, cntNxt);
            if (np == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        }
        if (p == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        QscSmallCPass2EncodeTile(args, inOff, outOff, cnt, C, hasTiny, hasZero);
        if (p == 0U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); CopyUbToGmContigI8(qPtr + off0, outOff, cnt); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); CopyUbToGmContigI8(qPtr + off0, outOff, cnt); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
}

QSC_INLINE void QuantSmallCStreamBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    uint32_t C = args.channels;
    uint32_t N = args.rows * C;
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    SetFullMask();
    vector_dup(UbF32<SmallCUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<SmallCUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    SetCmpMaskAddr(SmallCUb::CMP, SmallCUb::NMASK);
    if (args.mode == 1U) {
        vector_dup(UbF32<SmallCUb::SPOS>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
        vector_dup(UbF32<SmallCUb::SNEG>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
        vector_dup(UbF32<SmallCUb::CHMIN>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
        vector_dup(UbF32<SmallCUb::CHMAX>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    } else {
        vector_dup(UbF32<SmallCUb::SNEG>(), -1.0f, 1, 1, 1, 8, 0);
        vector_dup(UbF32<SmallCUb::CHMAX>(), -1.0f, 1, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
    QscSmallCPass1(xPtr, N, args.mode);
    if (args.mode == 1U) { Fold64ToPow2Min(SmallCUb::CHMIN, SmallCUb::T0, SmallCUb::CMASK, C); }
    Fold64ToPow2Max(SmallCUb::CHMAX, SmallCUb::T0, SmallCUb::CMASK, C);
    bool hasTiny = false; bool hasZero = false;
    if (args.mode == 1U) {
        CalibVec64Asym(SmallCUb::CHMIN, SmallCUb::CHMAX, SmallCUb::SCALE, SmallCUb::ZPI, SmallCUb::ZPF, SmallCUb::INV,
                       SmallCUb::PRE, SmallCUb::T0, SmallCUb::T1, SmallCUb::T2, SmallCUb::T3, SmallCUb::ZERO,
                       SmallCUb::ONE, SmallCUb::CMASK, SmallCUb::CMP, C, args.qmin, args.qmax,
                       args.invDenomHi, args.denomF, args.qminF, args.qmaxF, hasTiny, hasZero);
    } else {
        CalibVecSymWithInv(SmallCUb::CHMAX, SmallCUb::SCALE, SmallCUb::ZPI, SmallCUb::INV, SmallCUb::PRE,
                           SmallCUb::T0, SmallCUb::T1, SmallCUb::T2, SmallCUb::T3, SmallCUb::ONE,
                           SmallCUb::CMASK, SmallCUb::CMP, C, 1U, args.mode, args.invDenomHi, args.denomF, hasTiny, hasZero);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    CopyUbToGmContigB32(sPtr, SmallCUb::SCALE, C); CopyUbToGmContigB32(zPtr, SmallCUb::ZPI, C);
    ReplicateAnyPow2InV(SmallCUb::INV, SmallCUb::T0, SmallCUb::T1, SmallCUb::T2, SmallCUb::CMASK, SmallCUb::CMP, C);
    if (args.mode == 1U) { ReplicateAnyPow2InV(SmallCUb::ZPF, SmallCUb::T0, SmallCUb::T1, SmallCUb::T2, SmallCUb::CMASK, SmallCUb::CMP, C); }
    if (hasTiny) { ReplicateAnyPow2InV(SmallCUb::PRE, SmallCUb::T0, SmallCUb::T1, SmallCUb::T2, SmallCUb::CMASK, SmallCUb::CMP, C); }
    QscSmallCPass2(xPtr, qPtr, args, N, C, hasTiny, hasZero);
}

}  // namespace QuantV4
#endif

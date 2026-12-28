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

#include "qsc_pct_large.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

using QscPipeT = decltype(PIPE_V);

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscSetFlag2(uint32_t p)
{
    if (p == 0U) { set_flag(SrcP, DstP, EVENT_ID0); } else { set_flag(SrcP, DstP, EVENT_ID1); }
}

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscWaitFlag2(uint32_t p)
{
    if (p == 0U) { wait_flag(SrcP, DstP, EVENT_ID0); } else { wait_flag(SrcP, DstP, EVENT_ID1); }
}

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscSyncFlag2(uint32_t p)
{
    QscSetFlag2<SrcP, DstP>(p);
    QscWaitFlag2<SrcP, DstP>(p);
}

QSC_INLINE void QscLoadPitchRows(
    uint32_t dstOff, const __gm__ float* src, uint32_t nr, uint32_t width, uint32_t C, bool pitch128)
{
    if (pitch128) { LoadRowsPitch128(dstOff, src, nr, width, C); }
    else { LoadRowsPitch64(dstOff, src, nr, width, C); }
}

QSC_INLINE void QscWideDbNanTileReduce(uint32_t inOff, uint32_t nr, uint8_t nVecsC, bool pitch128)
{
    constexpr uint32_t offNmask = 0x2C900U;
    constexpr uint32_t offSneg = 0x2E400U;
    constexpr uint32_t offCmp = 0x2E500U;
    constexpr uint32_t offChmax = 0x2E600U;
    uint32_t nv = pitch128 ? (nr << 1) : nr;
    if (nv > 128U) {
        uint8_t vHi = static_cast<uint8_t>(nv - 128U);
        vcmpv_eq(UbU8Dyn(offNmask), UbF32Dyn(inOff), UbF32Dyn(inOff), 128, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(UbU8Dyn(offNmask + 1024U), UbF32Dyn(inOff + 32768U), UbF32Dyn(inOff + 32768U), vHi, 1, 1, 1, 8, 8, 8);
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), 128, 1, 1, 8, 8);
        vabs(UbF32Dyn(inOff + 32768U), UbF32Dyn(inOff + 32768U), vHi, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32Dyn(offSneg), 128, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        SetCmpMaskAddr(offCmp, offNmask + 1024U);
        vsel(UbF32Dyn(inOff + 32768U), UbF32Dyn(inOff + 32768U), UbF32Dyn(offSneg), vHi, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        SetCmpMaskAddr(offCmp, offNmask);
        pipe_barrier(PIPE_V);
        vmax(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32Dyn(inOff + 32768U), vHi, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if (pitch128) { TreeFoldPitch128Max(inOff, 64U); } else { TreeFoldPitch64Max(inOff, 128U); }
    } else {
        uint8_t reps = static_cast<uint8_t>(nv);
        vcmpv_eq(UbU8Dyn(offNmask), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8);
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32Dyn(offSneg), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        if (pitch128) { TreeFoldPitch128Max(inOff, nr); } else { TreeFoldPitch64Max(inOff, nr); }
    }
    vmax(UbF32Dyn(offChmax), UbF32Dyn(offChmax), UbF32Dyn(inOff), nVecsC, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QUANT_NOINLINE void Pass1WideDbSymNaNCold(
    const __gm__ float* xPtr, uint32_t firstC, uint32_t R, uint32_t width, uint32_t C, bool pitch128)
{
    constexpr uint32_t p1In0 = 0x00000U;
    constexpr uint32_t p1In1 = 0x10200U;
    uint32_t r1Tile = pitch128 ? 128U : 256U;
    uint8_t nVecsC = pitch128 ? 2U : 1U;
    SetFullMask();
    SetCmpMaskAddr(0x2E500U, 0x2C900U);
    vector_dup(UbF32<0x2E600U>(), -1.0f, nVecsC, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    uint32_t nTiles1 = (R + r1Tile - 1U) / r1Tile;
    uint32_t nr0 = (R < r1Tile) ? R : r1Tile;
    QscLoadPitchRows(p1In0, xPtr + firstC, nr0, width, C, pitch128);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    for (uint32_t ti = 0U; ti < nTiles1; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? p1In0 : p1In1;
        uint32_t r0 = ti * r1Tile;
        uint32_t nr = (R - r0 < r1Tile) ? (R - r0) : r1Tile;
        if (ti + 1U < nTiles1) {
            uint32_t np = 1U - p;
            uint32_t nxtOff = (np == 0U) ? p1In0 : p1In1;
            uint32_t nrNxt = (R - (r0 + r1Tile) < r1Tile) ? (R - (r0 + r1Tile)) : r1Tile;
            QscWaitFlag2<PIPE_V, PIPE_MTE2>(np);
            QscLoadPitchRows(nxtOff, xPtr + static_cast<uint64_t>(r0 + r1Tile) * C + firstC, nrNxt, width, C, pitch128);
            QscSetFlag2<PIPE_MTE2, PIPE_V>(np);
        }
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p);
        QscWideDbNanTileReduce(inOff, nr, nVecsC, pitch128);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

QUANT_NOINLINE void CalibWideSpSymCold(
    uint32_t inOff, uint32_t w1Off, uint32_t scOff, uint32_t zpOff, uint32_t invOff, uint32_t preOff,
    uint32_t t0Off, uint32_t t1Off, uint32_t t2Off, uint32_t t3Off,
    uint32_t oneOff, uint32_t snegOff, uint32_t nMaskOff, uint32_t cmaskOff, uint32_t cmpOff,
    uint32_t R, uint32_t width, uint8_t nVecsC, uint8_t reps, uint32_t mode,
    float invDenomHi, float denomF, bool pitch128, bool& hasNaN, bool& hasTiny, bool& hasZero)
{
    SetFullMask();
    vcmpv_eq(UbU8Dyn(cmaskOff), UbF32Dyn(w1Off), UbF32Dyn(w1Off), nVecsC, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t m0 = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
    uint64_t m1 = (width <= 64U) ? 0ULL : ((width == 128U) ? ~0ULL : ((1ULL << (width - 64U)) - 1ULL));
    const __ubuf__ uint64_t* nm = UbU64Dyn(cmaskOff);
    hasNaN = ((nm[0] & m0) != m0) || (pitch128 && ((nm[1] & m1) != m1));
    if (hasNaN) {
        SetCmpMaskAddr(cmpOff, nMaskOff);
        vcmpv_eq(UbU8Dyn(nMaskOff), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8);
        vabs(UbF32Dyn(w1Off), UbF32Dyn(inOff), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(UbF32Dyn(w1Off), UbF32Dyn(w1Off), UbF32Dyn(snegOff), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        if (pitch128) { TreeFoldPitch128Max(w1Off, R); } else { TreeFoldPitch64Max(w1Off, R); }
    }
    CalibVecSymWithInv(w1Off, scOff, zpOff, invOff, preOff, t0Off, t1Off, t2Off, t3Off, oneOff,
                       cmaskOff, cmpOff, width, nVecsC, mode, invDenomHi, denomF, hasTiny, hasZero);
    SetFullMask();
}

struct WideSp256ColdUb {
    static constexpr uint32_t IN = 0x00000U;
    static constexpr uint32_t W0 = 0x10100U;
    static constexpr uint32_t F16 = 0x20200U;
    static constexpr uint32_t OUT = 0x28300U;
    static constexpr uint32_t NMASK = 0x2C400U;
    static constexpr uint32_t PRE = 0x2CC00U;
    static constexpr uint32_t INV = 0x2D000U;
    static constexpr uint32_t SCALE = 0x2D400U;
    static constexpr uint32_t ZPI = 0x2D800U;
    static constexpr uint32_t ZERO = 0x2DC00U;
    static constexpr uint32_t ONE = 0x2DD00U;
    static constexpr uint32_t CMP = 0x2DE00U;
};

QSC_INLINE void QscWideSp256ColdReduce(uint32_t R, uint32_t nV)
{
    pipe_barrier(PIPE_MTE3);
    SetFullMask();
    vector_dup(UbF32<WideSp256ColdUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideSp256ColdUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<WideSp256ColdUb::ZPI>(), 0, 4, 1, 1, 8, 0);
    SetCmpMaskAddr(WideSp256ColdUb::CMP, WideSp256ColdUb::NMASK);
    pipe_barrier(PIPE_V);
    for (uint32_t off = 0U; off < nV; off += 128U) {
        uint8_t chunk = static_cast<uint8_t>((nV - off < 128U) ? (nV - off) : 128U);
        vcmpv_eq(UbU8Dyn(WideSp256ColdUb::NMASK + (off << 3)), UbF32Dyn(WideSp256ColdUb::IN + (off << 8)),
                 UbF32Dyn(WideSp256ColdUb::IN + (off << 8)), chunk, 1, 1, 1, 8, 8, 8);
        vabs(UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), UbF32Dyn(WideSp256ColdUb::IN + (off << 8)), chunk, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    SetCmpMaskAddr(WideSp256ColdUb::CMP, WideSp256ColdUb::NMASK);
    pipe_barrier(PIPE_V);
    for (uint32_t off = 0U; off < nV; off += 128U) {
        uint8_t chunk = static_cast<uint8_t>((nV - off < 128U) ? (nV - off) : 128U);
        if (off > 0U) { SetCmpMaskAddr(WideSp256ColdUb::CMP, WideSp256ColdUb::NMASK + (off << 3)); pipe_barrier(PIPE_V); }
        vsel(UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)),
             UbF32<WideSp256ColdUb::ZERO>(), chunk, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    }
    pipe_barrier(PIPE_V);
    TreeFoldPitch256Max(WideSp256ColdUb::W0, R);
}

QSC_INLINE void QscWideSp256ColdEncode(
    __gm__ int8_t* qPtr, uint32_t R, uint32_t C, uint32_t firstC, uint32_t nV, float qminF, float qmaxF)
{
    vdiv(UbF32<WideSp256ColdUb::INV>(), UbF32<WideSp256ColdUb::ONE>(), UbF32<WideSp256ColdUb::INV>(), 4, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0U; r < R; ++r) {
        uint32_t ro = r << 10;
        vmul(UbF32Dyn(WideSp256ColdUb::W0 + ro), UbF32Dyn(WideSp256ColdUb::IN + ro), UbF32<WideSp256ColdUb::PRE>(), 4, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0U; r < R; ++r) {
        uint32_t ro = r << 10;
        vmul(UbF32Dyn(WideSp256ColdUb::W0 + ro), UbF32Dyn(WideSp256ColdUb::W0 + ro), UbF32<WideSp256ColdUb::INV>(), 4, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t off = 0U; off < nV; off += 128U) {
        uint8_t chunk = static_cast<uint8_t>((nV - off < 128U) ? (nV - off) : 128U);
        vmaxs(UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), qminF, chunk, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), qmaxF, chunk, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        SetCmpMaskAddr(WideSp256ColdUb::CMP, WideSp256ColdUb::NMASK + (off << 3)); pipe_barrier(PIPE_V);
        vsel(UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), UbF32<WideSp256ColdUb::ZERO>(), chunk, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        vconv_f322f16o(UbF16Dyn(WideSp256ColdUb::F16 + (off << 7)), UbF32Dyn(WideSp256ColdUb::W0 + (off << 8)), chunk, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8Dyn(WideSp256ColdUb::OUT + (off << 6)), UbF16Dyn(WideSp256ColdUb::F16 + (off << 7)), static_cast<uint8_t>((chunk + 1U) >> 1), 1, 1, 4, 8); pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(qPtr + firstC, UbI8<WideSp256ColdUb::OUT>(), 0, static_cast<uint16_t>(R), 8, 0, static_cast<uint16_t>((C - 256U) >> 5));
    pipe_barrier(PIPE_MTE3);
}

QUANT_NOINLINE void WideSp256ColdRecovery(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qPtr, uint64_t meta, uint32_t cid)
{
    uint32_t R = static_cast<uint32_t>(meta & 0xFFFFULL);
    uint32_t C = static_cast<uint32_t>((meta >> 16) & 0xFFFFFFULL);
    uint32_t mode = static_cast<uint32_t>((meta >> 40) & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((meta >> 48) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((meta >> 56) & 0xFFULL));
    uint32_t firstC = cid << 8;
    uint32_t nV = R << 2;
    QscWideSp256ColdReduce(R, nV);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ float* rP = UbF32<WideSp256ColdUb::W0>();
    __ubuf__ float* scP = UbF32<WideSp256ColdUb::SCALE>();
    __ubuf__ float* preP = UbF32<WideSp256ColdUb::PRE>();
    __ubuf__ float* adjP = UbF32<WideSp256ColdUb::INV>();
    for (uint32_t i = 0U; i < 256U; ++i) {
        float rv = rP[i]; float sc = 1.0f; int32_t z = 0;
        CalibChannelScalarCold(rv == 0.0f, -rv, rv, 0ULL, mode, qmin, qmax, sc, z);
        scP[i] = sc;
        if (sc < static_cast<float>(TINY_THRESH)) { preP[i] = static_cast<float>(PRE_MUL_F32); adjP[i] = sc * static_cast<float>(PRE_MUL_F32); }
        else { preP[i] = 1.0f; adjP[i] = sc; }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(sPtr + firstC, UbF32<WideSp256ColdUb::SCALE>(), 0, 1, 32, 0, 0);
    copy_ubuf_to_gm(zPtr + firstC, UbI32<WideSp256ColdUb::ZPI>(), 0, 1, 32, 0, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    QscWideSp256ColdEncode(qPtr, R, C, firstC, nV, static_cast<float>(qmin), static_cast<float>(qmax));
}

QUANT_NOINLINE void WideSp256ColdFromUb(uint32_t cid)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(0x2EC00U));
    WideSp256ColdRecovery(reinterpret_cast<__gm__ float*>(svU[0]), reinterpret_cast<__gm__ int32_t*>(svU[1]),
                          reinterpret_cast<__gm__ int8_t*>(svU[2]), svU[3], cid);
}

struct WideSp256Ub {
    static constexpr uint32_t IN = 0x00000U;
    static constexpr uint32_t W0 = 0x10100U;
    static constexpr uint32_t W1 = 0x18200U;
    static constexpr uint32_t F16 = 0x20300U;
    static constexpr uint32_t OUT0 = 0x24400U;
    static constexpr uint32_t SCALE = 0x28600U;
    static constexpr uint32_t ZPI = 0x28A00U;
    static constexpr uint32_t INV = 0x28F00U;
    static constexpr uint32_t ONE = 0x29400U;
    static constexpr uint32_t CMASK = 0x29500U;
    static constexpr uint32_t CM2 = 0x29600U;
    static constexpr uint32_t CMP = 0x29700U;
    static constexpr uint32_t T0 = 0x29800U;
    static constexpr uint32_t T1 = 0x29C00U;
    static constexpr uint32_t T2 = 0x2A000U;
    static constexpr uint32_t T3 = 0x2A400U;
    static constexpr uint32_t SAVED = 0x2EC00U;
};

QSC_INLINE void QscWideSp256FoldQ16(uint32_t qIdx, uint32_t dstOff, bool mergeToW0)
{
    vabs(UbF32Dyn(dstOff), UbF32Dyn(WideSp256Ub::IN + (qIdx << 14)), 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmax(UbF32Dyn(dstOff), UbF32Dyn(dstOff), UbF32Dyn(dstOff + 8192U), 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmax(UbF32Dyn(dstOff), UbF32Dyn(dstOff), UbF32Dyn(dstOff + 4096U), 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmax(UbF32Dyn(dstOff), UbF32Dyn(dstOff), UbF32Dyn(dstOff + 2048U), 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmax(UbF32Dyn(dstOff), UbF32Dyn(dstOff), UbF32Dyn(dstOff + 1024U), 4, 1, 1, 1, 8, 8, 8);
    if (mergeToW0) {
        pipe_barrier(PIPE_V);
        vmax(UbF32<WideSp256Ub::W0>(), UbF32<WideSp256Ub::W0>(), UbF32Dyn(dstOff), 4, 1, 1, 1, 8, 8, 8);
    }
}

QSC_INLINE void QscWideSp256Pass1(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qPtr,
    uint64_t meta, uint32_t R, uint32_t C, uint32_t firstC, uint32_t qBase, uint16_t srcGap)
{
    if (R == 64U) {
        uint32_t q0 = qBase; uint32_t q1 = (qBase + 1U) & 3U; uint32_t q2 = (qBase + 2U) & 3U; uint32_t q3 = (qBase + 3U) & 3U;
        copy_gm_to_ubuf(UbF32Dyn(WideSp256Ub::IN + (q0 << 14)), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(q0 << 4) * C + firstC), 0, 16, 32, srcGap, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(UbF32Dyn(WideSp256Ub::IN + (q1 << 14)), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(q1 << 4) * C + firstC), 0, 16, 32, srcGap, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf(UbF32Dyn(WideSp256Ub::IN + (q2 << 14)), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(q2 << 4) * C + firstC), 0, 16, 32, srcGap, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        copy_gm_to_ubuf(UbF32Dyn(WideSp256Ub::IN + (q3 << 14)), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(q3 << 4) * C + firstC), 0, 16, 32, srcGap, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    } else {
        copy_gm_to_ubuf(UbF32<WideSp256Ub::IN>(), const_cast<__gm__ float*>(xPtr + firstC), 0, static_cast<uint16_t>(R), 32, srcGap, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    AscendC::ICachePreLoad(2);
    SetFullMask();
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(WideSp256Ub::SAVED));
    svU[0] = reinterpret_cast<uint64_t>(sPtr); svU[1] = reinterpret_cast<uint64_t>(zPtr);
    svU[2] = reinterpret_cast<uint64_t>(qPtr); svU[3] = meta;
    vector_dup(UbF32<WideSp256Ub::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<WideSp256Ub::ZPI>(), 0, 4, 1, 1, 8, 0);
    if (R == 64U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); QscWideSp256FoldQ16(qBase, WideSp256Ub::W0, false);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); QscWideSp256FoldQ16((qBase + 1U) & 3U, WideSp256Ub::W1, true);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); QscWideSp256FoldQ16((qBase + 2U) & 3U, WideSp256Ub::W1, true);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); QscWideSp256FoldQ16((qBase + 3U) & 3U, WideSp256Ub::W1, true);
        pipe_barrier(PIPE_V);
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (R <= 32U) {
        vabs(UbF32<WideSp256Ub::W0>(), UbF32<WideSp256Ub::IN>(), static_cast<uint8_t>(R << 2), 1, 1, 8, 8); pipe_barrier(PIPE_V);
        TreeFoldPitch256Max(WideSp256Ub::W0, R);
    } else {
        uint8_t rBv = static_cast<uint8_t>((R - 32U) << 2);
        vabs(UbF32<WideSp256Ub::W0>(), UbF32<WideSp256Ub::IN>(), 128, 1, 1, 8, 8);
        vabs(UbF32<WideSp256Ub::W1>(), UbF32Dyn(WideSp256Ub::IN + 32768U), rBv, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32<WideSp256Ub::W0>(), UbF32<WideSp256Ub::W0>(), UbF32<WideSp256Ub::W1>(), rBv, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        TreeFoldPitch256Max(WideSp256Ub::W0, 32U);
    }
}

QSC_INLINE void QscWideSp256Calib(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, uint32_t firstC, uint32_t mode, int32_t qmax, float invDenomHi)
{
    vmin(UbF32<WideSp256Ub::T0>(), UbF32<WideSp256Ub::W0>(), UbF32Dyn(WideSp256Ub::W0 + 512U), 2, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(WideSp256Ub::T0 + 512U), UbF32<WideSp256Ub::W0>(), UbF32Dyn(WideSp256Ub::W0 + 512U), 2, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<WideSp256Ub::SCALE>(), UbF32<WideSp256Ub::W0>(), invDenomHi, 4, 1, 1, 8, 8);
    if (mode == 3U) {
        vector_dup(UbU32<WideSp256Ub::T3>(), 0x7F800000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vmin(UbF32<WideSp256Ub::T0>(), UbF32<WideSp256Ub::T0>(), UbF32Dyn(WideSp256Ub::T0 + 256U), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(WideSp256Ub::T0 + 512U), UbF32Dyn(WideSp256Ub::T0 + 512U), UbF32Dyn(WideSp256Ub::T0 + 768U), 1, 1, 1, 1, 8, 8, 8);
        vand(UbU16<WideSp256Ub::T1>(), UbU16<WideSp256Ub::SCALE>(), UbU16<WideSp256Ub::T3>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmuls(UbF32<WideSp256Ub::T2>(), UbF32<WideSp256Ub::T1>(), static_cast<float>(qmax), 4, 1, 1, 8, 8);
        vmuls(UbF32<WideSp256Ub::SCALE>(), UbF32<WideSp256Ub::T1>(), 2.0f, 4, 1, 1, 8, 8);
        SetCmpMaskAddr(WideSp256Ub::CMP, WideSp256Ub::CMASK + 64U); pipe_barrier(PIPE_V);
        vcmpv_lt(UbU8Dyn(WideSp256Ub::CMASK + 64U), UbF32<WideSp256Ub::T2>(), UbF32<WideSp256Ub::W0>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32<WideSp256Ub::SCALE>(), UbF32<WideSp256Ub::SCALE>(), UbF32<WideSp256Ub::T1>(), 4, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        vector_dup(UbU32<WideSp256Ub::T3>(), 0x7F000000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(sPtr + firstC, UbF32<WideSp256Ub::SCALE>(), 0, 1, 32, 0, 0);
        copy_ubuf_to_gm(zPtr + firstC, UbI32<WideSp256Ub::ZPI>(), 0, 1, 32, 0, 0);
        vsub(UbI32<WideSp256Ub::INV>(), UbI32<WideSp256Ub::T3>(), UbI32<WideSp256Ub::SCALE>(), 4, 1, 1, 1, 8, 8, 8);
    } else {
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(sPtr + firstC, UbF32<WideSp256Ub::SCALE>(), 0, 1, 32, 0, 0);
        copy_ubuf_to_gm(zPtr + firstC, UbI32<WideSp256Ub::ZPI>(), 0, 1, 32, 0, 0);
        vmin(UbF32<WideSp256Ub::T0>(), UbF32<WideSp256Ub::T0>(), UbF32Dyn(WideSp256Ub::T0 + 256U), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(WideSp256Ub::T0 + 512U), UbF32Dyn(WideSp256Ub::T0 + 512U), UbF32Dyn(WideSp256Ub::T0 + 768U), 1, 1, 1, 1, 8, 8, 8);
        vdiv(UbF32<WideSp256Ub::INV>(), UbF32<WideSp256Ub::ONE>(), UbF32<WideSp256Ub::SCALE>(), 4, 1, 1, 1, 8, 0, 8);
    }
    pipe_barrier(PIPE_V);
}

QSC_INLINE bool QscPartitionGroups(uint32_t totalGroups, uint32_t& gStart, uint32_t& gCount)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t nCores = static_cast<uint32_t>(get_block_num());
    const uint32_t safeCores = (nCores > 0U) ? nCores : 1U;
    uint32_t baseG = totalGroups / safeCores;
    uint32_t remG = totalGroups - baseG * safeCores;
    gStart = cid * baseG + ((cid < remG) ? cid : remG);
    gCount = baseG + ((cid < remG) ? 1U : 0U);
    return gCount > 0U;
}

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscSetFlag3(uint32_t s)
{
    if (s == 0U) { set_flag(SrcP, DstP, EVENT_ID0); }
    else if (s == 1U) { set_flag(SrcP, DstP, EVENT_ID1); }
    else { set_flag(SrcP, DstP, EVENT_ID2); }
}

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscWaitFlag3(uint32_t s)
{
    if (s == 0U) { wait_flag(SrcP, DstP, EVENT_ID0); }
    else if (s == 1U) { wait_flag(SrcP, DstP, EVENT_ID1); }
    else { wait_flag(SrcP, DstP, EVENT_ID2); }
}

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscSyncFlag3(uint32_t s)
{
    QscSetFlag3<SrcP, DstP>(s);
    QscWaitFlag3<SrcP, DstP>(s);
}

template <QscPipeT SrcP, QscPipeT DstP>
QSC_INLINE void QscSyncFlag4(uint32_t q)
{
    if (q == 0U) { set_flag(SrcP, DstP, EVENT_ID0); wait_flag(SrcP, DstP, EVENT_ID0); }
    else if (q == 1U) { set_flag(SrcP, DstP, EVENT_ID1); wait_flag(SrcP, DstP, EVENT_ID1); }
    else if (q == 2U) { set_flag(SrcP, DstP, EVENT_ID2); wait_flag(SrcP, DstP, EVENT_ID2); }
    else { set_flag(SrcP, DstP, EVENT_ID3); wait_flag(SrcP, DstP, EVENT_ID3); }
}

QSC_INLINE void QscWideSp256EncodeQuad(
    __gm__ int8_t* qPtr, uint32_t qi, uint32_t R, uint32_t C, uint32_t firstC, uint32_t qBase,
    int32_t qmin, int32_t qmax, uint16_t dstGap)
{
    uint32_t qIdx = (R == 64U) ? ((qBase + qi) & 3U) : qi;
    uint32_t r0 = qIdx << 4; uint32_t nr = (R - r0 < 16U) ? (R - r0) : 16U;
    uint32_t inOff = WideSp256Ub::IN + (r0 << 10); uint32_t outOff = WideSp256Ub::OUT0 + (qi << 12);
    uint8_t nr8 = static_cast<uint8_t>(nr); uint8_t nv = static_cast<uint8_t>(nr << 2); uint8_t nv16 = static_cast<uint8_t>(nr << 1);
    if (qi == 0U) {
        vcmpvs_gt(UbU8<WideSp256Ub::CMASK>(), UbF32<WideSp256Ub::T0>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
        vcmpvs_lt(UbU8<WideSp256Ub::CM2>(), UbF32Dyn(WideSp256Ub::T0 + 512U), 1.0e35f, 1, 1, 1, 8, 8);
    }
    for (uint32_t k = 0U; k < 1024U; k += 256U) {
        vmul(UbF32Dyn(WideSp256Ub::W1 + k), UbF32Dyn(inOff + k), UbF32Dyn(WideSp256Ub::INV + k), nr8, 1, 1, 1, 32, 32, 0);
    }
    pipe_barrier(PIPE_V);
    if (qi == 0U) { vand(UbU16<WideSp256Ub::CMASK>(), UbU16<WideSp256Ub::CMASK>(), UbU16<WideSp256Ub::CM2>(), 1, 1, 1, 1, 8, 8, 8); set_flag(PIPE_V, PIPE_S, EVENT_ID0); }
    if (__builtin_expect(qmin > -qmax, 0)) {
        vmaxs(UbF32<WideSp256Ub::W0>(), UbF32<WideSp256Ub::W1>(), static_cast<float>(qmin), nv, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(UbF32<WideSp256Ub::W1>(), UbF32<WideSp256Ub::W0>(), static_cast<float>(qmax), nv, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    }
    vconv_f322f16o(UbF16<WideSp256Ub::F16>(), UbF32<WideSp256Ub::W1>(), nv, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    vconv_f162s8r(UbI8Dyn(outOff), UbF16<WideSp256Ub::F16>(), nv16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    QscSyncFlag4<PIPE_V, PIPE_MTE3>(qi);
    copy_ubuf_to_gm(qPtr + static_cast<uint64_t>(r0) * C + firstC, UbI8Dyn(outOff), 0, static_cast<uint16_t>(nr), 8, 0, dstGap);
}

QSC_INLINE void QuantWideSp256SymBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, float invDenomHi)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t R = static_cast<uint32_t>(meta & 0xFFFFULL);
    uint32_t C = static_cast<uint32_t>((meta >> 16) & 0xFFFFFFULL);
    uint32_t mode = static_cast<uint32_t>((meta >> 40) & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((meta >> 48) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((meta >> 56) & 0xFFULL));
    uint32_t firstC = cid << 8;
    if (firstC >= C) { return; }
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    uint32_t qBase = cid & 3U;
    uint16_t srcGap = static_cast<uint16_t>(((C << 2) - 1024U) >> 5);
    uint16_t dstGap = static_cast<uint16_t>((C - 256U) >> 5);
    QscWideSp256Pass1(xPtr, sPtr, zPtr, qPtr, meta, R, C, firstC, qBase, srcGap);
    QscWideSp256Calib(sPtr, zPtr, firstC, mode, qmax, invDenomHi);
    uint32_t nQ = (R + 15U) >> 4;
    for (uint32_t qi = 0U; qi < nQ; ++qi) {
        QscWideSp256EncodeQuad(qPtr, qi, R, C, firstC, qBase, qmin, qmax, dstGap);
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(UbU64<WideSp256Ub::CMASK>()[0] == ~0ULL, 1)) { return; }
    WideSp256ColdFromUb(cid);
}

}  // namespace QuantV4
#endif

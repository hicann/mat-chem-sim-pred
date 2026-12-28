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

#include "qsc_smallc_stream.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct RsSymColdUb {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t W = 0x08100U;
    static constexpr uint32_t PRE = 0x10200U;
    static constexpr uint32_t INV = 0x18300U;
    static constexpr uint32_t F16 = 0x20400U;
    static constexpr uint32_t OUT = 0x24500U;
    static constexpr uint32_t NMASK = 0x26600U;
    static constexpr uint32_t T0 = 0x26B00U;
    static constexpr uint32_t T1 = 0x27B00U;
    static constexpr uint32_t T2 = 0x28B00U;
    static constexpr uint32_t T3 = 0x29B00U;
    static constexpr uint32_t T4 = 0x2AB00U;
    static constexpr uint32_t ZPI = 0x2BB00U;
    static constexpr uint32_t ZERO = 0x2BF00U;
    static constexpr uint32_t ONE = 0x2C000U;
    static constexpr uint32_t CMP = 0x2C100U;
    static constexpr uint32_t SC_C = 0x2C200U;
};

QSC_INLINE void QscRsSymColdPass1(
    const __gm__ float* xPtr, __gm__ int8_t* qRawPtr,
    uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t cid, uint8_t nVecC8, uint16_t rowBlkF32)
{
    SetFullMask();
    vector_dup(UbF32<RsSymColdUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsSymColdUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<RsSymColdUb::ZPI>(), 0, 4, 1, 1, 8, 0);
    vector_dup(UbF32<RsSymColdUb::INV>(), 0.0f, nVecC8, 1, 1, 8, 0);
    SetCmpMaskAddr(RsSymColdUb::CMP, RsSymColdUb::NMASK);
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0U; r < encRows; ++r) {
        copy_gm_to_ubuf(UbF32<RsSymColdUb::X>(), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(encStart + r) * C), 0, 1, rowBlkF32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vcmpv_eq(UbU8<RsSymColdUb::NMASK>(), UbF32<RsSymColdUb::X>(), UbF32<RsSymColdUb::X>(), nVecC8, 1, 1, 1, 8, 8, 8);
        vabs(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::X>(), nVecC8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::ZERO>(), nVecC8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        vmax(UbF32<RsSymColdUb::INV>(), UbF32<RsSymColdUb::INV>(), UbF32<RsSymColdUb::W>(), nVecC8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(qRawPtr + static_cast<uint64_t>(cid) * (static_cast<uint64_t>(C) << 2)), UbF32<RsSymColdUb::INV>(), 0, 1, rowBlkF32, 0, 0);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 2));
    wait_flag_dev(2);
}

QSC_INLINE void QscRsSymColdBuildInv(
    __gm__ float* sPtr, uint32_t C, uint32_t nVecC, uint8_t nVecC8, uint16_t rowBlkF32)
{
    copy_gm_to_ubuf(UbF32<RsSymColdUb::W>(), sPtr, 0, 1, rowBlkF32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const __ubuf__ float* sUb = UbF32<RsSymColdUb::W>();
    __ubuf__ float* preUb = UbF32<RsSymColdUb::PRE>();
    __ubuf__ float* sAdjUb = UbF32<RsSymColdUb::X>();
    for (uint32_t c = 0U; c < C; ++c) {
        if (sUb[c] < static_cast<float>(TINY_THRESH)) { preUb[c] = static_cast<float>(PRE_MUL_F32); sAdjUb[c] = sUb[c] * static_cast<float>(PRE_MUL_F32); }
        else { preUb[c] = 1.0f; sAdjUb[c] = sUb[c]; }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    vdiv(UbF32<RsSymColdUb::INV>(), UbF32<RsSymColdUb::ONE>(), UbF32<RsSymColdUb::X>(), nVecC8, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
    for (uint32_t vc = 0U; vc < nVecC; vc += 16U) {
        uint8_t ch = static_cast<uint8_t>((nVecC - vc < 16U) ? (nVecC - vc) : 16U);
        vector_dup(UbU32<RsSymColdUb::T3>(), 0xFFFFF000U, ch, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        RefineInvDekker(RsSymColdUb::INV + (vc << 8), RsSymColdUb::X + (vc << 8), RsSymColdUb::ONE,
                        RsSymColdUb::T0, RsSymColdUb::T1, RsSymColdUb::T2, RsSymColdUb::T3, RsSymColdUb::T4, ch);
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscRsSymColdCalibAndInv(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qRawPtr,
    uint32_t C, uint32_t nVecC, uint32_t cid, uint32_t nCores,
    uint32_t mode, int32_t qmin, int32_t qmax, uint8_t nVecC8, uint16_t rowBlkF32)
{
    uint32_t baseV = nVecC / nCores; uint32_t remV = nVecC - baseV * nCores;
    uint32_t vStart = cid * baseV + ((cid < remV) ? cid : remV);
    uint32_t vCount = baseV + ((cid < remV) ? 1U : 0U);
    for (uint32_t sv = 0U; sv < vCount; sv += 4U) {
        uint32_t cv = (vCount - sv < 4U) ? (vCount - sv) : 4U;
        uint32_t firstV = vStart + sv;
        uint16_t bLen = static_cast<uint16_t>(cv << 3);
        copy_gm_to_ubuf(UbF32<RsSymColdUb::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(qRawPtr + (firstV << 8))),
                        0, static_cast<uint16_t>(nCores), bLen, static_cast<uint16_t>((nVecC - cv) << 3), 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t p = 1U; p < nCores; ++p) {
            vmax(UbF32<RsSymColdUb::X>(), UbF32<RsSymColdUb::X>(), UbF32Dyn(RsSymColdUb::X + p * (cv << 8)), static_cast<uint8_t>(cv), 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const __ubuf__ float* rP = UbF32<RsSymColdUb::X>();
        __ubuf__ float* scP = UbF32<RsSymColdUb::SC_C>();
        for (uint32_t i = 0U; i < (cv << 6); ++i) {
            float sc = 1.0f; int32_t z = 0;
            CalibChannelScalarCold(rP[i] == 0.0f, 0.0f, rP[i], 0ULL, mode, qmin, qmax, sc, z);
            scP[i] = sc;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(sPtr + (firstV << 6), UbF32<RsSymColdUb::SC_C>(), 0, 1, bLen, 0, 0);
        copy_ubuf_to_gm(zPtr + (firstV << 6), UbI32<RsSymColdUb::ZPI>(), 0, 1, bLen, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 3)); wait_flag_dev(3);
    QscRsSymColdBuildInv(sPtr, C, nVecC, nVecC8, rowBlkF32);
}

QUANT_NOINLINE void RowSplitSymColdRecovery(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qRawPtr,
    uint64_t rcPacked, uint64_t cfgPacked, uint32_t cid, uint32_t nCores)
{
    uint32_t R = static_cast<uint32_t>(rcPacked & 0xFFFFFFFFULL);
    uint32_t C = static_cast<uint32_t>(rcPacked >> 32);
    uint32_t mode = static_cast<uint32_t>(cfgPacked & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((cfgPacked >> 8) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((cfgPacked >> 16) & 0xFFULL));
    uint32_t nVecC = C >> 6; uint8_t nVecC8 = static_cast<uint8_t>(nVecC);
    uint16_t rowBlkF32 = static_cast<uint16_t>(C >> 3); uint16_t rowBlkI8 = static_cast<uint16_t>(C >> 5);
    uint32_t baseRows = R / nCores; uint32_t remRows = R - baseRows * nCores;
    uint32_t encStart = cid * baseRows + ((cid < remRows) ? cid : remRows);
    uint32_t encRows = baseRows + ((cid < remRows) ? 1U : 0U);
    QscRsSymColdPass1(xPtr, qRawPtr, encStart, encRows, C, cid, nVecC8, rowBlkF32);
    QscRsSymColdCalibAndInv(sPtr, zPtr, qRawPtr, C, nVecC, cid, nCores, mode, qmin, qmax, nVecC8, rowBlkF32);
    SetCmpMaskAddr(RsSymColdUb::CMP, RsSymColdUb::NMASK);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    uint8_t reps16 = static_cast<uint8_t>((nVecC + 1U) >> 1);
    for (uint32_t r = 0U; r < encRows; ++r) {
        copy_gm_to_ubuf(UbF32<RsSymColdUb::X>(), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(encStart + r) * C), 0, 1, rowBlkF32, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vcmpv_eq(UbU8<RsSymColdUb::NMASK>(), UbF32<RsSymColdUb::X>(), UbF32<RsSymColdUb::X>(), nVecC8, 1, 1, 1, 8, 8, 8);
        vmul(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::X>(), UbF32<RsSymColdUb::PRE>(), nVecC8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmul(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::INV>(), nVecC8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmaxs(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::W>(), static_cast<float>(qmin), nVecC8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::W>(), static_cast<float>(qmax), nVecC8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::W>(), UbF32<RsSymColdUb::ZERO>(), nVecC8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        vconv_f322f16o(UbF16<RsSymColdUb::F16>(), UbF32<RsSymColdUb::W>(), nVecC8, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8<RsSymColdUb::OUT>(), UbF16<RsSymColdUb::F16>(), reps16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(qRawPtr + static_cast<uint64_t>(encStart + r) * C, UbI8<RsSymColdUb::OUT>(), 0, 1, rowBlkI8, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
}

struct RsAsymColdUb {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t W = 0x08100U;
    static constexpr uint32_t PRE = 0x10200U;
    static constexpr uint32_t INV = 0x18300U;
    static constexpr uint32_t ZPF = 0x20400U;
    static constexpr uint32_t F16 = 0x28500U;
    static constexpr uint32_t OUT = 0x2C500U;
    static constexpr uint32_t NMASK = 0x2E600U;
    static constexpr uint32_t SC_C = 0x2EA00U;
    static constexpr uint32_t ZP_C = 0x2EC00U;
    static constexpr uint32_t SPOS = 0x2EE00U;
    static constexpr uint32_t SNEG = 0x2EF00U;
    static constexpr uint32_t ZERO = 0x2F000U;
    static constexpr uint32_t ONE = 0x2F100U;
    static constexpr uint32_t CMP = 0x2F200U;
};

QSC_INLINE void QscRsAsymColdPass1(
    const __gm__ float* xPtr, __gm__ int8_t* qRawPtr,
    uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t cid,
    uint32_t batchR1, uint32_t nVecC, uint8_t nVecC8, uint16_t rowBlkF32, uint64_t halfScrBytes)
{
    SetFullMask();
    vector_dup(UbF32<RsAsymColdUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymColdUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymColdUb::SPOS>(), 3.402823466e+38f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymColdUb::SNEG>(), -3.402823466e+38f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymColdUb::INV>(), 3.402823466e+38f, nVecC8, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymColdUb::ZPF>(), -3.402823466e+38f, nVecC8, 1, 1, 8, 0);
    SetCmpMaskAddr(RsAsymColdUb::CMP, RsAsymColdUb::NMASK); pipe_barrier(PIPE_V);
    for (uint32_t r0 = 0U; r0 < encRows; r0 += batchR1) {
        uint32_t nr = (encRows - r0 < batchR1) ? (encRows - r0) : batchR1;
        uint8_t nV8 = static_cast<uint8_t>(nr * nVecC);
        copy_gm_to_ubuf(UbF32<RsAsymColdUb::X>(), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(encStart + r0) * C), 0, 1, static_cast<uint16_t>(nr * rowBlkF32), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vcmpv_eq(UbU8<RsAsymColdUb::NMASK>(), UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::X>(), nV8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::SPOS>(), nV8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        for (uint32_t rr = 0U; rr < nr; ++rr) {
            vmin(UbF32<RsAsymColdUb::INV>(), UbF32<RsAsymColdUb::INV>(), UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), nVecC8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
        vsel(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::SNEG>(), nV8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        for (uint32_t rr = 0U; rr < nr; ++rr) {
            vmax(UbF32<RsAsymColdUb::ZPF>(), UbF32<RsAsymColdUb::ZPF>(), UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), nVecC8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    uint64_t cidOff = static_cast<uint64_t>(cid) * (static_cast<uint64_t>(C) << 2);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(qRawPtr + cidOff), UbF32<RsAsymColdUb::INV>(), 0, 1, rowBlkF32, 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(qRawPtr + halfScrBytes + cidOff), UbF32<RsAsymColdUb::ZPF>(), 0, 1, rowBlkF32, 0, 0);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 2)); wait_flag_dev(2);
}

QSC_INLINE void QscRsAsymColdCalibAndInv(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qRawPtr,
    uint32_t nVecC, uint32_t cid, uint32_t nCores, int32_t qmin, int32_t qmax,
    uint8_t nVecC8, uint16_t rowBlkF32, uint64_t halfScrBytes)
{
    uint32_t baseV = nVecC / nCores; uint32_t remV = nVecC - baseV * nCores;
    uint32_t vStart = cid * baseV + ((cid < remV) ? cid : remV);
    uint32_t vCount = baseV + ((cid < remV) ? 1U : 0U);
    for (uint32_t sv = 0U; sv < vCount; sv += 2U) {
        uint32_t cv = (vCount - sv < 2U) ? (vCount - sv) : 2U;
        uint32_t firstV = vStart + sv;
        uint16_t bLen = static_cast<uint16_t>(cv << 3); uint16_t sGap = static_cast<uint16_t>((nVecC - cv) << 3);
        copy_gm_to_ubuf(UbF32<RsAsymColdUb::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(qRawPtr + (firstV << 8))), 0, static_cast<uint16_t>(nCores), bLen, sGap, 0);
        copy_gm_to_ubuf(UbF32<RsAsymColdUb::W>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(qRawPtr + halfScrBytes + (firstV << 8))), 0, static_cast<uint16_t>(nCores), bLen, sGap, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t p = 1U; p < nCores; ++p) {
            vmin(UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::X>(), UbF32Dyn(RsAsymColdUb::X + p * (cv << 8)), static_cast<uint8_t>(cv), 1, 1, 1, 8, 8, 8);
            vmax(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::W>(), UbF32Dyn(RsAsymColdUb::W + p * (cv << 8)), static_cast<uint8_t>(cv), 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const __ubuf__ float* loP = UbF32<RsAsymColdUb::X>(); const __ubuf__ float* hiP = UbF32<RsAsymColdUb::W>();
        __ubuf__ float* scP = UbF32<RsAsymColdUb::SC_C>(); __ubuf__ int32_t* zpP = UbI32<RsAsymColdUb::ZP_C>();
        for (uint32_t i = 0U; i < (cv << 6); ++i) {
            float sc = 1.0f; int32_t z = 0;
            CalibChannelScalarCold(loP[i] > hiP[i], loP[i], hiP[i], 0ULL, 1U, qmin, qmax, sc, z);
            scP[i] = sc; zpP[i] = z;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(sPtr + (firstV << 6), UbF32<RsAsymColdUb::SC_C>(), 0, 1, bLen, 0, 0);
        copy_ubuf_to_gm(zPtr + (firstV << 6), UbI32<RsAsymColdUb::ZP_C>(), 0, 1, bLen, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 3)); wait_flag_dev(3);
    copy_gm_to_ubuf(UbF32<RsAsymColdUb::W>(), sPtr, 0, 1, rowBlkF32, 0, 0);
    copy_gm_to_ubuf(UbI32<RsAsymColdUb::ZPF>(), zPtr, 0, 1, rowBlkF32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vector_dup(UbF32<RsAsymColdUb::PRE>(), static_cast<float>(PRE_MUL_F32), nVecC8, 1, 1, 8, 0);
    vcmpvs_lt(UbU8<RsAsymColdUb::NMASK>(), UbF32<RsAsymColdUb::W>(), static_cast<float>(TINY_THRESH), nVecC8, 1, 1, 8, 8);
    vmuls(UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::W>(), static_cast<float>(PRE_MUL_F32), nVecC8, 1, 1, 8, 8);
    vconv_s322f32(UbF32<RsAsymColdUb::ZPF>(), UbI32<RsAsymColdUb::ZPF>(), nVecC8, 1, 1, 8, 8);
    SetCmpMaskAddr(RsAsymColdUb::CMP, RsAsymColdUb::NMASK); pipe_barrier(PIPE_V);
    vsel(UbF32<RsAsymColdUb::PRE>(), UbF32<RsAsymColdUb::PRE>(), UbF32<RsAsymColdUb::ONE>(), nVecC8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::W>(), nVecC8, 1, 1, 1, 8, 8, 8, VSEL_TENSOR); pipe_barrier(PIPE_V);
    vdiv(UbF32<RsAsymColdUb::INV>(), UbF32<RsAsymColdUb::ONE>(), UbF32<RsAsymColdUb::X>(), nVecC8, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
}

QUANT_NOINLINE void RowSplitAsymColdRecovery(
    const __gm__ float* xPtr, __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qRawPtr,
    uint64_t rcPacked, uint64_t cfgPacked, uint32_t cid, uint32_t nCores)
{
    uint32_t R = static_cast<uint32_t>(rcPacked & 0xFFFFFFFFULL);
    uint32_t C = static_cast<uint32_t>(rcPacked >> 32);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((cfgPacked >> 8) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((cfgPacked >> 16) & 0xFFULL));
    uint32_t nVecC = C >> 6; uint8_t nVecC8 = static_cast<uint8_t>(nVecC);
    uint16_t rowBlkF32 = static_cast<uint16_t>(C >> 3); uint16_t rowBlkI8 = static_cast<uint16_t>(C >> 5);
    uint64_t halfScrBytes = static_cast<uint64_t>(nCores) * (static_cast<uint64_t>(C) << 2);
    uint32_t baseRows = R / nCores; uint32_t remRows = R - baseRows * nCores;
    uint32_t encStart = cid * baseRows + ((cid < remRows) ? cid : remRows);
    uint32_t encRows = baseRows + ((cid < remRows) ? 1U : 0U);
    uint32_t batchR = 32768U / (C << 2);
    batchR = (batchR > 8U) ? 8U : ((batchR < 1U) ? 1U : batchR);
    QscRsAsymColdPass1(xPtr, qRawPtr, encStart, encRows, C, cid, batchR, nVecC, nVecC8, rowBlkF32, halfScrBytes);
    QscRsAsymColdCalibAndInv(sPtr, zPtr, qRawPtr, nVecC, cid, nCores, qmin, qmax, nVecC8, rowBlkF32, halfScrBytes);
    SetCmpMaskAddr(RsAsymColdUb::CMP, RsAsymColdUb::NMASK);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    bool needClamp = (qmin > -128 || qmax < 127);
    for (uint32_t r0 = 0U; r0 < encRows; r0 += batchR) {
        uint32_t nr = (encRows - r0 < batchR) ? (encRows - r0) : batchR;
        uint32_t nV = nr * nVecC; uint8_t nV8 = static_cast<uint8_t>(nV); uint8_t reps16 = static_cast<uint8_t>((nV + 1U) >> 1);
        copy_gm_to_ubuf(UbF32<RsAsymColdUb::X>(), const_cast<__gm__ float*>(xPtr + static_cast<uint64_t>(encStart + r0) * C), 0, 1, static_cast<uint16_t>(nr * rowBlkF32), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vcmpv_eq(UbU8<RsAsymColdUb::NMASK>(), UbF32<RsAsymColdUb::X>(), UbF32<RsAsymColdUb::X>(), nV8, 1, 1, 1, 8, 8, 8);
        for (uint32_t rr = 0U; rr < nr; ++rr) { vmul(UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), UbF32Dyn(RsAsymColdUb::X + rr * (C << 2)), UbF32<RsAsymColdUb::PRE>(), nVecC8, 1, 1, 1, 8, 8, 8); }
        pipe_barrier(PIPE_V);
        for (uint32_t rr = 0U; rr < nr; ++rr) { vmul(UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), UbF32<RsAsymColdUb::INV>(), nVecC8, 1, 1, 1, 8, 8, 8); }
        pipe_barrier(PIPE_V);
        vconv_f322f32r(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::W>(), nV8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        for (uint32_t rr = 0U; rr < nr; ++rr) { vadd(UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), UbF32Dyn(RsAsymColdUb::W + rr * (C << 2)), UbF32<RsAsymColdUb::ZPF>(), nVecC8, 1, 1, 1, 8, 8, 8); }
        pipe_barrier(PIPE_V);
        if (needClamp) { vmaxs(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::W>(), static_cast<float>(qmin), nV8, 1, 1, 8, 8); pipe_barrier(PIPE_V); vmins(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::W>(), static_cast<float>(qmax), nV8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
        vsel(UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::W>(), UbF32<RsAsymColdUb::ZERO>(), nV8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
        vconv_f322f16o(UbF16<RsAsymColdUb::F16>(), UbF32<RsAsymColdUb::W>(), nV8, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8<RsAsymColdUb::OUT>(), UbF16<RsAsymColdUb::F16>(), reps16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(qRawPtr + static_cast<uint64_t>(encStart + r0) * C, UbI8<RsAsymColdUb::OUT>(), 0, 1, static_cast<uint16_t>(nr * rowBlkI8), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
}

QUANT_NOINLINE void RowSplitSymColdFromUb(uint32_t cid, uint32_t nCores)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(0x2ED00U));
    RowSplitSymColdRecovery(reinterpret_cast<const __gm__ float*>(svU[0]), reinterpret_cast<__gm__ float*>(svU[1]),
                            reinterpret_cast<__gm__ int32_t*>(svU[2]), reinterpret_cast<__gm__ int8_t*>(svU[3]),
                            svU[4], svU[5], cid, nCores);
}

QUANT_NOINLINE void RowSplitAsymColdFromUb(uint32_t cid, uint32_t nCores)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(0x2F400U));
    RowSplitAsymColdRecovery(reinterpret_cast<const __gm__ float*>(svU[0]), reinterpret_cast<__gm__ float*>(svU[1]),
                             reinterpret_cast<__gm__ int32_t*>(svU[2]), reinterpret_cast<__gm__ int8_t*>(svU[3]),
                             svU[4], svU[5], cid, nCores);
}

template <bool IsAsym>
QSC_INLINE void QscRsDrainPrevTile(
    __gm__ float* xPtr, __gm__ int8_t* qRawPtr, __gm__ int8_t* qOutPtr,
    uint32_t pv, uint32_t pR0, uint32_t pNr, uint32_t encStart, uint32_t encRows,
    uint32_t C, uint32_t nVecC, uint32_t rSlot, uint32_t nTiles, uint32_t scratchEndRow,
    bool checkBound, bool loadNext, uint32_t nextStep)
{
    uint32_t pvIn = pv ? 0x08000U : 0x00000U;
    uint32_t pvOut = IsAsym ? (pv ? 0x1A000U : 0x18000U) : (pv ? 0x2A000U : 0x28000U);
    uint32_t pvBm = pv ? 0x2C400U : 0x2C000U;
    uint32_t pvBt = pv ? 0x2C900U : 0x2C800U;
    bool fx = false;
    if (checkBound && __builtin_expect(ReadWordMapR45(pvBm, pvBt, pNr * nVecC, pv ? 3U : 2U) != 0ULL, 0)) {
        uint64_t pack = static_cast<uint64_t>(pv) | (static_cast<uint64_t>(pNr * nVecC) << 4);
        if (IsAsym) { FixBoundaryRowAsymFromUb(pack); } else { FixBoundaryRowSymFromUb(pack); }
        fx = true;
    }
    QscWaitFlag2<PIPE_V, PIPE_MTE3>(pv);
    if (fx) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
    __gm__ int8_t* dstB = (encStart + pR0 < scratchEndRow) ? qRawPtr : qOutPtr;
    copy_ubuf_to_gm(dstB + static_cast<uint64_t>(encStart + pR0) * C, UbI8Dyn(pvOut), 0, 1, static_cast<uint16_t>((pNr * C) >> 5), 0, 0);
    QscSetFlag2<PIPE_MTE3, PIPE_V>(pv);
    QscWaitFlag2<PIPE_V, PIPE_MTE2>(pv);
    if (loadNext) {
        if (fx) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); }
        uint32_t nR0 = ((nTiles - 1U) - nextStep) * rSlot;
        uint32_t nNr = (encRows - nR0 < rSlot) ? (encRows - nR0) : rSlot;
        copy_gm_to_ubuf(UbF32Dyn(pvIn), xPtr + static_cast<uint64_t>(encStart + nR0) * C, 0, 1, static_cast<uint16_t>((nNr * C) >> 3), 0, 0);
        QscSetFlag2<PIPE_MTE2, PIPE_V>(pv);
    }
}

}  // namespace QuantV4
#endif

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

#include "qsc_rowsplit_sym.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct RsAsymUb {
    static constexpr uint32_t SLOT0 = 0x00000U;
    static constexpr uint32_t SLOT1 = 0x08000U;
    static constexpr uint32_t P2_W0 = 0x10000U;
    static constexpr uint32_t P2_W1 = 0x14000U;
    static constexpr uint32_t P2_OUT0 = 0x18000U;
    static constexpr uint32_t P2_OUT1 = 0x1A000U;
    static constexpr uint32_t LO = 0x1C000U;
    static constexpr uint32_t HI = 0x24000U;
    static constexpr uint32_t BM0 = 0x2C000U;
    static constexpr uint32_t BM1 = 0x2C400U;
    static constexpr uint32_t BT0 = 0x2C800U;
    static constexpr uint32_t BT1 = 0x2C900U;
    static constexpr uint32_t T0 = 0x2CA00U;
    static constexpr uint32_t T1 = 0x2CC00U;
    static constexpr uint32_t T2 = 0x2CE00U;
    static constexpr uint32_t T3 = 0x2D000U;
    static constexpr uint32_t M3FFC = 0x2D100U;
    static constexpr uint32_t S15SC = 0x2D200U;
    static constexpr uint32_t S15ZPF = 0x2D400U;
    static constexpr uint32_t S15ZPI = 0x2D600U;
    static constexpr uint32_t S15ERR = 0x2D800U;
    static constexpr uint32_t QMINV = 0x2DA00U;
    static constexpr uint32_t ONE = 0x2DB00U;
    static constexpr uint32_t NEG1 = 0x2DC00U;
    static constexpr uint32_t CMP = 0x2DD00U;
    static constexpr uint32_t CMASK0 = 0x2E000U;
    static constexpr uint32_t CMASK1 = 0x2E400U;
    static constexpr uint32_t CMASK2 = 0x2E800U;
    static constexpr uint32_t SAVED = 0x2F400U;
};

QSC_INLINE void QscRsAsymPass1AccumRows(uint32_t inOff, uint32_t nr, uint32_t C, uint8_t nVecC8, bool& accInit)
{
    for (uint32_t r = 0U; r < nr; ++r) {
        uint32_t ro = inOff + r * (C << 2);
        if (!accInit) {
            vor(UbU16<RsAsymUb::LO>(), UbU16Dyn(ro), UbU16Dyn(ro), nVecC8, 1, 1, 1, 8, 8, 8);
            vor(UbU16<RsAsymUb::HI>(), UbU16Dyn(ro), UbU16Dyn(ro), nVecC8, 1, 1, 1, 8, 8, 8);
            accInit = true;
        } else {
            vmin(UbF32<RsAsymUb::LO>(), UbF32<RsAsymUb::LO>(), UbF32Dyn(ro), nVecC8, 1, 1, 1, 8, 8, 8);
            vmax(UbF32<RsAsymUb::HI>(), UbF32<RsAsymUb::HI>(), UbF32Dyn(ro), nVecC8, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscRsAsymPass1(
    __gm__ float* xPtr, __gm__ int8_t* qRawPtr,
    uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t cid,
    uint8_t nVecC8, float qminF, uint64_t halfScrBytes)
{
    uint32_t rSlot1 = 8192U / C;
    uint32_t nTiles1 = (encRows + rSlot1 - 1U) / rSlot1;
    SetFullMask();
    copy_gm_to_ubuf(UbF32<RsAsymUb::SLOT0>(), xPtr + static_cast<uint64_t>(encStart) * C,
                    0, 1, static_cast<uint16_t>((((encRows < rSlot1) ? encRows : rSlot1) * C) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    vector_dup(UbF32<RsAsymUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymUb::NEG1>(), -1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<RsAsymUb::QMINV>(), qminF, 1, 1, 1, 8, 0);
    bool accInit = false;
    for (uint32_t ti = 0U; ti < nTiles1; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? RsAsymUb::SLOT0 : RsAsymUb::SLOT1;
        uint32_t r0 = ti * rSlot1; uint32_t nr = (encRows - r0 < rSlot1) ? (encRows - r0) : rSlot1;
        if (ti + 1U < nTiles1) {
            uint32_t np = 1U - p;
            uint32_t nrN = (encRows - (r0 + rSlot1) < rSlot1) ? (encRows - (r0 + rSlot1)) : rSlot1;
            QscWaitFlag2<PIPE_V, PIPE_MTE2>(np);
            copy_gm_to_ubuf(UbF32Dyn((np == 0U) ? RsAsymUb::SLOT0 : RsAsymUb::SLOT1),
                            xPtr + static_cast<uint64_t>(encStart + r0 + rSlot1) * C, 0, 1, static_cast<uint16_t>((nrN * C) >> 3), 0, 0);
            QscSetFlag2<PIPE_MTE2, PIPE_V>(np);
        }
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p);
        QscRsAsymPass1AccumRows(inOff, nr, C, nVecC8, accInit);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    uint64_t cidOff = static_cast<uint64_t>(cid) * (static_cast<uint64_t>(C) << 2);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(qRawPtr + cidOff), UbF32<RsAsymUb::LO>(), 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(qRawPtr + halfScrBytes + cidOff), UbF32<RsAsymUb::HI>(), 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 0)); wait_flag_dev(0);
}

QSC_INLINE void QscRsAsymStep15CalibVec(
    uint8_t cv8, float qHiF, float qLoDivF, float qminF, float qmaxF, float tinySpan)
{
    vmins(UbF32<RsAsymUb::SLOT0>(), UbF32<RsAsymUb::SLOT0>(), 0.0f, cv8, 1, 1, 8, 8);
    vmaxs(UbF32<RsAsymUb::SLOT1>(), UbF32<RsAsymUb::SLOT1>(), 0.0f, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::S15ZPF>(), UbF32<RsAsymUb::SLOT1>(), UbF32<RsAsymUb::SLOT0>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::S15ZPF>(), UbF32<RsAsymUb::SLOT1>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::T1>(), UbF32<RsAsymUb::S15ZPF>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 1, 8, 8, 8);
    vadd(UbF32<RsAsymUb::T2>(), UbF32<RsAsymUb::SLOT0>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::T1>(), UbF32<RsAsymUb::SLOT1>(), UbF32<RsAsymUb::T1>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::S15ERR>(), UbF32<RsAsymUb::T1>(), UbF32<RsAsymUb::T2>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vand(UbU16<RsAsymUb::T1>(), UbU16<RsAsymUb::S15ZPF>(), UbU16<RsAsymUb::T3>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::T2>(), UbF32<RsAsymUb::S15ZPF>(), UbF32<RsAsymUb::T1>(), cv8, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<RsAsymUb::S15SC>(), UbF32<RsAsymUb::T1>(), qHiF, cv8, 1, 1, 8, 8);
    vmuls(UbF32<RsAsymUb::S15ERR>(), UbF32<RsAsymUb::S15ERR>(), qHiF + qLoDivF, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmuls(UbF32<RsAsymUb::T1>(), UbF32<RsAsymUb::T2>(), qHiF, cv8, 1, 1, 8, 8);
    vmuls(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::S15ZPF>(), qLoDivF, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadd(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::S15ERR>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(UbF32<RsAsymUb::T2>(), UbF32<RsAsymUb::T1>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(UbF32<RsAsymUb::S15SC>(), UbF32<RsAsymUb::S15SC>(), UbF32<RsAsymUb::T2>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vdiv(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::SLOT0>(), UbF32<RsAsymUb::S15SC>(), cv8, 1, 1, 1, 8, 8, 8);
    vcmpvs_gt(UbU8<RsAsymUb::CMASK0>(), UbF32<RsAsymUb::S15ZPF>(), tinySpan, cv8, 1, 1, 8, 8);
    vcmpvs_lt(UbU8<RsAsymUb::CMASK1>(), UbF32<RsAsymUb::S15ZPF>(), 1.0e35f, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::QMINV>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
    vmaxs(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::T0>(), qminF, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmins(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::T0>(), qmaxF, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f32r(UbF32<RsAsymUb::S15ZPF>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 8, 8);
    vconv_f322s32r(UbI32<RsAsymUb::S15ZPI>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vsub(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::S15ZPF>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vabs(UbF32<RsAsymUb::T0>(), UbF32<RsAsymUb::T0>(), cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_lt(UbU8<RsAsymUb::CMASK2>(), UbF32<RsAsymUb::T0>(), 0.4999f, cv8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vand(UbU16<RsAsymUb::CMASK0>(), UbU16<RsAsymUb::CMASK0>(), UbU16<RsAsymUb::CMASK1>(), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vand(UbU16<RsAsymUb::CMASK0>(), UbU16<RsAsymUb::CMASK0>(), UbU16<RsAsymUb::CMASK2>(), 1, 1, 1, 1, 8, 8, 8);
    SetCmpMaskAddr(RsAsymUb::CMP, RsAsymUb::CMASK0); pipe_barrier(PIPE_V);
    vsel(UbF32<RsAsymUb::S15SC>(), UbF32<RsAsymUb::S15SC>(), UbF32<RsAsymUb::NEG1>(), cv8, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
}

QSC_INLINE bool QscRsAsymStep15LoadAndCheckInv(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, uint32_t C, uint32_t nVecC, uint8_t nVecC8)
{
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf(UbF32<RsAsymUb::SLOT0>(), sPtr, 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    copy_gm_to_ubuf(UbI32<RsAsymUb::HI>(), zPtr, 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vcmpvs_gt(UbU8<RsAsymUb::CMASK0>(), UbF32<RsAsymUb::SLOT0>(), 0.0f, nVecC8, 1, 1, 8, 8);
    vdiv(UbF32<RsAsymUb::LO>(), UbF32<RsAsymUb::ONE>(), UbF32<RsAsymUb::SLOT0>(), nVecC8, 1, 1, 1, 8, 0, 8);
    vconv_s322f32(UbF32<RsAsymUb::HI>(), UbI32<RsAsymUb::HI>(), nVecC8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* cm = UbU64<RsAsymUb::CMASK0>();
    uint64_t allOk = ~0ULL;
    for (uint32_t i = 0U; i < nVecC; ++i) { allOk &= cm[i]; }
    if (__builtin_expect(allOk != ~0ULL, 0)) { return false; }
    for (uint32_t vc = 0U; vc < nVecC; vc += 2U) {
        uint8_t ch = static_cast<uint8_t>((nVecC - vc < 2U) ? (nVecC - vc) : 2U);
        vector_dup(UbU32<RsAsymUb::T3>(), 0xFFFFF000U, ch, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        RefineInvDekker(RsAsymUb::LO + (vc << 8), RsAsymUb::SLOT0 + (vc << 8), RsAsymUb::ONE,
                        RsAsymUb::T0, RsAsymUb::T1, RsAsymUb::T2, RsAsymUb::T3, RsAsymUb::S15SC, ch);
        pipe_barrier(PIPE_V);
    }
    return true;
}

QSC_INLINE bool QscRsAsymStep15(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qRawPtr,
    uint32_t C, uint32_t nVecC, uint8_t nVecC8, uint32_t cid, uint32_t nCores,
    int32_t qmin, int32_t qmax, float qminF, float qmaxF, float qHiF, float qLoDivF, uint64_t halfScrBytes)
{
    uint32_t baseV = nVecC / nCores; uint32_t remV = nVecC - baseV * nCores;
    uint32_t vStart = cid * baseV + ((cid < remV) ? cid : remV);
    uint32_t vCount = baseV + ((cid < remV) ? 1U : 0U);
    float tinySpan = static_cast<float>(TINY_THRESH) * static_cast<float>(qmax - qmin);
    for (uint32_t sv = 0U; sv < vCount; sv += 2U) {
        uint32_t cv = (vCount - sv < 2U) ? (vCount - sv) : 2U;
        uint32_t firstV = vStart + sv; uint8_t cv8 = static_cast<uint8_t>(cv);
        uint16_t bLen = static_cast<uint16_t>(cv << 3); uint16_t sGap = static_cast<uint16_t>((nVecC - cv) << 3);
        copy_gm_to_ubuf(UbF32<RsAsymUb::SLOT0>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(qRawPtr + (firstV << 8))), 0, static_cast<uint16_t>(nCores), bLen, sGap, 0);
        copy_gm_to_ubuf(UbF32<RsAsymUb::SLOT1>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(qRawPtr + halfScrBytes + (firstV << 8))), 0, static_cast<uint16_t>(nCores), bLen, sGap, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vector_dup(UbU32<RsAsymUb::T3>(), 0xFFFFF000U, cv8, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t cur = nCores; cur > 1U;) {
            uint32_t h = cur >> 1; uint32_t st = cur - h;
            vmin(UbF32<RsAsymUb::SLOT0>(), UbF32<RsAsymUb::SLOT0>(), UbF32Dyn(RsAsymUb::SLOT0 + st * (cv << 8)), static_cast<uint8_t>(h * cv), 1, 1, 1, 8, 8, 8);
            vmax(UbF32<RsAsymUb::SLOT1>(), UbF32<RsAsymUb::SLOT1>(), UbF32Dyn(RsAsymUb::SLOT1 + st * (cv << 8)), static_cast<uint8_t>(h * cv), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V); cur = st;
        }
        QscRsAsymStep15CalibVec(cv8, qHiF, qLoDivF, qminF, qmaxF, tinySpan);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(sPtr + (firstV << 6), UbF32<RsAsymUb::S15SC>(), 0, 1, bLen, 0, 0);
        copy_ubuf_to_gm(zPtr + (firstV << 6), UbI32<RsAsymUb::S15ZPI>(), 0, 1, bLen, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 1)); wait_flag_dev(1);
    return QscRsAsymStep15LoadAndCheckInv(sPtr, zPtr, C, nVecC, nVecC8);
}

QSC_INLINE void QscRsAsymPass2EncodeTile(
    uint32_t inOff, uint32_t outOff, uint32_t bmO, uint32_t btO, uint32_t p,
    uint32_t nr, uint32_t C, uint32_t nVecC, uint8_t nVecC8, float qminF, float qmaxF, bool needClamp)
{
    if (C <= 4096U) {
        uint32_t totV = nr * nVecC;
        uint8_t reps = static_cast<uint8_t>(totV); uint8_t reps16 = static_cast<uint8_t>((totV + 1U) >> 1);
        for (uint32_t r = 0U; r < nr; ++r) { vmul(UbF32Dyn(RsAsymUb::P2_W0 + r * (C << 2)), UbF32Dyn(inOff + r * (C << 2)), UbF32<RsAsymUb::LO>(), nVecC8, 1, 1, 1, 8, 8, 8); }
        pipe_barrier(PIPE_V);
        vadds(UbF32<RsAsymUb::P2_W1>(), UbF32<RsAsymUb::P2_W0>(), 768.50006103515625f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vand(UbU16<RsAsymUb::P2_W1>(), UbU16<RsAsymUb::P2_W1>(), UbU16<RsAsymUb::M3FFC>(), reps, 1, 1, 1, 8, 8, 0);
        for (uint32_t r = 0U; r < nr; ++r) { vadd(UbF32Dyn(RsAsymUb::P2_W0 + r * (C << 2)), UbF32Dyn(RsAsymUb::P2_W0 + r * (C << 2)), UbF32<RsAsymUb::HI>(), nVecC8, 1, 1, 1, 8, 8, 8); }
        pipe_barrier(PIPE_V);
        vcmpvs_eq(UbU8Dyn(bmO), UbI32<RsAsymUb::P2_W1>(), 0, reps, 1, 1, 8, 8);
        if (__builtin_expect(needClamp, 0)) { vmaxs(UbF32<RsAsymUb::P2_W0>(), UbF32<RsAsymUb::P2_W0>(), qminF, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V); vmins(UbF32<RsAsymUb::P2_W0>(), UbF32<RsAsymUb::P2_W0>(), qmaxF, reps, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V);
        vconv_f322f16o(UbF16<RsAsymUb::P2_W1>(), UbF32<RsAsymUb::P2_W0>(), reps, 1, 1, 4, 8);
        vcmpvs_eq(UbU8Dyn(btO), UbI32Dyn(bmO), 0, static_cast<uint8_t>((totV + 31U) >> 5), 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8Dyn(outOff), UbF16<RsAsymUb::P2_W1>(), reps16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    } else {
        for (uint32_t half = 0U; half < 2U; ++half) {
            uint32_t vOffB = half << 14;
            vmul(UbF32<RsAsymUb::P2_W0>(), UbF32Dyn(inOff + vOffB), UbF32Dyn(RsAsymUb::LO + vOffB), 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadds(UbF32<RsAsymUb::P2_W1>(), UbF32<RsAsymUb::P2_W0>(), 768.50006103515625f, 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vand(UbU16<RsAsymUb::P2_W1>(), UbU16<RsAsymUb::P2_W1>(), UbU16<RsAsymUb::M3FFC>(), 64, 1, 1, 1, 8, 8, 0);
            vadd(UbF32<RsAsymUb::P2_W0>(), UbF32<RsAsymUb::P2_W0>(), UbF32Dyn(RsAsymUb::HI + vOffB), 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vcmpvs_eq(UbU8Dyn(bmO + (half << 9)), UbI32<RsAsymUb::P2_W1>(), 0, 64, 1, 1, 8, 8);
            if (__builtin_expect(needClamp, 0)) { vmaxs(UbF32<RsAsymUb::P2_W0>(), UbF32<RsAsymUb::P2_W0>(), qminF, 64, 1, 1, 8, 8); pipe_barrier(PIPE_V); vmins(UbF32<RsAsymUb::P2_W0>(), UbF32<RsAsymUb::P2_W0>(), qmaxF, 64, 1, 1, 8, 8); }
            pipe_barrier(PIPE_V);
            vconv_f322f16o(UbF16<RsAsymUb::P2_W1>(), UbF32<RsAsymUb::P2_W0>(), 64, 1, 1, 4, 8); pipe_barrier(PIPE_V);
            vconv_f162s8r(UbI8Dyn(outOff + (half << 12)), UbF16<RsAsymUb::P2_W1>(), 32, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        }
        vcmpvs_eq(UbU8Dyn(btO), UbI32Dyn(bmO), 0, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    }
    if (p == 0U) { set_flag(PIPE_V, PIPE_S, EVENT_ID2); set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
    else { set_flag(PIPE_V, PIPE_S, EVENT_ID3); set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
}

QSC_INLINE void QscRsAsymPass2(
    __gm__ float* xPtr, __gm__ int8_t* qRawPtr, __gm__ int8_t* qOutPtr,
    uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t nVecC, uint8_t nVecC8,
    uint32_t scratchEndRow, float qminF, float qmaxF, bool needClamp)
{
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    uint32_t rSlot2 = (C <= 4096U) ? (4096U / C) : 1U;
    uint32_t nTiles2 = (encRows + rSlot2 - 1U) / rSlot2;
    for (uint32_t s = 0U; s < ((nTiles2 < 2U) ? nTiles2 : 2U); ++s) {
        uint32_t r0 = ((nTiles2 - 1U) - s) * rSlot2; uint32_t nr = (encRows - r0 < rSlot2) ? (encRows - r0) : rSlot2;
        copy_gm_to_ubuf(UbF32Dyn(RsAsymUb::SLOT0 + (s << 15)), xPtr + static_cast<uint64_t>(encStart + r0) * C, 0, 1, static_cast<uint16_t>((nr * C) >> 3), 0, 0);
        if (s == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    vector_dup(UbU32<RsAsymUb::M3FFC>(), 0x00003FFCU, 1, 1, 1, 8, 0);
    uint32_t pR0 = 0U; uint32_t pNr = 0U;
    for (uint32_t step = 0U; step < nTiles2; ++step) {
        uint32_t p = step & 1U;
        uint32_t r0 = ((nTiles2 - 1U) - step) * rSlot2; uint32_t nr = (encRows - r0 < rSlot2) ? (encRows - r0) : rSlot2;
        if (p == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
        else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        QscRsAsymPass2EncodeTile(p ? RsAsymUb::SLOT1 : RsAsymUb::SLOT0, p ? RsAsymUb::P2_OUT1 : RsAsymUb::P2_OUT0,
                                 p ? RsAsymUb::BM1 : RsAsymUb::BM0, p ? RsAsymUb::BT1 : RsAsymUb::BT0,
                                 p, nr, C, nVecC, nVecC8, qminF, qmaxF, needClamp);
        if (step >= 1U) {
            QscRsDrainPrevTile<true>(xPtr, qRawPtr, qOutPtr, 1U - p, pR0, pNr, encStart, encRows,
                                     C, nVecC, rSlot2, nTiles2, scratchEndRow, true, step + 1U < nTiles2, step + 1U);
        }
        pR0 = r0; pNr = nr;
    }
    if (nTiles2 > 0U) {
        QscRsDrainPrevTile<true>(xPtr, qRawPtr, qOutPtr, (nTiles2 - 1U) & 1U, pR0, pNr, encStart, encRows,
                                 C, nVecC, rSlot2, nTiles2, scratchEndRow, true, false, 0U);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

QSC_INLINE void QuantRowSplitAsymBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t cfgPacked, float qHiF, float qLoDivF)
{
    AscendC::ICachePreLoad(2);
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(RsAsymUb::SAVED));
    svU[0] = reinterpret_cast<uint64_t>(xGm); svU[1] = reinterpret_cast<uint64_t>(sGm);
    svU[2] = reinterpret_cast<uint64_t>(zGm); svU[3] = reinterpret_cast<uint64_t>(qGm);
    svU[4] = rcPacked; svU[5] = cfgPacked;
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t nCores = static_cast<uint32_t>(get_block_num());
    const uint32_t safeCores = (nCores > 0U) ? nCores : 1U;
    uint32_t R = static_cast<uint32_t>(rcPacked & 0xFFFFFFFFULL);
    uint32_t C = static_cast<uint32_t>(rcPacked >> 32);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((cfgPacked >> 8) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((cfgPacked >> 16) & 0xFFULL));
    uint32_t cMode = static_cast<uint32_t>((cfgPacked >> 24) & 0xFFULL);
    float qminF = static_cast<float>(qmin); float qmaxF = static_cast<float>(qmax);
    uint32_t baseRows = R / safeCores; uint32_t remRows = R - baseRows * safeCores;
    uint32_t encStart = cid * baseRows + ((cid < remRows) ? cid : remRows);
    uint32_t encRows = baseRows + ((cid < remRows) ? 1U : 0U);
    uint32_t nVecC = C >> 6; uint8_t nVecC8 = static_cast<uint8_t>(nVecC);
    uint64_t halfScrBytes = static_cast<uint64_t>(nCores) * (static_cast<uint64_t>(C) << 2);
    __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qRawPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    __gm__ int8_t* qOutPtr = (cMode >= 1U)
        ? AscendC::L2CacheAlter<int8_t, AscendC::CacheRwMode::WRITE>(qRawPtr, AscendC::CacheMode::CACHE_MODE_DISABLE) : qRawPtr;
    QscRsAsymPass1(xPtr, qRawPtr, encStart, encRows, C, cid, nVecC8, qminF, halfScrBytes);
    if (__builtin_expect(!QscRsAsymStep15(sPtr, zPtr, qRawPtr, C, nVecC, nVecC8, cid, nCores, qmin, qmax, qminF, qmaxF, qHiF, qLoDivF, halfScrBytes), 0)) {
        RowSplitAsymColdFromUb(cid, nCores);
        return;
    }
    QscRsAsymPass2(xPtr, qRawPtr, qOutPtr, encStart, encRows, C, nVecC, nVecC8, nCores << 3, qminF, qmaxF, (qmin > -128) || (qmax < 127));
}

}  // namespace QuantV4
#endif

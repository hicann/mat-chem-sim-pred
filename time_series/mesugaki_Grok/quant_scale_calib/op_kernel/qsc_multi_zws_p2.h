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

#include "qsc_multi_zws_p1.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

template <uint32_t StripW>
QSC_INLINE void QscZwsStep15SyncGather(const ZwsCtx& ctx)
{
    using L = ZwsLayout<StripW>;
    vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(L::P1_ACC + 4096U), 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    if (StripW == 256U) {
        vmax(UbF32<L::P1_ACC>(), UbF32<L::P1_ACC>(), UbF32Dyn(L::P1_ACC + 2048U), 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmax(UbF32<L::CHMAX>(), UbF32<L::P1_ACC>(), UbF32Dyn(L::P1_ACC + 1024U), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    } else {
        vmax(UbF32<L::CHMAX>(), UbF32<L::P1_ACC>(), UbF32Dyn(L::P1_ACC + 2048U), 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(ctx.qRawPtr + (static_cast<uint64_t>(ctx.cid) << L::ROW_B_SHIFT)),
                    UbF32<L::CHMAX>(), 0, 1, L::BURST_F32, 0, 0);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 0));
    wait_flag_dev(0);
    if (StripW == 256U) {
        copy_gm_to_ubuf(UbF32<L::P1_ACC>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(ctx.qRawPtr + static_cast<uint64_t>(ctx.g * ctx.S) * 1024ULL)),
                        0, 1, static_cast<uint16_t>(ctx.S << 5), 0, 0);
        ffts_cross_core_sync(PIPE_MTE2, AscendC::GetffstMsg(0x0, 1));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vor(UbU16<L::CHMAX>(), UbU16<L::P1_ACC>(), UbU16<L::P1_ACC>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        for (uint32_t si = 1U; si < ctx.S; ++si) {
            vmax(UbF32<L::CHMAX>(), UbF32<L::CHMAX>(), UbF32Dyn(L::P1_ACC + (si << 10)), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
        return;
    }
    for (uint32_t sOff = 0U; sOff < ctx.S; sOff += 8U) {
        uint32_t cnt = (ctx.S - sOff < 8U) ? (ctx.S - sOff) : 8U;
        if (sOff > 0U) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
        copy_gm_to_ubuf(UbF32<L::P1_ACC>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(ctx.qRawPtr + static_cast<uint64_t>(ctx.g * ctx.S + sOff) * 2048ULL)),
                        0, 1, static_cast<uint16_t>(cnt << 6), 0, 0);
        if (sOff + cnt >= ctx.S) { ffts_cross_core_sync(PIPE_MTE2, AscendC::GetffstMsg(0x0, 1)); }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        uint32_t siStart = 0U;
        if (sOff == 0U) { vor(UbU16<L::CHMAX>(), UbU16<L::P1_ACC>(), UbU16<L::P1_ACC>(), 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); siStart = 1U; }
        for (uint32_t si = siStart; si < cnt; ++si) {
            vmax(UbF32<L::CHMAX>(), UbF32<L::CHMAX>(), UbF32Dyn(L::P1_ACC + (si << 11)), 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
    }
}

QSC_INLINE void QscZwsStep15Calib256(const ZwsCtx& ctx, float qHiF, float qLoDivF)
{
    using L = ZwsLayout<256U>;
    vmin(UbF32<L::MM>(), UbF32<L::CHMAX>(), UbF32Dyn(L::CHMAX + 512U), 2, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(L::MM + 512U), UbF32<L::CHMAX>(), UbF32Dyn(L::CHMAX + 512U), 2, 1, 1, 1, 8, 8, 8);
    ExactDivSym4B(L::SCALE, L::CHMAX, L::T0, L::T1, L::T2, L::T3, 4U, qHiF, qLoDivF);
    if (ctx.mode == 3U) {
        vector_dup(UbU32<L::T3>(), 0x7F800000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vmin(UbF32<L::MM>(), UbF32<L::MM>(), UbF32Dyn(L::MM + 256U), 1, 1, 1, 1, 8, 8, 8);
        vmax(UbF32Dyn(L::MM + 512U), UbF32Dyn(L::MM + 512U), UbF32Dyn(L::MM + 768U), 1, 1, 1, 1, 8, 8, 8);
        vand(UbU16<L::T1>(), UbU16<L::SCALE>(), UbU16<L::T3>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vmuls(UbF32<L::T2>(), UbF32<L::T1>(), static_cast<float>(ctx.qmaxF), 4, 1, 1, 8, 8);
        vmuls(UbF32<L::SCALE>(), UbF32<L::T1>(), 2.0f, 4, 1, 1, 8, 8);
        SetCmpMaskAddr(L::CMP, L::CMASK + 64U); pipe_barrier(PIPE_V);
        vcmpv_lt(UbU8Dyn(L::CMASK + 64U), UbF32<L::T2>(), UbF32<L::CHMAX>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vsel(UbF32<L::SCALE>(), UbF32<L::SCALE>(), UbF32<L::T1>(), 4, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        vector_dup(UbU32<L::T3>(), 0x7F000000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vcmpvs_gt(UbU8<L::CMASK>(), UbF32<L::MM>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
        vcmpvs_lt(UbU8<L::SNEG>(), UbF32Dyn(L::MM + 512U), 1.0e35f, 1, 1, 1, 8, 8);
        vsub(UbI32<L::INV>(), UbI32<L::T3>(), UbI32<L::SCALE>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vand(UbU16<L::CMASK>(), UbU16<L::CMASK>(), UbU16<L::SNEG>(), 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        if (ctx.s == 0U) { CopyUbToGmContigB32(ctx.sPtr + ctx.firstC, L::SCALE, 256U); }
        else if (ctx.s == 1U) { CopyUbToGmContigB32(ctx.zPtr + ctx.firstC, L::ZPI, 256U); }
        return;
    }
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    if (ctx.s == 0U) { CopyUbToGmContigB32(ctx.sPtr + ctx.firstC, L::SCALE, 256U); }
    else if (ctx.s == 1U) { CopyUbToGmContigB32(ctx.zPtr + ctx.firstC, L::ZPI, 256U); }
    vmin(UbF32<L::MM>(), UbF32<L::MM>(), UbF32Dyn(L::MM + 256U), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(L::MM + 512U), UbF32Dyn(L::MM + 512U), UbF32Dyn(L::MM + 768U), 1, 1, 1, 1, 8, 8, 8);
    vdiv(UbF32<L::INV>(), UbF32<L::ONE>(), UbF32<L::SCALE>(), 4, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8<L::CMASK>(), UbF32<L::MM>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8<L::SNEG>(), UbF32Dyn(L::MM + 512U), 1.0e35f, 1, 1, 1, 8, 8);
    RefineInvDekker(L::INV, L::SCALE, L::ONE, L::T0, L::T1, L::T2, L::T3, L::PRE, 4U); pipe_barrier(PIPE_V);
    vand(UbU16<L::CMASK>(), UbU16<L::CMASK>(), UbU16<L::SNEG>(), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

QSC_INLINE void QscZwsStep15Calib512(const ZwsCtx& ctx, float qHiF, float qLoDivF)
{
    using L = ZwsLayout<512U>;
    vmin(UbF32<L::MM>(), UbF32<L::CHMAX>(), UbF32Dyn(L::CHMAX + 1024U), 4, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(L::MM + 1024U), UbF32<L::CHMAX>(), UbF32Dyn(L::CHMAX + 1024U), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmin(UbF32<L::MM>(), UbF32<L::MM>(), UbF32Dyn(L::MM + 512U), 2, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(L::MM + 1024U), UbF32Dyn(L::MM + 1024U), UbF32Dyn(L::MM + 1536U), 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmin(UbF32<L::MM>(), UbF32<L::MM>(), UbF32Dyn(L::MM + 256U), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32Dyn(L::MM + 1024U), UbF32Dyn(L::MM + 1024U), UbF32Dyn(L::MM + 1280U), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_gt(UbU8<L::CMASK>(), UbF32<L::MM>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8<L::SNEG>(), UbF32Dyn(L::MM + 1024U), 1.0e35f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vand(UbU16<L::CMASK>(), UbU16<L::CMASK>(), UbU16<L::SNEG>(), 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    ExactDivSym4B(L::SCALE, L::CHMAX, L::T0, L::T1, L::T2, L::T3, 4U, qHiF, qLoDivF);
    ExactDivSym4B(L::SCALE + 1024U, L::CHMAX + 1024U, L::T0, L::T1, L::T2, L::T3, 4U, qHiF, qLoDivF);
    if (ctx.mode == 3U) {
        vector_dup(UbU32<L::T3>(), 0x7F800000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        for (uint32_t h = 0U; h < 2U; ++h) {
            uint32_t o = h << 10;
            vand(UbU16<L::T1>(), UbU16Dyn(L::SCALE + o), UbU16<L::T3>(), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmuls(UbF32<L::T2>(), UbF32<L::T1>(), static_cast<float>(ctx.qmaxF), 4, 1, 1, 8, 8);
            vmuls(UbF32Dyn(L::SCALE + o), UbF32<L::T1>(), 2.0f, 4, 1, 1, 8, 8);
            SetCmpMaskAddr(L::CMP, L::CMASK + 64U); pipe_barrier(PIPE_V);
            vcmpv_lt(UbU8Dyn(L::CMASK + 64U), UbF32<L::T2>(), UbF32Dyn(L::CHMAX + o), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vsel(UbF32Dyn(L::SCALE + o), UbF32Dyn(L::SCALE + o), UbF32<L::T1>(), 4, 1, 1, 1, 8, 8, 8, VSEL_TENSOR); pipe_barrier(PIPE_V);
        }
        vector_dup(UbU32<L::T3>(), 0x7F000000U, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vsub(UbI32<L::INV>(), UbI32<L::T3>(), UbI32<L::SCALE>(), 4, 1, 1, 1, 8, 8, 8);
        vsub(UbI32Dyn(L::INV + 1024U), UbI32<L::T3>(), UbI32Dyn(L::SCALE + 1024U), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        if (ctx.s == 0U) { CopyUbToGmContigB32(ctx.sPtr + ctx.firstC, L::SCALE, 512U); }
        else if (ctx.s == 1U) { CopyUbToGmContigB32(ctx.zPtr + ctx.firstC, L::ZPI, 512U); }
        return;
    }
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    if (ctx.s == 0U) { CopyUbToGmContigB32(ctx.sPtr + ctx.firstC, L::SCALE, 512U); }
    else if (ctx.s == 1U) { CopyUbToGmContigB32(ctx.zPtr + ctx.firstC, L::ZPI, 512U); }
    vdiv(UbF32<L::INV>(), UbF32<L::ONE>(), UbF32<L::SCALE>(), 8, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
    RefineInvDekker(L::INV, L::SCALE, L::ONE, L::T0, L::T1, L::T2, L::T3, L::PRE, 4U); pipe_barrier(PIPE_V);
    RefineInvDekker(L::INV + 1024U, L::SCALE + 1024U, L::ONE, L::T0, L::T1, L::T2, L::T3, L::PRE, 4U); pipe_barrier(PIPE_V);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsDrainCache4(const ZwsCtx& ctx, bool needClamp, bool checkBound, bool& waitedDev1)
{
    using L = ZwsLayout<StripW>;
    if (ctx.cacheTiles != 5U) { return; }
    uint32_t r04 = (ctx.cachedBaseTile + 4U) * L::R2_TILE;
    uint32_t nr4 = ctx.encRows - r04;
    if (ctx.encStart + r04 < ctx.scratchEndRow && !waitedDev1) { wait_flag_dev(1); waitedDev1 = true; }
    __gm__ int8_t* dst4 = (ctx.encStart + r04 < ctx.scratchEndRow) ? ctx.qRawPtr : ctx.qOutPtr;
    for (uint32_t qr = 0U; qr < nr4; qr += L::Q_STEP) {
        uint32_t qNr = (nr4 - qr < L::Q_STEP) ? (nr4 - qr) : L::Q_STEP;
        uint32_t qIn = L::SLOT4 + (qr << L::ROW_B_SHIFT);
        EncodeStripSymMagicAsync<StripW>(qIn, 0x28200U, 0x2A300U, 0x29200U, L::INV, L::ZERO, L::BM2, L::BT2, qNr, ctx.qminF, ctx.qmaxF, checkBound, needClamp, 2U);
        bool fx = false;
        if (checkBound && __builtin_expect(ReadWordMapR45(L::BM2, L::BT2, qNr << L::V_SHIFT, 2U) != 0ULL, 0)) {
            FixBoundary256FromUb(static_cast<uint64_t>(qIn >> 8) | (static_cast<uint64_t>(0x29200U >> 8) << 14) | L::BIT29 | (static_cast<uint64_t>(qNr << L::V_SHIFT) << 32));
            fx = true;
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        if (fx) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
        copy_ubuf_to_gm(dst4 + static_cast<uint64_t>(ctx.encStart + r04 + qr) * ctx.C + ctx.firstC, UbI8<0x29200U>(), 0, static_cast<uint16_t>(qNr), L::BURST_I8, 0, ctx.dstGap);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
}

template <uint32_t StripW>
QSC_INLINE void QscZwsDrainCache3(const ZwsCtx& ctx, bool needClamp, bool checkBound, bool& waitedDev1)
{
    using L = ZwsLayout<StripW>;
    if (ctx.cacheTiles < 4U) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); return; }
    uint32_t r03 = (ctx.cachedBaseTile + 3U) * L::R2_TILE;
    uint32_t nr3 = (ctx.encRows - r03 < L::R2_TILE) ? (ctx.encRows - r03) : L::R2_TILE;
    if (ctx.encStart + r03 < ctx.scratchEndRow && !waitedDev1) { wait_flag_dev(1); waitedDev1 = true; }
    __gm__ int8_t* dst3 = (ctx.encStart + r03 < ctx.scratchEndRow) ? ctx.qRawPtr : ctx.qOutPtr;
    uint32_t hNr0 = (nr3 < L::H_SPLIT) ? nr3 : L::H_SPLIT;
    EncodeStripSymMagicAsync<StripW>(L::SLOT0 + (3U << 15), 0x20000U, 0x24100U, L::P2_OUT0, L::INV, L::ZERO, L::BM2, L::BT2, hNr0, ctx.qminF, ctx.qmaxF, checkBound, needClamp, 2U);
    bool fx0 = false;
    if (checkBound && __builtin_expect(ReadWordMapR45(L::BM2, L::BT2, hNr0 << L::V_SHIFT, 2U) != 0ULL, 0)) {
        FixBoundary256FromUb(static_cast<uint64_t>((L::SLOT0 + (3U << 15)) >> 8) | (static_cast<uint64_t>(L::P2_OUT0 >> 8) << 14) | L::BIT29 | (static_cast<uint64_t>(hNr0 << L::V_SHIFT) << 32));
        fx0 = true;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (fx0) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
    copy_ubuf_to_gm(dst3 + static_cast<uint64_t>(ctx.encStart + r03) * ctx.C + ctx.firstC, UbI8<L::P2_OUT0>(), 0, static_cast<uint16_t>(hNr0), L::BURST_I8, 0, ctx.dstGap);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (nr3 > L::H_SPLIT) {
        uint32_t hNr1 = nr3 - L::H_SPLIT;
        EncodeStripSymMagicAsync<StripW>(L::SLOT0 + (3U << 15) + 16384U, 0x20000U, 0x24100U, L::P2_OUT1, L::INV, L::ZERO, L::BM2_1, L::BT2_1, hNr1, ctx.qminF, ctx.qmaxF, checkBound, needClamp, 3U);
        bool fx1 = false;
        if (checkBound && __builtin_expect(ReadWordMapR45(L::BM2_1, L::BT2_1, hNr1 << L::V_SHIFT, 3U) != 0ULL, 0)) {
            FixBoundary256FromUb(static_cast<uint64_t>((L::SLOT0 + (3U << 15) + 16384U) >> 8) | (static_cast<uint64_t>(L::P2_OUT1 >> 8) << 14) | (1ULL << 28) | L::BIT29 | (static_cast<uint64_t>(hNr1 << L::V_SHIFT) << 32));
            fx1 = true;
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        if (fx1) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
        copy_ubuf_to_gm(dst3 + static_cast<uint64_t>(ctx.encStart + r03 + L::H_SPLIT) * ctx.C + ctx.firstC, UbI8<L::P2_OUT1>(), 0, static_cast<uint16_t>(hNr1), L::BURST_I8, 0, ctx.dstGap);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsRingDrainPrev(
    const ZwsCtx& ctx, uint32_t pv, uint32_t prevS, uint32_t pR0, uint32_t pNr,
    bool checkBound, bool& waitedDev1, bool loadNext, uint32_t nxtTi)
{
    using L = ZwsLayout<StripW>;
    uint32_t pvIn = L::SLOT0 + (prevS << 15);
    uint32_t pvOut = pv ? L::P2_OUT1 : L::P2_OUT0;
    uint32_t pvBm = pv ? L::BM2_1 : L::BM2;
    uint32_t pvBt = pv ? L::BT2_1 : L::BT2;
    bool fx = false;
    if (checkBound && __builtin_expect(ReadWordMapR45(pvBm, pvBt, pNr << L::V_SHIFT, pv ? 3U : 2U) != 0ULL, 0)) {
        FixBoundary256FromUb(static_cast<uint64_t>(pvIn >> 8) | (static_cast<uint64_t>(pvOut >> 8) << 14) |
                             (static_cast<uint64_t>(pv) << 28) | L::BIT29 | (static_cast<uint64_t>(pNr << L::V_SHIFT) << 32));
        fx = true;
    }
    if (ctx.encStart + pR0 < ctx.scratchEndRow && !waitedDev1) { wait_flag_dev(1); waitedDev1 = true; }
    QscWaitFlag2<PIPE_V, PIPE_MTE3>(pv);
    if (fx) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); }
    __gm__ int8_t* dstB = (ctx.encStart + pR0 < ctx.scratchEndRow) ? ctx.qRawPtr : ctx.qOutPtr;
    copy_ubuf_to_gm(dstB + static_cast<uint64_t>(ctx.encStart + pR0) * ctx.C + ctx.firstC, UbI8Dyn(pvOut), 0, static_cast<uint16_t>(pNr), L::BURST_I8, 0, ctx.dstGap);
    QscSetFlag2<PIPE_MTE3, PIPE_V>(pv);
    QscWaitFlag3<PIPE_V, PIPE_MTE2>(prevS);
    if (loadNext) {
        if (fx) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4); }
        uint32_t nxtR0 = nxtTi * L::R2_TILE;
        uint32_t nxtNr = (ctx.encRows - nxtR0 < L::R2_TILE) ? (ctx.encRows - nxtR0) : L::R2_TILE;
        copy_gm_to_ubuf(UbF32Dyn(pvIn), const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + nxtR0) * ctx.C + ctx.firstC),
                        0, static_cast<uint16_t>(nxtNr), L::BURST_F32, ctx.srcGap, 0);
        QscSetFlag3<PIPE_MTE2, PIPE_V>(prevS);
    }
}

template <uint32_t StripW>
QSC_INLINE void QscZwsMainRingPreload(const ZwsCtx& ctx, uint32_t ringCached, uint32_t mainSteps, uint32_t nUncachedTiles)
{
    using L = ZwsLayout<StripW>;
    for (uint32_t k = ringCached; k < 3U && k < mainSteps; ++k) {
        uint32_t ti = (nUncachedTiles - 1U) - (k - ringCached);
        uint32_t r0 = ti * L::R2_TILE; uint32_t nr = (ctx.encRows - r0 < L::R2_TILE) ? (ctx.encRows - r0) : L::R2_TILE;
        copy_gm_to_ubuf(UbF32Dyn(L::SLOT0 + (k << 15)), const_cast<__gm__ float*>(ctx.xPtr + static_cast<uint64_t>(ctx.encStart + r0) * ctx.C + ctx.firstC),
                        0, static_cast<uint16_t>(nr), L::BURST_F32, ctx.srcGap, 0);
        QscSetFlag3<PIPE_MTE2, PIPE_V>(k);
    }
}

template <uint32_t StripW>
QSC_INLINE void QscZwsMainRing(const ZwsCtx& ctx, bool needClamp, bool checkBound, bool& waitedDev1)
{
    using L = ZwsLayout<StripW>;
    uint32_t ringCached = (ctx.cacheTiles < 3U) ? ctx.cacheTiles : 3U;
    uint32_t ringStartStep = (ctx.cacheTiles > 3U) ? (ctx.cacheTiles - 3U) : 0U;
    uint32_t mainSteps = ctx.nTiles2 - ringStartStep;
    uint32_t nUncachedTiles = mainSteps - ringCached;
    QscZwsMainRingPreload<StripW>(ctx, ringCached, mainSteps, nUncachedTiles);
    uint32_t curS = 0U; uint32_t prevS = 0U; uint32_t pR0 = 0U; uint32_t pNr = 0U;
    for (uint32_t step = 0U; step < mainSteps; ++step) {
        uint32_t outP = step & 1U;
        uint32_t ti = (step < ringCached) ? (ctx.cachedBaseTile + step) : ((nUncachedTiles - 1U) - (step - ringCached));
        uint32_t r0 = ti * L::R2_TILE; uint32_t nr = (ctx.encRows - r0 < L::R2_TILE) ? (ctx.encRows - r0) : L::R2_TILE;
        if (step >= ringCached) { QscWaitFlag3<PIPE_MTE2, PIPE_V>(curS); }
        QscWaitFlag2<PIPE_MTE3, PIPE_V>(outP);
        EncodeStripSymMagicAsync<StripW>(L::SLOT0 + (curS << 15), L::P2_W0, L::P2_W1, outP ? L::P2_OUT1 : L::P2_OUT0,
                                         L::INV, L::ZERO, outP ? L::BM2_1 : L::BM2, outP ? L::BT2_1 : L::BT2,
                                         nr, ctx.qminF, ctx.qmaxF, checkBound, needClamp, outP ? 3U : 2U);
        QscSetFlag3<PIPE_V, PIPE_MTE2>(curS);
        QscSetFlag2<PIPE_V, PIPE_MTE3>(outP);
        if (step >= 1U) {
            QscZwsRingDrainPrev<StripW>(ctx, 1U - outP, prevS, pR0, pNr, checkBound, waitedDev1,
                                        step + 2U < mainSteps, (nUncachedTiles - 1U) - ((step + 2U) - ringCached));
        }
        prevS = curS;
        curS = (curS == 2U) ? 0U : (curS + 1U);
        pR0 = r0; pNr = nr;
    }
    if (mainSteps > 0U) {
        QscZwsRingDrainPrev<StripW>(ctx, (mainSteps - 1U) & 1U, prevS, pR0, pNr, checkBound, waitedDev1, false, 0U);
    }
}

template <uint32_t StripW>
QSC_INLINE void QscZwsColdDispatch()
{
    using L = ZwsLayout<StripW>;
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(L::SAVED));
    const __gm__ float* svX = reinterpret_cast<const __gm__ float*>(svU[0]);
    __gm__ float* svS = reinterpret_cast<__gm__ float*>(svU[1]);
    __gm__ int32_t* svZ = reinterpret_cast<__gm__ int32_t*>(svU[2]);
    __gm__ int8_t* svQR = reinterpret_cast<__gm__ int8_t*>(svU[3]);
    __gm__ int8_t* svQO = reinterpret_cast<__gm__ int8_t*>(svU[4]);
    uint64_t svRC = svU[5]; uint64_t svGS = svU[6]; uint32_t svCid = static_cast<uint32_t>(svU[7]);
    if (StripW == 256U) {
        MultiZwsColdRecovery(svX, svS, svZ, svQR, svQO, svRC, svGS, svCid);
        return;
    }
    uint32_t svG = static_cast<uint32_t>(svGS & 0xFFFFULL);
    uint32_t svS2 = static_cast<uint32_t>((svGS >> 16) & 0xFFULL);
    uint32_t svGrp = svCid / svS2; uint32_t svSub = svCid - svGrp * svS2;
    uint64_t gs256 = (svGS & ~0xFFFFULL) | static_cast<uint64_t>(svG << 1);
    pipe_barrier(PIPE_ALL);
    vor(UbU16<0x2C000U>(), UbU16Dyn(L::CHMAX + 1024U), UbU16Dyn(L::CHMAX + 1024U), 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vor(UbU16<0x2D100U>(), UbU16<L::CHMAX>(), UbU16<L::CHMAX>(), 4, 1, 1, 1, 8, 8, 8);
    vector_dup(UbF32<0x2F100U>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<0x2E800U>(), 0, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
    MultiZwsColdRecovery(svX, svS, svZ, svQR, svQO, svRC, gs256, (svGrp << 1) * svS2 + svSub);
    vor(UbU16<0x2D100U>(), UbU16<0x2C000U>(), UbU16<0x2C000U>(), 4, 1, 1, 1, 8, 8, 8);
    vector_dup(UbF32<0x2F100U>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<0x2E800U>(), 0, 4, 1, 1, 8, 0); pipe_barrier(PIPE_V);
    MultiZwsColdRecovery(svX, svS, svZ, svQR, svQO, svRC, gs256, ((svGrp << 1) + 1U) * svS2 + svSub);
}

template <uint32_t StripW>
QSC_INLINE void QscZwsInitCtx(
    ZwsCtx& ctx, GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t rcPacked, uint64_t gsModeQ)
{
    using L = ZwsLayout<StripW>;
    ctx.cid = static_cast<uint32_t>(get_block_idx());
    ctx.R = static_cast<uint32_t>(rcPacked & 0xFFFFFFFFULL);
    ctx.C = static_cast<uint32_t>(rcPacked >> 32);
    ctx.G = static_cast<uint32_t>(gsModeQ & 0xFFFFULL);
    ctx.S = static_cast<uint32_t>((gsModeQ >> 16) & 0xFFULL);
    ctx.mode = static_cast<uint32_t>((gsModeQ >> 24) & 0xFFULL);
    ctx.qmin = static_cast<int32_t>(static_cast<int8_t>((gsModeQ >> 32) & 0xFFULL));
    ctx.qmax = static_cast<int32_t>(static_cast<int8_t>((gsModeQ >> 40) & 0xFFULL));
    ctx.qminF = static_cast<float>(ctx.qmin); ctx.qmaxF = static_cast<float>(ctx.qmax);
    ctx.g = ctx.cid / ctx.S; ctx.s = ctx.cid - ctx.g * ctx.S;
    ctx.firstC = ctx.g << ((StripW == 512U) ? 9U : 8U);
    uint32_t baseRows = ctx.R / ctx.S; uint32_t remRows = ctx.R - baseRows * ctx.S;
    ctx.encStart = ctx.s * baseRows + ((ctx.s < remRows) ? ctx.s : remRows);
    ctx.encRows = baseRows + ((ctx.s < remRows) ? 1U : 0U);
    uint32_t scrAlign = (StripW == 512U) ? 15U : 31U;
    ctx.scratchEndRow = ((((ctx.G * ctx.S) << L::ROW_B_SHIFT) + ctx.C - 1U) / ctx.C + scrAlign) & ~scrAlign;
    ctx.srcGap = static_cast<uint16_t>(((ctx.C << 2) - (StripW << 2)) >> 5);
    ctx.dstGap = static_cast<uint16_t>((ctx.C - StripW) >> 5);
    ctx.xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    ctx.sPtr = reinterpret_cast<__gm__ float*>(sGm);
    ctx.zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    ctx.qRawPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    uint32_t cMode = static_cast<uint32_t>((gsModeQ >> 48) & 0xFFULL);
    ctx.qOutPtr = (cMode >= 1U)
        ? AscendC::L2CacheAlter<int8_t, AscendC::CacheRwMode::WRITE>(ctx.qRawPtr, AscendC::CacheMode::CACHE_MODE_DISABLE) : ctx.qRawPtr;
    ctx.nTiles2 = (ctx.encRows + L::R2_TILE - 1U) / L::R2_TILE;
    ctx.cacheTiles = (ctx.nTiles2 < 5U) ? ctx.nTiles2 : 5U;
    ctx.cachedBaseTile = ctx.nTiles2 - ctx.cacheTiles;
    ctx.uncachedEnd = ctx.cachedBaseTile * L::R2_TILE;
}

template <uint32_t StripW>
QSC_INLINE void QuantMultiZwsSymBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t gsModeQ, float qHiF, float qLoDivF)
{
    using L = ZwsLayout<StripW>;
    AscendC::ICachePreLoad(4);
    ZwsCtx ctx;
    QscZwsInitCtx<StripW>(ctx, xGm, sGm, zGm, qGm, rcPacked, gsModeQ);
    SetFullMask();
    bool accInit = false; bool preloadedS01 = false;
    QscZwsP1Uncached<StripW>(ctx, rcPacked, gsModeQ, accInit, preloadedS01);
    if (!accInit) { vector_dup(UbF32<L::P1_ACC>(), 0.0f, 32, 1, 1, 8, 0); pipe_barrier(PIPE_V); }
    if (preloadedS01) { QscZwsP1CachedPreloaded<StripW>(ctx); } else { QscZwsP1CachedFresh<StripW>(ctx); }
    QscZwsStep15SyncGather<StripW>(ctx);
    if (StripW == 256U) { QscZwsStep15Calib256(ctx, qHiF, qLoDivF); } else { QscZwsStep15Calib512(ctx, qHiF, qLoDivF); }
    bool needClamp = (ctx.qmin > -ctx.qmax); bool checkBound = (ctx.mode != 3U); bool waitedDev1 = false;
    QscZwsDrainCache4<StripW>(ctx, needClamp, checkBound, waitedDev1);
    QscZwsDrainCache3<StripW>(ctx, needClamp, checkBound, waitedDev1);
    QscZwsMainRing<StripW>(ctx, needClamp, checkBound, waitedDev1);
    if (!waitedDev1) { wait_flag_dev(1); }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(UbU64<L::CMASK>()[0] == ~0ULL, 1)) { return; }
    QscZwsColdDispatch<StripW>();
}

}  // namespace QuantV4
#endif

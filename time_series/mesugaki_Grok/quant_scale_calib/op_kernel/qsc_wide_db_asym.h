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

#include "qsc_wide_db_sym.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct WideDbAsymUb {
    static constexpr uint32_t R1_TILE = 192U;
    static constexpr uint32_t P1_IN0 = 0x00000U;
    static constexpr uint32_t P1_IN1 = 0x0C400U;
    static constexpr uint32_t P1_TMP = 0x18700U;
    static constexpr uint32_t P2_IN0 = 0x00000U;
    static constexpr uint32_t P2_IN1 = 0x08400U;
    static constexpr uint32_t P2_W0 = 0x10700U;
    static constexpr uint32_t P2_W1 = 0x18800U;
    static constexpr uint32_t P2_OUT0 = 0x20B00U;
    static constexpr uint32_t P2_OUT1 = 0x22C00U;
    static constexpr uint32_t NMASK = 0x25000U;
    static constexpr uint32_t BMASK = 0x25800U;
    static constexpr uint32_t BTREE = 0x26000U;
    static constexpr uint32_t CMASK = 0x26400U;
    static constexpr uint32_t ALLV = 0x26500U;
    static constexpr uint32_t ZERO = 0x26600U;
    static constexpr uint32_t ONE = 0x26700U;
    static constexpr uint32_t SPOS = 0x26800U;
    static constexpr uint32_t SNEG = 0x26900U;
    static constexpr uint32_t CHMIN = 0x26A00U;
    static constexpr uint32_t CHMAX = 0x26B00U;
    static constexpr uint32_t INV = 0x26C00U;
    static constexpr uint32_t PRE = 0x26D00U;
    static constexpr uint32_t ZPF = 0x26E00U;
    static constexpr uint32_t SCALE = 0x26F00U;
    static constexpr uint32_t ZPI = 0x27000U;
    static constexpr uint32_t CMP = 0x27100U;
    static constexpr uint32_t T0 = 0x27400U;
    static constexpr uint32_t T1 = 0x27700U;
    static constexpr uint32_t T2 = 0x27800U;
    static constexpr uint32_t T3 = 0x27B00U;
};

QSC_INLINE void QscWideDbAsymPass1TileReduce(uint32_t inOff, uint32_t nr, uint64_t colMask, bool& tailHasNaN)
{
    uint8_t reps = static_cast<uint8_t>(nr);
    vcmpv_eq(UbU8<WideDbAsymUb::NMASK>(), UbF32Dyn(inOff), UbF32Dyn(inOff), reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    uint32_t full32 = nr >> 5;
    uint32_t rem32 = nr & 31U;
    for (uint32_t k = 0U; k < full32; ++k) {
        vand(UbU16<WideDbAsymUb::ALLV>(), UbU16<WideDbAsymUb::ALLV>(), UbU16Dyn(WideDbAsymUb::NMASK + (k << 8)), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    }
    if (rem32 > 0U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const __ubuf__ uint64_t* nm = UbU64Dyn(WideDbAsymUb::NMASK + (full32 << 8));
        uint64_t acc = ~0ULL;
        for (uint32_t k = 0U; k < rem32; ++k) { acc &= nm[k]; }
        if ((acc & colMask) != colMask) { tailHasNaN = true; }
    }
    vsel(UbF32<WideDbAsymUb::P1_TMP>(), UbF32Dyn(inOff), UbF32<WideDbAsymUb::SPOS>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR);
    vsel(UbF32Dyn(inOff), UbF32Dyn(inOff), UbF32<WideDbAsymUb::SNEG>(), reps, 1, 1, 1, 8, 8, 0, VSEL_TENSOR); pipe_barrier(PIPE_V);
    TreeFoldPitch64Min(WideDbAsymUb::P1_TMP, nr); TreeFoldPitch64Max(inOff, nr);
    vmin(UbF32<WideDbAsymUb::CHMIN>(), UbF32<WideDbAsymUb::CHMIN>(), UbF32<WideDbAsymUb::P1_TMP>(), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<WideDbAsymUb::CHMAX>(), UbF32<WideDbAsymUb::CHMAX>(), UbF32Dyn(inOff), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}

QSC_INLINE bool QscWideDbAsymPass1(
    const __gm__ float* xPtr, uint32_t R, uint32_t C, uint32_t firstC, uint32_t width, uint64_t colMask)
{
    SetCmpMaskAddr(WideDbAsymUb::CMP, WideDbAsymUb::NMASK);
    vector_dup(UbU32<WideDbAsymUb::ALLV>(), 0xFFFFFFFFU, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbAsymUb::CHMIN>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbAsymUb::CHMAX>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    uint32_t nTiles1 = (R + WideDbAsymUb::R1_TILE - 1U) / WideDbAsymUb::R1_TILE;
    LoadRowsPitch64(WideDbAsymUb::P1_IN0, xPtr + firstC, (R < WideDbAsymUb::R1_TILE) ? R : WideDbAsymUb::R1_TILE, width, C);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    bool tailHasNaN = false;
    for (uint32_t ti = 0U; ti < nTiles1; ++ti) {
        uint32_t p = ti & 1U;
        uint32_t inOff = (p == 0U) ? WideDbAsymUb::P1_IN0 : WideDbAsymUb::P1_IN1;
        uint32_t r0 = ti * WideDbAsymUb::R1_TILE;
        uint32_t nr = (R - r0 < WideDbAsymUb::R1_TILE) ? (R - r0) : WideDbAsymUb::R1_TILE;
        if (ti + 1U < nTiles1) {
            uint32_t np = 1U - p;
            uint32_t nrNxt = (R - (r0 + WideDbAsymUb::R1_TILE) < WideDbAsymUb::R1_TILE) ? (R - (r0 + WideDbAsymUb::R1_TILE)) : WideDbAsymUb::R1_TILE;
            QscWaitFlag2<PIPE_V, PIPE_MTE2>(np);
            LoadRowsPitch64((np == 0U) ? WideDbAsymUb::P1_IN0 : WideDbAsymUb::P1_IN1,
                            xPtr + static_cast<uint64_t>(r0 + WideDbAsymUb::R1_TILE) * C + firstC, nrNxt, width, C);
            QscSetFlag2<PIPE_MTE2, PIPE_V>(np);
        }
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p);
        QscWideDbAsymPass1TileReduce(inOff, nr, colMask, tailHasNaN);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    return tailHasNaN;
}

QSC_INLINE void QscWideDbAsymFoldAllValid()
{
    set_vector_mask(0ULL, ~0ULL);
    vand(UbU16<WideDbAsymUb::ALLV>(), UbU16<WideDbAsymUb::ALLV>(), UbU16Dyn(WideDbAsymUb::ALLV + 128U), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vand(UbU16<WideDbAsymUb::ALLV>(), UbU16<WideDbAsymUb::ALLV>(), UbU16Dyn(WideDbAsymUb::ALLV + 64U), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vand(UbU16<WideDbAsymUb::ALLV>(), UbU16<WideDbAsymUb::ALLV>(), UbU16Dyn(WideDbAsymUb::ALLV + 32U), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

QSC_INLINE void QuantWideDbAsymBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantArgs args)
{
    uint32_t gStart = 0U; uint32_t gCount = 0U;
    if (!QscPartitionGroups(args.numGroups, gStart, gCount)) { return; }
    const __gm__ float* xPtr = reinterpret_cast<const __gm__ float*>(xGm);
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(sGm);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(zGm);
    __gm__ int8_t* qRawPtr = reinterpret_cast<__gm__ int8_t*>(qGm);
    __gm__ int8_t* qPtr = (args.pad != 0U && ((reinterpret_cast<uintptr_t>(qRawPtr) & 31ULL) == 0ULL))
        ? AscendC::L2CacheAlter<int8_t, AscendC::CacheRwMode::WRITE>(qRawPtr, AscendC::CacheMode::CACHE_MODE_DISABLE) : qRawPtr;
    SetFullMask();
    vector_dup(UbF32<WideDbAsymUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbAsymUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbAsymUb::SPOS>(), static_cast<float>(SENTINEL_POS), 1, 1, 1, 8, 0);
    vector_dup(UbF32<WideDbAsymUb::SNEG>(), static_cast<float>(SENTINEL_NEG), 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (uint32_t gi = 0U; gi < gCount; ++gi) {
        uint32_t firstC = (gStart + gi) * args.tileC;
        uint32_t width = (args.channels - firstC < args.tileC) ? (args.channels - firstC) : args.tileC;
        uint64_t colMask = (width == 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
        bool tailHasNaN = QscWideDbAsymPass1(xPtr, args.rows, args.channels, firstC, width, colMask);
        QscWideDbAsymFoldAllValid();
        bool hasTiny = false; bool hasZero = false;
        CalibVec64Asym(WideDbAsymUb::CHMIN, WideDbAsymUb::CHMAX, WideDbAsymUb::SCALE, WideDbAsymUb::ZPI, WideDbAsymUb::ZPF,
                       WideDbAsymUb::INV, WideDbAsymUb::PRE, WideDbAsymUb::T0, WideDbAsymUb::T1, WideDbAsymUb::T2,
                       WideDbAsymUb::T3, WideDbAsymUb::ZERO, WideDbAsymUb::ONE, WideDbAsymUb::CMASK, WideDbAsymUb::CMP,
                       width, args.qmin, args.qmax, args.invDenomHi, args.denomF, args.qminF, args.qmaxF, hasTiny, hasZero);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        CopyUbToGmContigB32(sPtr + firstC, WideDbAsymUb::SCALE, width);
        CopyUbToGmContigB32(zPtr + firstC, WideDbAsymUb::ZPI, width);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        const __ubuf__ uint64_t* avp = UbU64<WideDbAsymUb::ALLV>();
        bool hasNaN = tailHasNaN || (((avp[0] & avp[1] & avp[2] & avp[3]) & colMask) != colMask);
        SetCmpMaskAddr(WideDbAsymUb::CMP, WideDbAsymUb::NMASK);
        QscPass2Pitch64DbEncode(xPtr, qPtr, WideDbAsymUb::P2_IN0, WideDbAsymUb::P2_IN1, WideDbAsymUb::P2_W0,
                                WideDbAsymUb::P2_W1, WideDbAsymUb::P2_OUT0, WideDbAsymUb::P2_OUT1, WideDbAsymUb::NMASK,
                                WideDbAsymUb::BMASK, WideDbAsymUb::BTREE, WideDbAsymUb::ZERO, WideDbAsymUb::INV,
                                WideDbAsymUb::PRE, WideDbAsymUb::ZPF, WideDbAsymUb::ZPI, WideDbAsymUb::SCALE,
                                args.rows, args.channels, firstC, width, 1U, args.qmin, args.qmax,
                                args.qminF, args.qmaxF, hasNaN, hasTiny, hasZero);
    }
}

}  // namespace QuantV4
#endif

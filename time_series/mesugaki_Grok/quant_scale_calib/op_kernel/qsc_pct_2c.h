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

#include "qsc_pct_2a.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct Pct2CUb {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t PROPA = 0x08400U;
    static constexpr uint32_t PROPB = 0x18700U;
    static constexpr uint32_t W0 = 0x08400U;
    static constexpr uint32_t W1 = 0x10700U;
    static constexpr uint32_t W2 = 0x18800U;
    static constexpr uint32_t OUT = 0x20B00U;
    static constexpr uint32_t NMASK = 0x28800U;
    static constexpr uint32_t BMASK = 0x29000U;
    static constexpr uint32_t CMASK = 0x29800U;
    static constexpr uint32_t BTREE = 0x2A000U;
    static constexpr uint32_t ZERO = 0x2A400U;
    static constexpr uint32_t ONE = 0x2A500U;
    static constexpr uint32_t RAD = 0x2A800U;
    static constexpr uint32_t INV = 0x2A900U;
    static constexpr uint32_t PRE = 0x2AA00U;
    static constexpr uint32_t ZPF = 0x2AB00U;
    static constexpr uint32_t SCALE = 0x2AC00U;
    static constexpr uint32_t ZPI = 0x2AD00U;
    static constexpr uint32_t CMP = 0x2AE00U;
    static constexpr uint32_t T0 = 0x2B000U;
    static constexpr uint32_t T1 = 0x2B300U;
    static constexpr uint32_t T2 = 0x2B400U;
    static constexpr uint32_t T3 = 0x2B700U;
};

QSC_INLINE uint32_t QscPct2CExtractChannel(uint32_t R, uint32_t C, uint32_t N, uint32_t c)
{
    if (C == 1U) {
        return Pct2CUb::X;
    }
    if (C == 2U) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(N));
        vreducev2(UbU32<Pct2CUb::PROPA>(), UbU32<Pct2CUb::X>(), UbU32<Pct2CUb::CMASK>(),
                  1, 1, static_cast<uint8_t>(1U + c), 8, 0);
        set_mask_norm();
        SetFullMask();
        pipe_barrier(PIPE_V);
        return Pct2CUb::PROPA;
    }
    if (C == 4U || C == 8U) {
        uint32_t pat32 = (C == 4U) ? (0x11111111U << c) : (0x01010101U << c);
        uint8_t mReps = static_cast<uint8_t>((((N + 63U) >> 6) + 31U) >> 5);
        vector_dup(UbU32<Pct2CUb::CMASK>(), pat32, mReps, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(N));
        vreducev2(UbU32<Pct2CUb::PROPA>(), UbU32<Pct2CUb::X>(), UbU32<Pct2CUb::CMASK>(), 1, 1, 0, 8, 0);
        set_mask_norm();
        SetFullMask();
        pipe_barrier(PIPE_V);
        return Pct2CUb::PROPA;
    }
    if (c == 0U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    const __ubuf__ float* xp = UbF32<Pct2CUb::X>();
    __ubuf__ float* dp = UbF32<Pct2CUb::PROPA>();
    for (uint32_t r = 0U; r < R; ++r) {
        dp[r] = xp[r * C + c];
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    return Pct2CUb::PROPA;
}

QSC_INLINE float QscPct2CChannelRadius(QuantPctArgs args, uint32_t R, uint8_t repsR, uint32_t chRawOff)
{
    vcmpv_eq(UbU8<Pct2CUb::CMASK>(), UbF32Dyn(chRawOff), UbF32Dyn(chRawOff), repsR, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(R));
    vreducev2(UbU32<Pct2CUb::PROPB>(), UbU32Dyn(chRawOff), UbU32<Pct2CUb::CMASK>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    SetFullMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
    if (cnt == 0U) {
        return -1.0f;
    }
    if (cnt == 1U) {
        float v = UbF32<Pct2CUb::PROPB>()[0];
        return (v < 0.0f) ? -v : v;
    }
    uint32_t sortedOff = SortDescInUB(Pct2CUb::PROPB, Pct2CUb::PROPA, Pct2CUb::PROPB, cnt);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t p0b = args.pos0FullBits;
    uint64_t p1b = args.pos1FullBits;
    uint32_t k0 = args.k0Full;
    uint32_t k1 = args.k1Full;
    if (cnt != R) {
        ComputePctPosF64Cold(cnt, args.qLoF64Bits, args.qHiF64Bits, p0b, p1b, k0, k1);
    }
    uint32_t k0b = (k0 + 1U < cnt) ? (k0 + 1U) : k0;
    uint32_t k1b = (k1 + 1U < cnt) ? (k1 + 1U) : k1;
    const __ubuf__ float* sp = UbF32Dyn(sortedOff);
    return LerpPctRadiusF64Cold(sp[(cnt - 1U - k0) << 1], sp[(cnt - 1U - k0b) << 1],
                                sp[(cnt - 1U - k1) << 1], sp[(cnt - 1U - k1b) << 1],
                                p0b, p1b, k0, k1);
}

QSC_INLINE void QuantPct2CBody(GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, QuantPctArgs args)
{
    uint32_t R = args.rows;
    uint32_t C = args.channels;
    uint32_t N = R * C;
    uint32_t repsAllU = (N + 63U) >> 6;
    uint8_t repsAll = static_cast<uint8_t>(repsAllU);
    uint8_t repsR = static_cast<uint8_t>((R + 63U) >> 6);
    SetFullMask();
    LoadAlignF32(Pct2CUb::X, reinterpret_cast<const __gm__ float*>(xGm), N);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vector_dup(UbF32<Pct2CUb::ZERO>(), 0.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2CUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2CUb::RAD>(), -1.0f, 1, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QscPadNanTail64(Pct2CUb::X, N, repsAllU);
    vcmpv_eq(UbU8<Pct2CUb::NMASK>(), UbF32<Pct2CUb::X>(), UbF32<Pct2CUb::X>(), repsAll, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* radP = UbF32<Pct2CUb::RAD>();
    for (uint32_t c = 0U; c < C; ++c) {
        uint32_t chRawOff = QscPct2CExtractChannel(R, C, N, c);
        radP[c] = QscPct2CChannelRadius(args, R, repsR, chRawOff);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    bool hasTiny = false;
    bool hasZero = false;
    CalibVecSymWithInv(Pct2CUb::RAD, Pct2CUb::SCALE, Pct2CUb::ZPI, Pct2CUb::INV, Pct2CUb::PRE,
                       Pct2CUb::T0, Pct2CUb::T1, Pct2CUb::T2, Pct2CUb::T3, Pct2CUb::ONE,
                       Pct2CUb::CMASK, Pct2CUb::CMP, C, 1U, 0U, args.invDenomHi, args.denomF, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreAlignB32(sGm, Pct2CUb::SCALE, C);
    StoreAlignB32(zGm, Pct2CUb::ZPI, C);
    EncodePackedGeneralInUB(Pct2CUb::X, Pct2CUb::W0, Pct2CUb::W1, Pct2CUb::W2, Pct2CUb::OUT,
                            Pct2CUb::NMASK, Pct2CUb::BMASK, Pct2CUb::BTREE, Pct2CUb::ZERO,
                            Pct2CUb::INV, Pct2CUb::PRE, Pct2CUb::ZPF, Pct2CUb::ZPI, Pct2CUb::SCALE,
                            Pct2CUb::T0, Pct2CUb::T1, Pct2CUb::T2, Pct2CUb::CMASK, Pct2CUb::CMP,
                            R, C, 2U, args.qmin, args.qmax, args.qminF, args.qmaxF, hasTiny, hasZero);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm), Pct2CUb::OUT, N);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace QuantV4
#endif

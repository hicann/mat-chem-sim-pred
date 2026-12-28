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

#include "qsc_pct_2b_cold.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct Pct2BFastUb : Pct2BUb {
    static constexpr uint32_t G_MAX_RAW = 0x22500U;
    static constexpr uint32_t G_MAX_TMP = 0x22500U;
    static constexpr uint32_t G_MIN_TMP = 0x22D00U;
    static constexpr uint32_t G_MAX_SRT = 0x23500U;
    static constexpr uint32_t BUCKETS = 0x25500U;
    static constexpr uint32_t GATHER_HI = 0x26500U;
    static constexpr uint32_t GATHER_LO = 0x26600U;
    static constexpr uint32_t CHPAT_OFF = 0x26700U;
    static constexpr uint32_t G_A1 = 0x26900U;
    static constexpr uint32_t G_B1 = 0x26A00U;
    static constexpr uint32_t G_A0 = 0x26B00U;
    static constexpr uint32_t G_B0 = 0x26C00U;
    static constexpr uint32_t G_OVF = 0x26D00U;
    static constexpr uint32_t SENT_HI = 0x26E00U;
    static constexpr uint32_t SENT_LO = 0x26F00U;
    static constexpr uint32_t OVF_VEC = 0x27000U;
    static constexpr uint32_t MID = 0x27600U;
    static constexpr uint32_t TMID = 0x27700U;
    static constexpr uint32_t HI_CM = 0x27F00U;
    static constexpr uint32_t LO_CM = 0x28000U;
};

struct Pct2BCfg {
    uint32_t R;
    uint32_t C;
    uint32_t k0;
    uint32_t k1;
    uint32_t lerpFlags;
    uint32_t N;
    uint32_t repsU;
    uint32_t M;
    uint32_t gVecs;
    uint32_t repW;
    uint32_t slotShift;
    uint32_t loSlotBase;
    uint32_t k0b;
    uint32_t k1b;
    uint32_t d1;
    uint32_t d1b;
    uint32_t needLo;
    uint32_t needHi;
    uint64_t colMask;
    uint64_t bktMask;
    float qminF;
    float qmaxF;
    uint8_t reps;
    uint8_t slotStride;
    bool fastEligible;
};

QSC_INLINE Pct2BCfg QscPct2BParseCfg(uint64_t meta1, uint64_t meta2)
{
    Pct2BCfg cfg;
    cfg.R = static_cast<uint32_t>(meta1 & 0xFFFFULL);
    cfg.C = static_cast<uint32_t>((meta1 >> 16) & 0xFFULL);
    cfg.k0 = static_cast<uint32_t>((meta1 >> 24) & 0xFFFFULL);
    cfg.k1 = static_cast<uint32_t>((meta1 >> 40) & 0xFFFFULL);
    cfg.lerpFlags = static_cast<uint32_t>((meta1 >> 56) & 0xFFULL);
    cfg.qminF = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(meta2 & 0xFFULL)));
    cfg.qmaxF = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((meta2 >> 8) & 0xFFULL)));
    cfg.N = cfg.R * cfg.C;
    cfg.repsU = (cfg.N + 63U) >> 6;
    cfg.reps = static_cast<uint8_t>(cfg.repsU);
    cfg.M = (cfg.C == 1U) ? 64U : 32U;
    cfg.gVecs = (cfg.C == 1U) ? 1U : (cfg.C >> 1);
    cfg.repW = (cfg.C <= 8U) ? 8U : 16U;
    cfg.slotShift = (cfg.C <= 8U) ? 11U : 10U;
    cfg.slotStride = (cfg.C <= 8U) ? 64U : 32U;
    cfg.loSlotBase = cfg.C << cfg.slotShift;
    cfg.k0b = (cfg.k0 + 1U < cfg.R) ? (cfg.k0 + 1U) : cfg.k0;
    cfg.k1b = (cfg.k1 + 1U < cfg.R) ? (cfg.k1 + 1U) : cfg.k1;
    cfg.d1 = cfg.R - 1U - cfg.k1;
    cfg.d1b = cfg.R - 1U - cfg.k1b;
    cfg.needLo = cfg.k0b + 1U;
    cfg.needHi = cfg.R - cfg.k1;
    cfg.fastEligible = ((cfg.N & 63U) == 0U) && (cfg.needLo <= 32U) && (cfg.needHi <= 32U);
    cfg.colMask = (1ULL << cfg.C) - 1ULL;
    cfg.bktMask = (1ULL << (cfg.C << 1)) - 1ULL;
    return cfg;
}

QSC_INLINE void QscPct2BInitScalarTables(const Pct2BCfg& cfg)
{
    __ubuf__ uint32_t* gHiP = UbU32<Pct2BFastUb::GATHER_HI>();
    __ubuf__ uint32_t* gLoP = UbU32<Pct2BFastUb::GATHER_LO>();
    __ubuf__ uint32_t* chOffP = UbU32<Pct2BFastUb::CHPAT_OFF>();
    __ubuf__ uint32_t* pkP = UbU32<Pct2BFastUb::PACK>();
    uint32_t hiElemOff = (cfg.needHi - 1U) << 3;
    uint32_t loElemOff = (cfg.M - cfg.needLo) << 3;
    uint32_t loBaseC = (cfg.C == 1U) ? 512U : (cfg.C << 8);
    uint32_t cm = cfg.C - 1U;
    for (uint32_t i = 0U; i < cfg.repW; ++i) {
        uint32_t c = i & cm;
        gHiP[i] = (c << 8) + hiElemOff;
        gLoP[i] = loBaseC + (c << 8) + loElemOff;
        chOffP[i] = c << 2;
        if (cfg.C < 8U) {
            pkP[i] = c << 2;
        }
    }
    __ubuf__ uint32_t* gA1P = UbU32<Pct2BFastUb::G_A1>();
    __ubuf__ uint32_t* gB1P = UbU32<Pct2BFastUb::G_B1>();
    __ubuf__ uint32_t* gA0P = UbU32<Pct2BFastUb::G_A0>();
    __ubuf__ uint32_t* gB0P = UbU32<Pct2BFastUb::G_B0>();
    __ubuf__ uint32_t* gOvfP = UbU32<Pct2BFastUb::G_OVF>();
    uint32_t bLoBase = cfg.C << 8;
    for (uint32_t c = 0U; c < cfg.C; ++c) {
        uint32_t cBase = c << 8;
        gA1P[c] = cBase + (cfg.d1 << 3);
        gB1P[c] = cBase + (cfg.d1b << 3);
        gA0P[c] = bLoBase + cBase + (cfg.k0 << 3);
        gB0P[c] = bLoBase + cBase + (cfg.k0b << 3);
        if (cfg.C > 1U) {
            gOvfP[c] = (c << cfg.slotShift) + 128U;
            gOvfP[cfg.C + c] = cfg.loSlotBase + (c << cfg.slotShift) + 128U;
        }
    }
}

QSC_INLINE void QscPct2BInitFastTables(const Pct2BCfg& cfg)
{
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vector_dup(UbU32<Pct2BFastUb::SENT_HI>(), 0xFF7FFFFFU, 1, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BFastUb::SENT_LO>(), 0x7F7FFFFFU, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0xFFFFFFFF00000000ULL);
    vector_dup(UbU32<Pct2BFastUb::SENT_HI>(), 0x7FC00000U, 1, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BFastUb::SENT_LO>(), 0x7FC00000U, 1, 1, 1, 8, 0);
    SetFullMask();
    QscPct2BInitScalarTables(cfg);
    if (cfg.C >= 2U) {
        uint32_t pat32 = (cfg.C == 2U) ? 0x55555555U :
                         ((cfg.C == 4U) ? 0x11111111U : ((cfg.C == 8U) ? 0x01010101U : 0x00010001U));
        for (uint32_t c = 0U; c < cfg.C; ++c) {
            vector_dup(UbU32Dyn(Pct2BFastUb::BMASK + (c << 8)), pat32 << c, 1, 1, 1, 8, 0);
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, ~cfg.colMask);
    vector_dup(UbU32<Pct2BFastUb::G_A1>(), 0U, 4, 1, 1, 8, 0);
    if (cfg.C > 1U) {
        set_vector_mask(0ULL, ~cfg.bktMask);
        vector_dup(UbU32<Pct2BFastUb::G_OVF>(), 0U, 1, 1, 1, 8, 0);
    }
    if (cfg.repW == 8U) {
        set_vector_mask(0x0000FFFFFFFFFFFFULL, ~0ULL);
        vor(UbU16Dyn(Pct2BFastUb::GATHER_HI + 32U), UbU16<Pct2BFastUb::GATHER_HI>(), UbU16<Pct2BFastUb::GATHER_HI>(), 3, 1, 0, 0, 8, 8, 8);
        if (cfg.C < 8U) {
            vor(UbU16Dyn(Pct2BFastUb::PACK + 32U), UbU16<Pct2BFastUb::PACK>(), UbU16<Pct2BFastUb::PACK>(), 1, 1, 0, 0, 8, 0, 0);
        }
    } else {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(UbU16Dyn(Pct2BFastUb::GATHER_HI + 64U), UbU16<Pct2BFastUb::GATHER_HI>(), UbU16<Pct2BFastUb::GATHER_HI>(), 3, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vor(UbU16Dyn(Pct2BFastUb::GATHER_HI + 128U), UbU16<Pct2BFastUb::GATHER_HI>(), UbU16<Pct2BFastUb::GATHER_HI>(), 3, 1, 1, 1, 8, 8, 8);
    }
    SetFullMask();
    pipe_barrier(PIPE_V);
    if (cfg.C > 1U) {
        vor(UbU16<Pct2BFastUb::W2>(), UbU16<Pct2BFastUb::CHPAT_OFF>(), UbU16<Pct2BFastUb::CHPAT_OFF>(), cfg.reps, 1, 1, 1, 8, 0, 0);
        pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscPct2BFoldToGVecs(const Pct2BCfg& cfg)
{
    uint32_t curV = cfg.repsU;
    uint32_t diff = curV - cfg.gVecs;
    uint32_t half = curV >> 1;
    uint32_t take = (diff < half) ? diff : half;
    uint32_t stride = curV - take;
    vmin(UbF32<Pct2BFastUb::W0>(), UbF32<Pct2BFastUb::X>(), UbF32Dyn(Pct2BFastUb::X + (stride << 8)), static_cast<uint8_t>(take), 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2BFastUb::W1>(), UbF32<Pct2BFastUb::X>(), UbF32Dyn(Pct2BFastUb::X + (stride << 8)), static_cast<uint8_t>(take), 1, 1, 1, 8, 8, 8);
    if (stride > take) {
        uint8_t remC = static_cast<uint8_t>(stride - take);
        vor(UbU16Dyn(Pct2BFastUb::W0 + (take << 8)), UbU16Dyn(Pct2BFastUb::X + (take << 8)), UbU16Dyn(Pct2BFastUb::X + (take << 8)), remC, 1, 1, 1, 8, 8, 8);
        vor(UbU16Dyn(Pct2BFastUb::W1 + (take << 8)), UbU16Dyn(Pct2BFastUb::X + (take << 8)), UbU16Dyn(Pct2BFastUb::X + (take << 8)), remC, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    for (curV = stride; curV > cfg.gVecs;) {
        uint32_t d = curV - cfg.gVecs;
        uint32_t h = curV >> 1;
        uint32_t t = (d < h) ? d : h;
        uint32_t st = curV - t;
        vmin(UbF32<Pct2BFastUb::W0>(), UbF32<Pct2BFastUb::W0>(), UbF32Dyn(Pct2BFastUb::W0 + (st << 8)), static_cast<uint8_t>(t), 1, 1, 1, 8, 8, 8);
        vmax(UbF32<Pct2BFastUb::W1>(), UbF32<Pct2BFastUb::W1>(), UbF32Dyn(Pct2BFastUb::W1 + (st << 8)), static_cast<uint8_t>(t), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        curV = st;
    }
}

QSC_INLINE void QscPct2BTreeReduceAndThresh(const Pct2BCfg& cfg)
{
    QscPct2BFoldToGVecs(cfg);
    vcmpv_eq(UbU8<Pct2BFastUb::NMASK>(), UbF32<Pct2BFastUb::W0>(), UbF32<Pct2BFastUb::W0>(), static_cast<uint8_t>(cfg.gVecs), 1, 1, 1, 8, 8, 8);
    if (cfg.C == 1U) {
        vbitsort(UbF32Dyn(Pct2BFastUb::G_MAX_TMP), UbF32<Pct2BFastUb::W1>(), UbU32<Pct2BFastUb::W1>(), 2);
        vbitsort(UbF32Dyn(Pct2BFastUb::G_MIN_TMP), UbF32<Pct2BFastUb::W0>(), UbU32<Pct2BFastUb::W0>(), 2);
        pipe_barrier(PIPE_V);
        __ubuf__ float* smx[4] = {UbF32Dyn(Pct2BFastUb::G_MAX_TMP), UbF32Dyn(Pct2BFastUb::G_MAX_TMP + 256U), UbF32Dyn(Pct2BFastUb::G_MAX_TMP), UbF32Dyn(Pct2BFastUb::G_MAX_TMP)};
        vmrgsort4(UbF32Dyn(Pct2BFastUb::G_MAX_SRT), smx, 1, 32, 32, 0, 0, false, 0x3);
        __ubuf__ float* smn[4] = {UbF32Dyn(Pct2BFastUb::G_MIN_TMP), UbF32Dyn(Pct2BFastUb::G_MIN_TMP + 256U), UbF32Dyn(Pct2BFastUb::G_MIN_TMP), UbF32Dyn(Pct2BFastUb::G_MIN_TMP)};
        vmrgsort4(UbF32Dyn(Pct2BFastUb::G_MAX_SRT + 512U), smn, 1, 32, 32, 0, 0, false, 0x3);
        pipe_barrier(PIPE_V);
    } else {
        uint32_t minRawBase = Pct2BFastUb::G_MAX_RAW + (cfg.C << 7);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cfg.gVecs << 6));
        for (uint32_t c = 0U; c < cfg.C; ++c) {
            uint32_t mOff = Pct2BFastUb::BMASK + (c << 8);
            vreducev2(UbU32Dyn(Pct2BFastUb::G_MAX_RAW + (c << 7)), UbU32<Pct2BFastUb::W1>(), UbU32Dyn(mOff), 1, 1, 0, 8, 0);
            vreducev2(UbU32Dyn(minRawBase + (c << 7)), UbU32<Pct2BFastUb::W0>(), UbU32Dyn(mOff), 1, 1, 0, 8, 0);
        }
        set_mask_norm();
        SetFullMask();
        pipe_barrier(PIPE_V);
        vbitsort(UbF32Dyn(Pct2BFastUb::G_MAX_SRT), UbF32Dyn(Pct2BFastUb::G_MAX_RAW), UbU32Dyn(Pct2BFastUb::G_MAX_RAW), static_cast<uint8_t>(cfg.C << 1));
        pipe_barrier(PIPE_V);
    }
    vgather(UbU32<Pct2BFastUb::THI>(), UbU32<Pct2BFastUb::GATHER_HI>(), Pct2BFastUb::G_MAX_SRT, 8U, 1);
    vgather(UbU32<Pct2BFastUb::TLO>(), UbU32<Pct2BFastUb::GATHER_LO>(), Pct2BFastUb::G_MAX_SRT, 8U, 1);
    pipe_barrier(PIPE_V);
    vcmpv_gt(UbU8<Pct2BFastUb::OVF_MASK>(), UbF32<Pct2BFastUb::TLO>(), UbF32<Pct2BFastUb::THI>(), 1, 1, 1, 1, 8, 8, 8);
    vcmpv_gt(UbU8<Pct2BFastUb::BMASK>(), UbF32<Pct2BFastUb::X>(), UbF32<Pct2BFastUb::THI>(), cfg.reps, 1, 1, 1, 8, 8, 0);
    vcmpv_lt(UbU8<Pct2BFastUb::CMASK>(), UbF32<Pct2BFastUb::X>(), UbF32<Pct2BFastUb::TLO>(), cfg.reps, 1, 1, 1, 8, 8, 0);
}

QSC_INLINE void QscPct2BReduceCandMid(const Pct2BCfg& cfg)
{
    constexpr uint32_t candV = Pct2BFastUb::W0;
    constexpr uint32_t candC = Pct2BFastUb::W1;
    uint8_t mReps = static_cast<uint8_t>((((cfg.repsU << 3) + 255U) >> 8));
    pipe_barrier(PIPE_V);
    vector_dup(UbI32<candC>(), 64, 5, 1, 1, 8, 0);
    vor(UbU16<Pct2BFastUb::BMASK>(), UbU16<Pct2BFastUb::BMASK>(), UbU16<Pct2BFastUb::CMASK>(), mReps, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, cfg.colMask);
    vmuls(UbF32<Pct2BFastUb::T0_FAST>(), UbF32<Pct2BFastUb::TLO>(), 0.5f, 1, 1, 1, 8, 8);
    vmuls(UbF32<Pct2BFastUb::T1>(), UbF32<Pct2BFastUb::THI>(), 0.5f, 1, 1, 1, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cfg.N));
    vreducev2(UbU32<candV>(), UbU32<Pct2BFastUb::X>(), UbU32<Pct2BFastUb::BMASK>(), 1, 1, 0, 8, 0);
    vreducev2(UbU32<candC>(), UbU32<Pct2BFastUb::W2>(), UbU32<Pct2BFastUb::BMASK>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, cfg.colMask);
    vadd(UbF32<Pct2BFastUb::MID>(), UbF32<Pct2BFastUb::T0_FAST>(), UbF32<Pct2BFastUb::T1>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32<Pct2BFastUb::MID>(), UbF32<Pct2BFastUb::MID>(), UbF32<Pct2BFastUb::TLO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(UbF32<Pct2BFastUb::MID>(), UbF32<Pct2BFastUb::MID>(), UbF32<Pct2BFastUb::THI>(), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    vcmpvs_eq(UbU8Dyn(Pct2BFastUb::OVF_MASK + 64U), UbI32Dyn(candC + 1024U), 64, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(UbU32<Pct2BFastUb::TMID>(), UbU32<candC>(), Pct2BFastUb::MID, 8U, 4);
}

QSC_INLINE void QscPct2BExtractBucketsMulti(const Pct2BCfg& cfg)
{
    constexpr uint32_t candV = Pct2BFastUb::W0;
    constexpr uint32_t candC = Pct2BFastUb::W1;
    QscPct2BReduceCandMid(cfg);
    vor(UbU16<Pct2BFastUb::W2>(), UbU16<Pct2BFastUb::SENT_HI>(), UbU16<Pct2BFastUb::SENT_HI>(), static_cast<uint8_t>(cfg.C), 1, 1, 1, cfg.slotStride, 0, 0);
    vor(UbU16Dyn(Pct2BFastUb::W2 + cfg.loSlotBase), UbU16<Pct2BFastUb::SENT_LO>(), UbU16<Pct2BFastUb::SENT_LO>(), static_cast<uint8_t>(cfg.C), 1, 1, 1, cfg.slotStride, 0, 0);
    pipe_barrier(PIPE_V);
    vcmpv_gt(UbU8<Pct2BFastUb::HI_CM>(), UbF32<candV>(), UbF32<Pct2BFastUb::TMID>(), 4, 1, 1, 1, 8, 8, 8);
    for (uint32_t c = 0U; c < cfg.C; ++c) {
        vcmpvs_eq(UbU8Dyn(Pct2BFastUb::CMASK + (c << 6)), UbI32<candC>(), static_cast<int32_t>(c << 2), 4, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vnot(UbU16<Pct2BFastUb::LO_CM>(), UbU16<Pct2BFastUb::HI_CM>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t c = 0U; c < cfg.C; ++c) {
        uint32_t offC = c << 6;
        vand(UbU16Dyn(Pct2BFastUb::BMASK + offC), UbU16Dyn(Pct2BFastUb::CMASK + offC), UbU16<Pct2BFastUb::LO_CM>(), 1, 1, 1, 1, 8, 8, 8);
        vand(UbU16Dyn(Pct2BFastUb::CMASK + offC), UbU16Dyn(Pct2BFastUb::CMASK + offC), UbU16<Pct2BFastUb::HI_CM>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, 256ULL);
    for (uint32_t c = 0U; c < cfg.C; ++c) {
        uint32_t offC = c << 6;
        vreducev2(UbU32Dyn(Pct2BFastUb::W2 + (c << cfg.slotShift)), UbU32<candV>(), UbU32Dyn(Pct2BFastUb::CMASK + offC), 1, 1, 0, 8, 0);
        vreducev2(UbU32Dyn(Pct2BFastUb::W2 + cfg.loSlotBase + (c << cfg.slotShift)), UbU32<candV>(), UbU32Dyn(Pct2BFastUb::BMASK + offC), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    SetFullMask();
    pipe_barrier(PIPE_V);
    vgather(UbU32<Pct2BFastUb::OVF_VEC>(), UbU32<Pct2BFastUb::G_OVF>(), Pct2BFastUb::W2, 8U, 1);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(UbF32<Pct2BFastUb::BUCKETS>(), UbF32<Pct2BFastUb::W2>(), 0.0f, static_cast<uint8_t>(cfg.C), 1, 1, 4, cfg.slotStride);
    vmuls(UbF32Dyn(Pct2BFastUb::BUCKETS + (cfg.C << 7)), UbF32Dyn(Pct2BFastUb::W2 + cfg.loSlotBase), -1.0f, static_cast<uint8_t>(cfg.C), 1, 1, 4, cfg.slotStride);
    SetFullMask();
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8Dyn(Pct2BFastUb::OVF_MASK + 128U), UbF32<Pct2BFastUb::OVF_VEC>(), UbF32<Pct2BFastUb::OVF_VEC>(), 1, 1, 1, 1, 8, 8, 8);
}

QSC_INLINE void QscPct2BSortBucketsAndCalib(
    const Pct2BCfg& cfg, float invDenomHi, float w0mF, float w1mF)
{
    vbitsort(UbF32Dyn(Pct2BFastUb::G_MAX_SRT), UbF32<Pct2BFastUb::BUCKETS>(), UbU32<Pct2BFastUb::BUCKETS>(), static_cast<uint8_t>(cfg.C << 1));
    pipe_barrier(PIPE_V);
    vgather(UbU32<Pct2BFastUb::A1>(), UbU32<Pct2BFastUb::G_A1>(), Pct2BFastUb::G_MAX_SRT, 8U, 1);
    vgather(UbU32<Pct2BFastUb::B1>(), UbU32<Pct2BFastUb::G_B1>(), Pct2BFastUb::G_MAX_SRT, 8U, 1);
    vgather(UbU32<Pct2BFastUb::A0>(), UbU32<Pct2BFastUb::G_A0>(), Pct2BFastUb::G_MAX_SRT, 8U, 1);
    vgather(UbU32<Pct2BFastUb::B0>(), UbU32<Pct2BFastUb::G_B0>(), Pct2BFastUb::G_MAX_SRT, 8U, 1);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2BFastUb::A0>(), UbF32<Pct2BFastUb::A0>(), -1.0f, 1, 1, 1, 8, 8);
    vmuls(UbF32<Pct2BFastUb::B0>(), UbF32<Pct2BFastUb::B0>(), -1.0f, 1, 1, 1, 8, 8);
    vmax(UbF32<Pct2BFastUb::A1>(), UbF32<Pct2BFastUb::A1>(), UbF32<Pct2BFastUb::THI>(), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2BFastUb::B1>(), UbF32<Pct2BFastUb::B1>(), UbF32<Pct2BFastUb::THI>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(UbF32<Pct2BFastUb::A0>(), UbF32<Pct2BFastUb::A0>(), UbF32<Pct2BFastUb::TLO>(), 1, 1, 1, 1, 8, 8, 8);
    vmin(UbF32<Pct2BFastUb::B0>(), UbF32<Pct2BFastUb::B0>(), UbF32<Pct2BFastUb::TLO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    QscPct2BLerpRadius(Pct2BFastUb::T0_FAST, cfg.lerpFlags, w0mF, w1mF);
    vmuls(UbF32<Pct2BFastUb::SCALE>(), UbF32<Pct2BFastUb::RAD>(), invDenomHi, 1, 1, 1, 8, 8);
    vdiv(UbF32<Pct2BFastUb::INV>(), UbF32<Pct2BFastUb::DENOM>(), UbF32<Pct2BFastUb::RAD>(), 1, 1, 1, 1, 8, 8, 8);
    vcmpvs_gt(UbU8Dyn(Pct2BFastUb::OVF_MASK + 192U), UbF32<Pct2BFastUb::RAD>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(Pct2BFastUb::OVF_MASK + 224U), UbF32<Pct2BFastUb::RAD>(), 1.0e35f, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BCheckFallback(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, const Pct2BCfg& cfg,
    uint64_t meta1, uint64_t meta2, float invDenomHi, float w0mF, float w1mF, float qLoF, float oneMinusQHiF,
    uint32_t block, uint32_t activeBlk)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint64_t allV = ~0ULL;
    const __ubuf__ uint64_t* nmP = UbU64<Pct2BFastUb::NMASK>();
    for (uint32_t v = 0U; v < cfg.gVecs; ++v) {
        allV &= nmP[v];
    }
    bool badHard = (allV != ~0ULL) || ((UbU64<Pct2BFastUb::OVF_MASK>()[0] & cfg.colMask) != 0ULL);
    if (__builtin_expect(badHard, 0)) {
        pipe_barrier(PIPE_MTE3);
        if (block == 0U) { Pct2BRunColdAll(sGm, zGm, qGm, meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF); }
        return;
    }
    bool badCand = (cfg.C == 1U)
        ? (((UbU64Dyn(Pct2BFastUb::OVF_MASK + 128U)[0] | UbU64Dyn(Pct2BFastUb::OVF_MASK + 160U)[0]) & 1ULL) != 0ULL)
        : (((UbU64Dyn(Pct2BFastUb::OVF_MASK + 64U)[0] & 1ULL) == 0ULL) || ((UbU64Dyn(Pct2BFastUb::OVF_MASK + 128U)[0] & cfg.bktMask) != 0ULL));
    if (__builtin_expect(badCand, 0)) {
        pipe_barrier(PIPE_MTE3);
        Pct2BRunCandOvf(sGm, zGm, qGm, meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF, block, activeBlk);
        return;
    }
    uint64_t okRange = UbU64Dyn(Pct2BFastUb::OVF_MASK + 192U)[0] & UbU64Dyn(Pct2BFastUb::OVF_MASK + 224U)[0];
    if (__builtin_expect((okRange & cfg.colMask) != cfg.colMask, 0)) {
        pipe_barrier(PIPE_MTE3);
        if (block == 0U) { Pct2BRunColdAll(sGm, zGm, qGm, meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF); }
    }
}

QSC_INLINE void QscPct2BEncodeTile(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, const Pct2BCfg& cfg, uint32_t block, uint32_t activeBlk)
{
    if (block == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        StoreAlignB32(sGm, Pct2BFastUb::SCALE, cfg.C);
        StoreAlignB32(zGm, Pct2BFastUb::ZPI, cfg.C);
    }
    uint32_t packedInv = QscPct2BPackInv(cfg.C);
    uint32_t qCount = (activeBlk == 4U) ? (cfg.N >> 2) : cfg.N;
    uint32_t qStart = block * qCount;
    uint8_t qReps = static_cast<uint8_t>((qCount + 63U) >> 6);
    uint8_t qReps16 = static_cast<uint8_t>((qCount + 127U) >> 7);
    vmul(UbF32<Pct2BFastUb::W0>(), UbF32Dyn(Pct2BFastUb::X + (qStart << 2)), UbF32Dyn(packedInv), qReps, 1, 1, (cfg.C <= 8U) ? 0 : 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmaxs(UbF32<Pct2BFastUb::W2>(), UbF32<Pct2BFastUb::W0>(), static_cast<float>(cfg.qminF), qReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(UbF32<Pct2BFastUb::W0>(), UbF32<Pct2BFastUb::W2>(), static_cast<float>(cfg.qmaxF), qReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16o(UbF16<Pct2BFastUb::W2>(), UbF32<Pct2BFastUb::W0>(), qReps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8r(UbI8<Pct2BFastUb::OUT>(), UbF16<Pct2BFastUb::W2>(), qReps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreAlignI8(reinterpret_cast<__gm__ int8_t*>(qGm) + qStart, Pct2BFastUb::OUT, qCount);
}

QSC_INLINE void QscPct2BExtractBucketsC1(uint32_t N)
{
    vor(UbU16<Pct2BFastUb::W1>(), UbU16<Pct2BFastUb::SENT_HI>(), UbU16<Pct2BFastUb::SENT_HI>(), 1, 1, 1, 1, 8, 8, 8);
    vor(UbU16<Pct2BFastUb::W2>(), UbU16<Pct2BFastUb::SENT_LO>(), UbU16<Pct2BFastUb::SENT_LO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    vreducev2(UbU32<Pct2BFastUb::W1>(), UbU32<Pct2BFastUb::X>(), UbU32<Pct2BFastUb::BMASK>(), 1, 1, 0, 8, 0);
    vreducev2(UbU32<Pct2BFastUb::W2>(), UbU32<Pct2BFastUb::X>(), UbU32<Pct2BFastUb::CMASK>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 1ULL);
    vcmpv_eq(UbU8Dyn(Pct2BFastUb::OVF_MASK + 128U), UbF32Dyn(Pct2BFastUb::W1 + 128U), UbF32Dyn(Pct2BFastUb::W1 + 128U), 1, 1, 1, 1, 8, 8, 8);
    vcmpv_eq(UbU8Dyn(Pct2BFastUb::OVF_MASK + 160U), UbF32Dyn(Pct2BFastUb::W2 + 128U), UbF32Dyn(Pct2BFastUb::W2 + 128U), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(UbF32<Pct2BFastUb::BUCKETS>(), UbF32<Pct2BFastUb::W1>(), 0.0f, 1, 1, 1, 4, 8);
    vmuls(UbF32Dyn(Pct2BFastUb::BUCKETS + 128U), UbF32<Pct2BFastUb::W2>(), -1.0f, 1, 1, 1, 4, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
}

QSC_INLINE void Pct2BBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta1, uint64_t meta2, float invDenomHi, float w0mF, float w1mF, float qLoF, float oneMinusQHiF)
{
    uint32_t activeBlk = static_cast<uint32_t>(get_block_num());
    uint32_t block = (activeBlk == 1U) ? 0U : static_cast<uint32_t>(get_block_idx());
    AscendC::ICachePreLoad(2);
    Pct2BCfg cfg = QscPct2BParseCfg(meta1, meta2);
    LoadAlignF32(Pct2BFastUb::X, reinterpret_cast<const __gm__ float*>(xGm), cfg.N);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vector_dup(UbF32<Pct2BFastUb::DENOM>(), cfg.qmaxF, 1, 1, 1, 8, 0);
    vector_dup(UbI32<Pct2BFastUb::ZPI>(), 0, 1, 1, 1, 8, 0);
    vector_dup(UbF32<Pct2BFastUb::MID>(), 0.0f, 1, 1, 1, 8, 0);
    if (cfg.fastEligible) {
        QscPct2BInitFastTables(cfg);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect(!cfg.fastEligible, 0)) {
        if (block == 0U) {
            Pct2BRunColdAll(sGm, zGm, qGm, meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF);
        }
        return;
    }
    QscPct2BTreeReduceAndThresh(cfg);
    if (cfg.C == 1U) {
        QscPct2BExtractBucketsC1(cfg.N);
    } else {
        QscPct2BExtractBucketsMulti(cfg);
    }
    QscPct2BSortBucketsAndCalib(cfg, invDenomHi, w0mF, w1mF);
    QscPct2BEncodeTile(sGm, zGm, qGm, cfg, block, activeBlk);
    QscPct2BCheckFallback(sGm, zGm, qGm, cfg, meta1, meta2, invDenomHi, w0mF, w1mF, qLoF, oneMinusQHiF, block, activeBlk);
}

}  // namespace QuantV4
#endif

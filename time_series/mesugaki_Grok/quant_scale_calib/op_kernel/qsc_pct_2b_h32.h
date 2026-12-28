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

#include "qsc_pct_2b_fast.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct Pct2BH32Ub {
    static constexpr uint32_t X = 0x00000U;
    static constexpr uint32_t W0A = 0x08000U;
    static constexpr uint32_t HI_OFFS = 0x08000U;
    static constexpr uint32_t W0B = 0x0C100U;
    static constexpr uint32_t W1A = 0x10100U;
    static constexpr uint32_t LO_OFFS = 0x10100U;
    static constexpr uint32_t W1B = 0x14200U;
    static constexpr uint32_t FMIN0 = 0x16300U;
    static constexpr uint32_t FMAX0 = 0x17400U;
    static constexpr uint32_t W2 = 0x18000U;
    static constexpr uint32_t FMIN1 = 0x18500U;
    static constexpr uint32_t FMAX1 = 0x18E00U;
    static constexpr uint32_t OFFTBL = 0x1A000U;
    static constexpr uint32_t HI_VALS = 0x1C500U;
    static constexpr uint32_t LO_VALS = 0x1C900U;
    static constexpr uint32_t HI_CH = 0x1CE00U;
    static constexpr uint32_t LO_CH = 0x1D000U;
    static constexpr uint32_t HI_T = 0x1D200U;
    static constexpr uint32_t LO_T = 0x1D400U;
    static constexpr uint32_t BKT_WRK = 0x20400U;
    static constexpr uint32_t OUT = 0x20400U;
    static constexpr uint32_t G_MAX_RAW = 0x22500U;
    static constexpr uint32_t G_MAX_SRT = 0x23500U;
    static constexpr uint32_t BUCKETS = 0x25500U;
    static constexpr uint32_t GATHER_HI = 0x26500U;
    static constexpr uint32_t GATHER_LO = 0x26600U;
    static constexpr uint32_t G_OVF = 0x26700U;
    static constexpr uint32_t G_4 = 0x26800U;
    static constexpr uint32_t G_EXT = 0x26900U;
    static constexpr uint32_t BMASK = 0x26A00U;
    static constexpr uint32_t CMASK = 0x26C00U;
    static constexpr uint32_t OVF_MASK = 0x26E00U;
    static constexpr uint32_t CHMASK = 0x27000U;
    static constexpr uint32_t NMASK = 0x27400U;
    static constexpr uint32_t HM_SUB = 0x27600U;
    static constexpr uint32_t LM_SUB = 0x27A00U;
    static constexpr uint32_t SENT_HI = 0x28000U;
    static constexpr uint32_t SENT_LO = 0x28400U;
    static constexpr uint32_t SENT_BKT = 0x28800U;
    static constexpr uint32_t OVF_VEC = 0x28900U;
    static constexpr uint32_t GMAX_V = 0x28A00U;
    static constexpr uint32_t NTLO = 0x28D00U;
    static constexpr uint32_t DENOM = 0x28E00U;
    static constexpr uint32_t SCALE = 0x29000U;
    static constexpr uint32_t ZPI = 0x29100U;
    static constexpr uint32_t INV = 0x29300U;
    static constexpr uint32_t INV_PACK = 0x29500U;
    static constexpr uint32_t AB4 = 0x29600U;
    static constexpr uint32_t T4 = 0x29700U;
    static constexpr uint32_t T0 = 0x29900U;
    static constexpr uint32_t T1 = 0x29A00U;
    static constexpr uint32_t RAD = 0x29B00U;
    static constexpr uint32_t FINAL_OK = 0x29C00U;
    static constexpr uint32_t TMP_OK = 0x29D00U;
    static constexpr uint32_t HIGH60 = 0x29E00U;
    static constexpr uint32_t SAVED = 0x29F00U;
    static constexpr uint32_t PACK = 0x2A500U;
    static constexpr uint32_t THI = 0x2A900U;
    static constexpr uint32_t TLO = 0x2AB00U;
};

QSC_INLINE void QscPct2BH32WriteQuadPair(__ubuf__ uint64_t* p, uint32_t baseOff, bool dup)
{
    uint64_t v0 = static_cast<uint64_t>(baseOff) | (static_cast<uint64_t>(baseOff + 256U) << 32);
    uint64_t v1 = static_cast<uint64_t>(baseOff + 512U) | (static_cast<uint64_t>(baseOff + 768U) << 32);
    p[0] = v0;
    p[1] = v1;
    if (dup) {
        p[2] = v0;
        p[3] = v1;
    }
}

QUANT_NOINLINE void Pct2BH32ColdFromUb(uint32_t block)
{
    pipe_barrier(PIPE_MTE3);
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(Pct2BH32Ub::SAVED));
    volatile __ubuf__ float* svF = reinterpret_cast<volatile __ubuf__ float*>(static_cast<uint64_t>(Pct2BH32Ub::SAVED + 32U));
    GM_ADDR sC = reinterpret_cast<GM_ADDR>(svU[0]);
    GM_ADDR zC = reinterpret_cast<GM_ADDR>(svU[1]);
    GM_ADDR qC = reinterpret_cast<GM_ADDR>(svU[2]);
    uint64_t mC = svU[3];
    float invC = svF[0]; float w0C = svF[1]; float w1C = svF[2];
    uint32_t rC = ((mC & 1ULL) != 0ULL) ? 2048U : 1024U;
    uint32_t k0C = static_cast<uint32_t>((mC >> 1) & 0xFFFULL);
    uint32_t k1C = static_cast<uint32_t>((mC >> 13) & 0xFFFULL);
    uint32_t lfC = static_cast<uint32_t>((mC >> 25) & 3ULL);
    uint64_t meta1 = static_cast<uint64_t>(rC) | (4ULL << 16) | (static_cast<uint64_t>(k0C) << 24) |
                     (static_cast<uint64_t>(k1C) << 40) | (static_cast<uint64_t>(lfC) << 56);
    uint64_t meta2 = ((mC >> 27) & 0xFFFFULL);
    uint32_t k1bC = (k1C + 1U < rC) ? (k1C + 1U) : k1C;
    float w0Full = ((lfC & 1U) != 0U) ? w0C : (1.0f - w0C);
    float w1Rem = ((lfC & 2U) != 0U) ? w1C : (1.0f - w1C);
    float nm1 = static_cast<float>(static_cast<int32_t>(rC - 1U));
    float qLoC = (static_cast<float>(static_cast<int32_t>(k0C)) + w0Full) / nm1;
    float omQHiC = (nm1 - (static_cast<float>(static_cast<int32_t>(k1bC)) - w1Rem)) / nm1;
    bool badHard = (UbU64<Pct2BH32Ub::NMASK>()[0] != ~0ULL) || ((UbU64<Pct2BH32Ub::OVF_MASK>()[0] & 0xFULL) != 0xFULL) ||
                   (((UbU64Dyn(Pct2BH32Ub::OVF_MASK + 192U)[0] & UbU64Dyn(Pct2BH32Ub::OVF_MASK + 224U)[0]) & 0xFULL) != 0xFULL);
    if (badHard) {
        if (block == 0U) { Pct2BRunColdAll(sC, zC, qC, meta1, meta2, invC, w0C, w1C, qLoC, omQHiC); }
        return;
    }
    Pct2BRunCandOvf(sC, zC, qC, meta1, meta2, invC, w0C, w1C, qLoC, omQHiC, block, 4U);
}

QSC_INLINE void QscPct2BH32InitGatherTbls(uint64_t meta, uint32_t R)
{
    uint32_t k0 = static_cast<uint32_t>((meta >> 1) & 0xFFFULL);
    uint32_t k1 = static_cast<uint32_t>((meta >> 13) & 0xFFFULL);
    uint32_t k0b = (k0 + 1U < R) ? (k0 + 1U) : k0;
    uint32_t k1b = (k1 + 1U < R) ? (k1 + 1U) : k1;
    uint32_t hiB = (R - 1U - k1) << 3;
    uint32_t loB = 1024U + ((31U - k0b) << 3);
    QscPct2BH32WriteQuadPair(UbU64<Pct2BH32Ub::GATHER_HI>(), hiB, true);
    QscPct2BH32WriteQuadPair(UbU64<Pct2BH32Ub::GATHER_LO>(), loB, true);
    QscPct2BH32WriteQuadPair(UbU64<Pct2BH32Ub::G_4>(), hiB, false);
    QscPct2BH32WriteQuadPair(UbU64<Pct2BH32Ub::G_4>() + 4, (R - 1U - k1b) << 3, false);
    QscPct2BH32WriteQuadPair(UbU64<Pct2BH32Ub::G_4>() + 8, 1024U + (k0 << 3), false);
    QscPct2BH32WriteQuadPair(UbU64<Pct2BH32Ub::G_4>() + 12, 1024U + (k0b << 3), false);
    __ubuf__ uint64_t* ovP = UbU64<Pct2BH32Ub::G_OVF>();
    ovP[0] = 0x0000048000000080ULL; ovP[1] = 0x00000C8000000880ULL;
    ovP[2] = 0x0000148000001080ULL; ovP[3] = 0x00001C8000001880ULL;
    __ubuf__ uint64_t* exP = UbU64<Pct2BH32Ub::G_EXT>();
    exP[0] = 0x0000010000000000ULL; exP[1] = 0x0000030000000200ULL;
    exP[4] = 0x000005F8000004F8ULL; exP[5] = 0x000007F8000006F8ULL;
    __ubuf__ uint64_t* pkP = UbU64<Pct2BH32Ub::PACK>();
    pkP[0] = 0x0000000400000000ULL; pkP[1] = 0x0000000C00000008ULL;
    pkP[2] = 0x0000000400000000ULL; pkP[3] = 0x0000000C00000008ULL;
    __ubuf__ uint64_t* otP = UbU64<Pct2BH32Ub::OFFTBL>();
    otP[0] = 0x0000000400000000ULL; otP[1] = 0x0000000C00000008ULL;
    otP[2] = 0x0000001400000010ULL; otP[3] = 0x0000001C00000018ULL;
    UbU64<Pct2BH32Ub::HIGH60>()[0] = ~0xFULL;
}

QSC_INLINE void QscPct2BH32InitTables(
    GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm, uint64_t meta, uint32_t R,
    float invDenomHi, float w0mF, float w1mF,
    volatile __ubuf__ uint64_t*& svU, volatile __ubuf__ float*& svF)
{
    svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(Pct2BH32Ub::SAVED));
    svF = reinterpret_cast<volatile __ubuf__ float*>(static_cast<uint64_t>(Pct2BH32Ub::SAVED + 32U));
    svU[0] = reinterpret_cast<uint64_t>(sGm);
    svU[1] = reinterpret_cast<uint64_t>(zGm);
    svU[2] = reinterpret_cast<uint64_t>(qGm);
    svU[3] = meta;
    svF[0] = invDenomHi;
    svF[1] = w0mF;
    svF[2] = w1mF;
    vector_dup(UbF32<Pct2BH32Ub::DENOM>(), static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((meta >> 35) & 0xFFULL))), 1, 1, 1, 8, 0);
    vector_dup(UbI32<Pct2BH32Ub::ZPI>(), 0, 1, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BH32Ub::G_4>(), 0U, 2, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BH32Ub::SENT_HI>(), 0xFF7FFFFFU, 4, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BH32Ub::SENT_LO>(), 0x7F7FFFFFU, 4, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BH32Ub::T0>(), 12U, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vector_dup(UbU32<Pct2BH32Ub::SENT_BKT>(), 0xFF7FFFFFU, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0xFFFFFFFF00000000ULL);
    vector_dup(UbU32<Pct2BH32Ub::SENT_BKT>(), 0x7FC00000U, 1, 1, 1, 8, 0);
    SetFullMaskFast();
    for (uint32_t c = 0U; c < 4U; ++c) {
        vector_dup(UbU32Dyn(Pct2BH32Ub::CHMASK + (c << 8)), 0x11111111U << c, 1, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
    vor(UbU16<Pct2BH32Ub::BKT_WRK>(), UbU16<Pct2BH32Ub::SENT_BKT>(), UbU16<Pct2BH32Ub::SENT_BKT>(), 8, 1, 1, 1, 32, 0, 0);
    QscPct2BH32InitGatherTbls(meta, R);
}

QSC_INLINE void QscPct2BH32ExpandTbls()
{
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(0x0000FFFFFFFFFFFFULL, ~0ULL);
    vor(UbU16Dyn(Pct2BH32Ub::GATHER_HI + 32U), UbU16<Pct2BH32Ub::GATHER_HI>(), UbU16<Pct2BH32Ub::GATHER_HI>(), 3, 1, 0, 0, 8, 8, 8);
    vor(UbU16Dyn(Pct2BH32Ub::PACK + 32U), UbU16<Pct2BH32Ub::PACK>(), UbU16<Pct2BH32Ub::PACK>(), 1, 1, 0, 0, 8, 0, 0);
    set_vector_mask(0ULL, 0xFFULL);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + 32U), UbI32<Pct2BH32Ub::OFFTBL>(), 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + 64U), UbI32<Pct2BH32Ub::OFFTBL>(), 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + 128U), UbI32<Pct2BH32Ub::OFFTBL>(), 128, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    SetFullMaskFast();
}

QSC_INLINE void QscPct2BH32BuildTree(uint32_t lvl2Vecs)
{
    QscPct2BH32ExpandTbls();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint8_t s1 = static_cast<uint8_t>(lvl2Vecs << 1);
    uint8_t s2 = static_cast<uint8_t>(lvl2Vecs);
    vmin(UbF32<Pct2BH32Ub::W0A>(), UbF32<Pct2BH32Ub::X>(), UbF32Dyn(Pct2BH32Ub::X + 256U), s1, 1, 1, 1, 8, 16, 16);
    vmax(UbF32<Pct2BH32Ub::W1A>(), UbF32<Pct2BH32Ub::X>(), UbF32Dyn(Pct2BH32Ub::X + 256U), s1, 1, 1, 1, 8, 16, 16);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + 256U), UbI32<Pct2BH32Ub::OFFTBL>(), 1024, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(UbF32<Pct2BH32Ub::W0B>(), UbF32<Pct2BH32Ub::W0A>(), UbF32Dyn(Pct2BH32Ub::W0A + 256U), s2, 1, 1, 1, 8, 16, 16);
    vmax(UbF32<Pct2BH32Ub::W1B>(), UbF32<Pct2BH32Ub::W1A>(), UbF32Dyn(Pct2BH32Ub::W1A + 256U), s2, 1, 1, 1, 8, 16, 16);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + 512U), UbI32<Pct2BH32Ub::OFFTBL>(), 2048, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t curMin = Pct2BH32Ub::W0B;
    uint32_t curMax = Pct2BH32Ub::W1B;
    uint32_t tblOff = 1024U;
    uint8_t tblRep = 4;
    if (lvl2Vecs == 32U) {
        vmin(UbF32<Pct2BH32Ub::FMIN0>(), UbF32<Pct2BH32Ub::W0B>(), UbF32Dyn(Pct2BH32Ub::W0B + 256U), 16, 1, 1, 1, 8, 16, 16);
        vmax(UbF32<Pct2BH32Ub::FMAX0>(), UbF32<Pct2BH32Ub::W1B>(), UbF32Dyn(Pct2BH32Ub::W1B + 256U), 16, 1, 1, 1, 8, 16, 16);
        vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + tblOff), UbI32<Pct2BH32Ub::OFFTBL>(), static_cast<int32_t>(tblOff << 2), tblRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        curMin = Pct2BH32Ub::FMIN0;
        curMax = Pct2BH32Ub::FMAX0;
        tblOff <<= 1;
        tblRep <<= 1;
    }
    vmin(UbF32<Pct2BH32Ub::FMIN1>(), UbF32Dyn(curMin), UbF32Dyn(curMin + 256U), 8, 1, 1, 1, 8, 16, 16);
    vmax(UbF32<Pct2BH32Ub::FMAX1>(), UbF32Dyn(curMax), UbF32Dyn(curMax + 256U), 8, 1, 1, 1, 8, 16, 16);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + tblOff), UbI32<Pct2BH32Ub::OFFTBL>(), static_cast<int32_t>(tblOff << 2), tblRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    tblOff <<= 1;
    tblRep <<= 1;
    vmin(UbF32<Pct2BH32Ub::FMIN0>(), UbF32<Pct2BH32Ub::FMIN1>(), UbF32Dyn(Pct2BH32Ub::FMIN1 + 256U), 4, 1, 1, 1, 8, 16, 16);
    vmax(UbF32<Pct2BH32Ub::FMAX0>(), UbF32<Pct2BH32Ub::FMAX1>(), UbF32Dyn(Pct2BH32Ub::FMAX1 + 256U), 4, 1, 1, 1, 8, 16, 16);
    vadds(UbI32Dyn(Pct2BH32Ub::OFFTBL + tblOff), UbI32<Pct2BH32Ub::OFFTBL>(), static_cast<int32_t>(tblOff << 2), tblRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(UbF32<Pct2BH32Ub::FMIN1>(), UbF32<Pct2BH32Ub::FMIN0>(), UbF32Dyn(Pct2BH32Ub::FMIN0 + 256U), 2, 1, 1, 1, 8, 16, 16);
    vmax(UbF32<Pct2BH32Ub::FMAX1>(), UbF32<Pct2BH32Ub::FMAX0>(), UbF32Dyn(Pct2BH32Ub::FMAX0 + 256U), 2, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BH32FilterCand(uint32_t lvl2Vecs)
{
    uint8_t s2 = static_cast<uint8_t>(lvl2Vecs);
    vmin(UbF32<Pct2BH32Ub::OVF_VEC>(), UbF32<Pct2BH32Ub::FMIN1>(), UbF32Dyn(Pct2BH32Ub::FMIN1 + 256U), 1, 1, 1, 1, 8, 8, 8);
    set_mask_count();
    set_vector_mask(0ULL, 128ULL);
    for (uint32_t c = 0U; c < 4U; ++c) {
        uint32_t mOff = Pct2BH32Ub::CHMASK + (c << 8);
        vreducev2(UbU32Dyn(Pct2BH32Ub::G_MAX_RAW + (c << 7)), UbU32<Pct2BH32Ub::FMAX1>(), UbU32Dyn(mOff), 1, 1, 0, 8, 0);
        vreducev2(UbU32Dyn(Pct2BH32Ub::G_MAX_RAW + 512U + (c << 7)), UbU32<Pct2BH32Ub::FMIN1>(), UbU32Dyn(mOff), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    SetFullMask();
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8<Pct2BH32Ub::NMASK>(), UbF32<Pct2BH32Ub::OVF_VEC>(), UbF32<Pct2BH32Ub::OVF_VEC>(), 1, 1, 1, 1, 8, 8, 8);
    vbitsort(UbF32Dyn(Pct2BH32Ub::G_MAX_SRT), UbF32Dyn(Pct2BH32Ub::G_MAX_RAW), UbU32Dyn(Pct2BH32Ub::G_MAX_RAW), 8);
    pipe_barrier(PIPE_V);
    vgather(UbU32<Pct2BH32Ub::THI>(), UbU32<Pct2BH32Ub::GATHER_HI>(), Pct2BH32Ub::G_MAX_SRT, 8U, 1);
    vgather(UbU32<Pct2BH32Ub::TLO>(), UbU32<Pct2BH32Ub::GATHER_LO>(), Pct2BH32Ub::G_MAX_SRT, 8U, 1);
    vgather(UbU32<Pct2BH32Ub::GMAX_V>(), UbU32<Pct2BH32Ub::G_EXT>(), Pct2BH32Ub::G_MAX_SRT, 8U, 1);
    pipe_barrier(PIPE_V);
    vcmpv_le(UbU8<Pct2BH32Ub::OVF_MASK>(), UbF32<Pct2BH32Ub::TLO>(), UbF32<Pct2BH32Ub::THI>(), 1, 1, 1, 1, 8, 8, 8);
    vcmpv_gt(UbU8<Pct2BH32Ub::BMASK>(), UbF32<Pct2BH32Ub::W1B>(), UbF32<Pct2BH32Ub::THI>(), s2, 1, 1, 1, 8, 8, 0);
    vcmpv_lt(UbU8<Pct2BH32Ub::CMASK>(), UbF32<Pct2BH32Ub::W0B>(), UbF32<Pct2BH32Ub::TLO>(), s2, 1, 1, 1, 8, 8, 0);
    vector_dup(UbU32<Pct2BH32Ub::HI_OFFS>(), Pct2BH32Ub::SENT_HI, 2, 1, 1, 8, 0);
    vector_dup(UbU32<Pct2BH32Ub::LO_OFFS>(), Pct2BH32Ub::SENT_LO, 2, 1, 1, 8, 0);
    vmuls(UbF32<Pct2BH32Ub::NTLO>(), UbF32<Pct2BH32Ub::TLO>(), -1.0f, 1, 1, 1, 8, 8);
    vabs(UbF32<Pct2BH32Ub::GMAX_V>(), UbF32<Pct2BH32Ub::GMAX_V>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(lvl2Vecs << 6));
    vreducev2(UbU32<Pct2BH32Ub::HI_OFFS>(), UbU32<Pct2BH32Ub::OFFTBL>(), UbU32<Pct2BH32Ub::BMASK>(), 1, 1, 0, 8, 0);
    vreducev2(UbU32<Pct2BH32Ub::LO_OFFS>(), UbU32<Pct2BH32Ub::OFFTBL>(), UbU32<Pct2BH32Ub::CMASK>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    SetFullMask();
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BH32GatherBuckets()
{
    vcmpvs_eq(UbU8Dyn(Pct2BH32Ub::OVF_MASK + 64U), UbI32Dyn(Pct2BH32Ub::HI_OFFS + 256U), static_cast<int32_t>(Pct2BH32Ub::SENT_HI), 1, 1, 1, 8, 8);
    vcmpvs_eq(UbU8Dyn(Pct2BH32Ub::OVF_MASK + 96U), UbI32Dyn(Pct2BH32Ub::LO_OFFS + 256U), static_cast<int32_t>(Pct2BH32Ub::SENT_LO), 1, 1, 1, 8, 8);
    vand(UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::NMASK>(), UbU16<Pct2BH32Ub::OVF_MASK>(), 1, 1, 1, 1, 8, 8, 8);
    for (uint32_t k = 0U; k < 4U; ++k) {
        vgather(UbU32Dyn(Pct2BH32Ub::HI_VALS + (k << 8)), UbU32<Pct2BH32Ub::HI_OFFS>(), k << 8, 8U, 1);
        vgather(UbU32Dyn(Pct2BH32Ub::LO_VALS + (k << 8)), UbU32<Pct2BH32Ub::LO_OFFS>(), k << 8, 8U, 1);
    }
    vand(UbU16<Pct2BH32Ub::HI_CH>(), UbU16<Pct2BH32Ub::HI_OFFS>(), UbU16<Pct2BH32Ub::T0>(), 1, 1, 1, 1, 8, 8, 8);
    vand(UbU16<Pct2BH32Ub::LO_CH>(), UbU16<Pct2BH32Ub::LO_OFFS>(), UbU16<Pct2BH32Ub::T0>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<Pct2BH32Ub::TMP_OK>(), UbU16Dyn(Pct2BH32Ub::OVF_MASK + 64U), UbU16Dyn(Pct2BH32Ub::OVF_MASK + 96U), 1, 1, 1, 1, 8, 8, 8);
    vgather(UbU32<Pct2BH32Ub::HI_T>(), UbU32<Pct2BH32Ub::HI_CH>(), Pct2BH32Ub::THI, 8U, 1);
    vgather(UbU32<Pct2BH32Ub::LO_T>(), UbU32<Pct2BH32Ub::LO_CH>(), Pct2BH32Ub::TLO, 8U, 1);
    for (uint32_t c = 0U; c < 4U; ++c) {
        vcmpvs_eq(UbU8Dyn(Pct2BH32Ub::HM_SUB + 64U + (c << 6)), UbI32<Pct2BH32Ub::HI_CH>(), static_cast<int32_t>(c << 2), 4, 1, 1, 8, 0);
        vcmpvs_eq(UbU8Dyn(Pct2BH32Ub::LM_SUB + 64U + (c << 6)), UbI32<Pct2BH32Ub::LO_CH>(), static_cast<int32_t>(c << 2), 4, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
    vand(UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::TMP_OK>(), 1, 1, 1, 1, 8, 8, 8);
    vcmpv_gt(UbU8<Pct2BH32Ub::HM_SUB>(), UbF32<Pct2BH32Ub::HI_VALS>(), UbF32<Pct2BH32Ub::HI_T>(), 4, 1, 1, 1, 8, 8, 0);
    vcmpv_lt(UbU8<Pct2BH32Ub::LM_SUB>(), UbF32<Pct2BH32Ub::LO_VALS>(), UbF32<Pct2BH32Ub::LO_T>(), 4, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2BH32Ub::LO_VALS>(), UbF32<Pct2BH32Ub::LO_VALS>(), -1.0f, 4, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0xFFFFULL);
    for (uint32_t c = 0U; c < 4U; ++c) {
        vand(UbU16Dyn(Pct2BH32Ub::HM_SUB + 64U + (c << 6)), UbU16Dyn(Pct2BH32Ub::HM_SUB + 64U + (c << 6)), UbU16<Pct2BH32Ub::HM_SUB>(), 1, 1, 1, 1, 8, 8, 8);
        vand(UbU16Dyn(Pct2BH32Ub::LM_SUB + 64U + (c << 6)), UbU16Dyn(Pct2BH32Ub::LM_SUB + 64U + (c << 6)), UbU16<Pct2BH32Ub::LM_SUB>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, 256ULL);
    for (uint32_t c = 0U; c < 4U; ++c) {
        vreducev2(UbU32Dyn(Pct2BH32Ub::BKT_WRK + (c << 10)), UbU32<Pct2BH32Ub::HI_VALS>(), UbU32Dyn(Pct2BH32Ub::HM_SUB + 64U + (c << 6)), 1, 1, 0, 8, 0);
        vreducev2(UbU32Dyn(Pct2BH32Ub::BKT_WRK + 4096U + (c << 10)), UbU32<Pct2BH32Ub::LO_VALS>(), UbU32Dyn(Pct2BH32Ub::LM_SUB + 64U + (c << 6)), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    SetFullMask();
    pipe_barrier(PIPE_V);
    vgather(UbU32<Pct2BH32Ub::OVF_VEC>(), UbU32<Pct2BH32Ub::G_OVF>(), Pct2BH32Ub::BKT_WRK, 8U, 1);
    set_vector_mask(0ULL, ~0ULL);
    vor(UbU16<Pct2BH32Ub::BUCKETS>(), UbU16<Pct2BH32Ub::BKT_WRK>(), UbU16<Pct2BH32Ub::BKT_WRK>(), 8, 1, 1, 1, 4, 32, 32);
    SetFullMaskFast();
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BH32SortAndClampAB4()
{
    vcmpv_eq(UbU8Dyn(Pct2BH32Ub::OVF_MASK + 128U), UbF32<Pct2BH32Ub::OVF_VEC>(), UbF32<Pct2BH32Ub::OVF_VEC>(), 1, 1, 1, 1, 8, 8, 8);
    vbitsort(UbF32Dyn(Pct2BH32Ub::G_MAX_SRT), UbF32<Pct2BH32Ub::BUCKETS>(), UbU32<Pct2BH32Ub::BUCKETS>(), 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vor(UbU16<Pct2BH32Ub::T4>(), UbU16<Pct2BH32Ub::THI>(), UbU16<Pct2BH32Ub::THI>(), 1, 1, 1, 1, 8, 8, 8);
    vor(UbU16Dyn(Pct2BH32Ub::T4 + 64U), UbU16<Pct2BH32Ub::NTLO>(), UbU16<Pct2BH32Ub::NTLO>(), 1, 1, 1, 1, 8, 8, 8);
    SetFullMaskFast();
    vnot(UbU16<Pct2BH32Ub::TMP_OK>(), UbU16Dyn(Pct2BH32Ub::OVF_MASK + 128U), 1, 1, 1, 8, 8);
    vgather(UbU32<Pct2BH32Ub::AB4>(), UbU32<Pct2BH32Ub::G_4>(), Pct2BH32Ub::G_MAX_SRT, 8U, 1);
    pipe_barrier(PIPE_V);
    vand(UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::TMP_OK>(), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2BH32Ub::AB4>(), UbF32<Pct2BH32Ub::AB4>(), UbF32<Pct2BH32Ub::T4>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BH32LerpCalib(
    volatile __ubuf__ uint64_t* svU, volatile __ubuf__ float* svF,
    uint32_t& blockOut, int32_t& qminOut, int32_t& qmaxOut)
{
    QscPct2BH32SortAndClampAB4();
    uint64_t mLate = svU[3];
    uint32_t lerpFlags = static_cast<uint32_t>((mLate >> 25) & 3ULL);
    qminOut = static_cast<int32_t>(static_cast<int8_t>((mLate >> 27) & 0xFFULL));
    qmaxOut = static_cast<int32_t>(static_cast<int8_t>((mLate >> 35) & 0xFFULL));
    float invDL = svF[0];
    float w0L = svF[1];
    float w1L = svF[2];
    set_vector_mask(0ULL, 0xFULL);
    vsub(UbF32<Pct2BH32Ub::T1>(), UbF32Dyn(Pct2BH32Ub::AB4 + 32U), UbF32<Pct2BH32Ub::AB4>(), 1, 1, 1, 1, 8, 8, 8);
    vsub(UbF32<Pct2BH32Ub::T0>(), UbF32Dyn(Pct2BH32Ub::AB4 + 96U), UbF32Dyn(Pct2BH32Ub::AB4 + 64U), 1, 1, 1, 1, 8, 8, 8);
    vmax(UbF32<Pct2BH32Ub::GMAX_V>(), UbF32<Pct2BH32Ub::GMAX_V>(), UbF32Dyn(Pct2BH32Ub::GMAX_V + 32U), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(UbF32<Pct2BH32Ub::T1>(), UbF32<Pct2BH32Ub::T1>(), w1L, 1, 1, 1, 8, 8);
    vmuls(UbF32<Pct2BH32Ub::T0>(), UbF32<Pct2BH32Ub::T0>(), w0L, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if ((lerpFlags & 2U) != 0U) { vsub(UbF32<Pct2BH32Ub::T1>(), UbF32Dyn(Pct2BH32Ub::AB4 + 32U), UbF32<Pct2BH32Ub::T1>(), 1, 1, 1, 1, 8, 8, 8); }
    else { vadd(UbF32<Pct2BH32Ub::T1>(), UbF32<Pct2BH32Ub::AB4>(), UbF32<Pct2BH32Ub::T1>(), 1, 1, 1, 1, 8, 8, 8); }
    if ((lerpFlags & 1U) != 0U) { vadd(UbF32<Pct2BH32Ub::RAD>(), UbF32Dyn(Pct2BH32Ub::AB4 + 64U), UbF32<Pct2BH32Ub::T0>(), 1, 1, 1, 1, 8, 8, 8); }
    else { vsub(UbF32<Pct2BH32Ub::RAD>(), UbF32Dyn(Pct2BH32Ub::AB4 + 96U), UbF32<Pct2BH32Ub::T0>(), 1, 1, 1, 1, 8, 8, 8); }
    pipe_barrier(PIPE_V);
    vabs(UbF32<Pct2BH32Ub::RAD>(), UbF32<Pct2BH32Ub::RAD>(), 1, 1, 1, 8, 8);
    vabs(UbF32<Pct2BH32Ub::T1>(), UbF32<Pct2BH32Ub::T1>(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(UbF32<Pct2BH32Ub::RAD>(), UbF32<Pct2BH32Ub::RAD>(), UbF32<Pct2BH32Ub::T1>(), 1, 1, 1, 1, 8, 8, 8);
    SetFullMaskFast();
    pipe_barrier(PIPE_V);
    blockOut = static_cast<uint32_t>(get_block_idx());
    vmuls(UbF32<Pct2BH32Ub::SCALE>(), UbF32<Pct2BH32Ub::RAD>(), invDL, 1, 1, 1, 8, 8);
    vdiv(UbF32<Pct2BH32Ub::INV>(), UbF32<Pct2BH32Ub::DENOM>(), UbF32<Pct2BH32Ub::RAD>(), 1, 1, 1, 1, 8, 8, 8);
    vmuls(UbF32<Pct2BH32Ub::T0>(), UbF32<Pct2BH32Ub::RAD>(), 400.0f, 1, 1, 1, 8, 8);
    vcmpvs_gt(UbU8Dyn(Pct2BH32Ub::OVF_MASK + 192U), UbF32<Pct2BH32Ub::RAD>(), static_cast<float>(TINY_THRESH), 1, 1, 1, 8, 8);
    vcmpvs_lt(UbU8Dyn(Pct2BH32Ub::OVF_MASK + 224U), UbF32<Pct2BH32Ub::RAD>(), 1.0e35f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

QSC_INLINE void QscPct2BH32Encode(
    volatile __ubuf__ uint64_t* svU, uint32_t N, uint32_t block, int32_t qmin, int32_t qmax)
{
    if (block == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<GM_ADDR>(svU[0]), UbF32<Pct2BH32Ub::SCALE>(), 0, 1, 16, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<GM_ADDR>(svU[1]), UbI32<Pct2BH32Ub::ZPI>(), 0, 1, 16, 0, 0, 0, 0);
    }
    vcmpv_lt(UbU8Dyn(Pct2BH32Ub::OVF_MASK + 160U), UbF32<Pct2BH32Ub::GMAX_V>(), UbF32<Pct2BH32Ub::T0>(), 1, 1, 1, 1, 8, 8, 8);
    vand(UbU16<Pct2BH32Ub::TMP_OK>(), UbU16Dyn(Pct2BH32Ub::OVF_MASK + 192U), UbU16Dyn(Pct2BH32Ub::OVF_MASK + 224U), 1, 1, 1, 1, 8, 8, 8);
    vgather(UbU32<Pct2BH32Ub::INV_PACK>(), UbU32<Pct2BH32Ub::PACK>(), Pct2BH32Ub::INV, 8U, 1);
    pipe_barrier(PIPE_V);
    uint32_t qCount = N >> 2;
    uint32_t qStart = block * qCount;
    uint8_t qReps = static_cast<uint8_t>(qCount >> 6);
    uint8_t qReps16 = static_cast<uint8_t>(qCount >> 7);
    bool needClamp = (qmin != -128) || (qmax != 127);
    if (__builtin_expect(!needClamp, 1)) {
        vand(UbU16<Pct2BH32Ub::TMP_OK>(), UbU16<Pct2BH32Ub::TMP_OK>(), UbU16Dyn(Pct2BH32Ub::OVF_MASK + 160U), 1, 1, 1, 1, 8, 8, 8);
    }
    vmul(UbF32<Pct2BH32Ub::W2>(), UbF32Dyn(Pct2BH32Ub::X + (qStart << 2)), UbF32<Pct2BH32Ub::INV_PACK>(), qReps, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(needClamp, 0)) {
        vmaxs(UbF32<Pct2BH32Ub::W1A>(), UbF32<Pct2BH32Ub::W2>(), static_cast<float>(qmin), qReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(UbF32<Pct2BH32Ub::W2>(), UbF32<Pct2BH32Ub::W1A>(), static_cast<float>(qmax), qReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vor(UbU16<Pct2BH32Ub::TMP_OK>(), UbU16<Pct2BH32Ub::TMP_OK>(), UbU16<Pct2BH32Ub::HIGH60>(), 1, 1, 1, 1, 8, 8, 8);
    vconv_f322f16o(UbF16<Pct2BH32Ub::W1A>(), UbF32<Pct2BH32Ub::W2>(), qReps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::FINAL_OK>(), UbU16<Pct2BH32Ub::TMP_OK>(), 1, 1, 1, 1, 8, 8, 8);
    vconv_f162s8r(UbI8<Pct2BH32Ub::OUT>(), UbF16<Pct2BH32Ub::W1A>(), qReps16, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t*>(svU[2]) + qStart, UbI8<Pct2BH32Ub::OUT>(), 0, 1, static_cast<uint16_t>(qCount >> 5), 0, 0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(UbU64<Pct2BH32Ub::FINAL_OK>()[0] == ~0ULL, 1)) {
        return;
    }
    Pct2BH32ColdFromUb(block);
}

QSC_INLINE void QuantPct2BH32S4Body(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t meta, float invDenomHi, float w0mF, float w1mF)
{
    uint32_t R = ((meta & 1ULL) != 0ULL) ? 2048U : 1024U;
    uint32_t N = R << 2;
    copy_gm_to_ubuf(UbF32<Pct2BH32Ub::X>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(xGm)),
                    0, 1, static_cast<uint16_t>(N >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    AscendC::ICachePreLoad(2);
    SetFullMask();
    volatile __ubuf__ uint64_t* svU = nullptr;
    volatile __ubuf__ float* svF = nullptr;
    QscPct2BH32InitTables(sGm, zGm, qGm, meta, R, invDenomHi, w0mF, w1mF, svU, svF);
    uint32_t lvl2Vecs = R >> 6;
    QscPct2BH32BuildTree(lvl2Vecs);
    QscPct2BH32FilterCand(lvl2Vecs);
    QscPct2BH32GatherBuckets();
    uint32_t block = 0U;
    int32_t qmin = 0;
    int32_t qmax = 0;
    QscPct2BH32LerpCalib(svU, svF, block, qmin, qmax);
    QscPct2BH32Encode(svU, N, block, qmin, qmax);
}

}  // namespace QuantV4
#endif

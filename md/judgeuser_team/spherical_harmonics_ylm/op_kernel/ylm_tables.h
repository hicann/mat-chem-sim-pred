/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "ylm_common.h"

namespace NsSphericalHarmonicsYlm {

constexpr void Pack16To4U64(uint64_t* dst, const uint32_t* tmp)
{
    for (uint32_t k = 0U; k < 4U; ++k) {
        dst[k] = Pack4U16(tmp[4U * k], tmp[4U * k + 1U], tmp[4U * k + 2U], tmp[4U * k + 3U]);
    }
}

constexpr void FillInterleavedDstVa(uint64_t* dst, uint32_t blkBase)
{
    uint32_t tmp[16] = {};
    for (uint32_t g = 0U; g < 8U; ++g) {
        tmp[2U * g] = blkBase + 2U * g;
        tmp[2U * g + 1U] = blkBase + 2U * (g + 8U);
    }
    Pack16To4U64(dst, tmp);
    for (uint32_t g = 0U; g < 8U; ++g) {
        tmp[2U * g] = blkBase + 2U * g + 1U;
        tmp[2U * g + 1U] = blkBase + 2U * (g + 8U) + 1U;
    }
    Pack16To4U64(dst + 4U, tmp);
}

constexpr void FillLinearSrcVa(uint64_t* dst, uint32_t baseByte, uint32_t strideByte)
{
    uint32_t tmp[16] = {};
    for (uint32_t grp = 0U; grp < 2U; ++grp) {
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t sb = (baseByte + (grp * 8U + j) * strideByte) >> 5U;
            tmp[j] = sb;
            tmp[j + 8U] = sb + 1U;
        }
        Pack16To4U64(dst + grp * 4U, tmp);
    }
}

constexpr void FillTableSrcVa(uint64_t* dst, const uint32_t* chOff, uint32_t nGroups)
{
    uint32_t tmp[16] = {};
    for (uint32_t grp = 0U; grp < nGroups; ++grp) {
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t sb = chOff[grp * 8U + j] >> 5U;
            tmp[j] = sb;
            tmp[j + 8U] = sb + 1U;
        }
        Pack16To4U64(dst + grp * 4U, tmp);
    }
}

constexpr void FillMask68Block(uint32_t* dst)
{
    for (uint32_t i = 0U; i < 8U; ++i) {
        dst[i] = 0x01FFFFFFU;
    }
    dst[8U] = 0xFFFF0000U;
    for (uint32_t i = 9U; i < 16U; ++i) {
        dst[i] = 0xFFFF01FFU;
    }
    dst[16U] = 0x000001FFU;
}

constexpr uint32_t kTiny16L2TmpBase = 640U;
constexpr uint32_t kTiny16L2Base = 3072U;

struct Tiny16L2Tbl { uint64_t va[16]; };
constexpr Tiny16L2Tbl MakeTiny16L2Tbl()
{
    Tiny16L2Tbl t{};
    constexpr uint32_t kB = kTiny16L2Base;
    constexpr uint32_t ch[16] = {
        kB + 15U * 64U, kB + 1U * 64U, kB + 2U * 64U, kB + 0U * 64U,
        kB + 11U * 64U, kB + 7U * 64U, kB + 12U * 64U, kB + 8U * 64U,
        kB + 10U * 64U, kB + 1U * 64U, kB + 2U * 64U, kB + 0U * 64U,
        kB + 11U * 64U, kB + 7U * 64U, kB + 12U * 64U, kB + 8U * 64U
    };
    FillInterleavedDstVa(t.va, kTiny16L2TmpBase >> 5U);
    FillTableSrcVa(t.va + 8U, ch, 2U);
    return t;
}
static const __gm__ Tiny16L2Tbl kTiny16L2Tbl __attribute__((aligned(512))) = MakeTiny16L2Tbl();

struct Tiny16L3Tbl { uint64_t va[16]; };
constexpr Tiny16L3Tbl MakeTiny16L3Tbl()
{
    Tiny16L3Tbl t{};
    constexpr uint32_t kB = 3072U;
    constexpr uint32_t ch[16] = {
        kB + 15U * 64U, kB + 1U * 64U, kB + 2U * 64U, kB + 0U * 64U,
        kB + 11U * 64U, kB + 7U * 64U, kB + 12U * 64U, kB + 8U * 64U,
        kB + 10U * 64U, kB + 17U * 64U, kB + 19U * 64U, kB + 21U * 64U,
        kB + 22U * 64U, kB + 20U * 64U, kB + 18U * 64U, kB + 16U * 64U
    };
    FillInterleavedDstVa(t.va, 0U);
    FillTableSrcVa(t.va + 8U, ch, 2U);
    return t;
}
static const __gm__ Tiny16L3Tbl kTiny16L3Tbl __attribute__((aligned(512))) = MakeTiny16L3Tbl();

struct Tiny16L4Tbl { uint64_t va[32]; uint32_t mask68[32]; };
constexpr Tiny16L4Tbl MakeTiny16L4Tbl()
{
    Tiny16L4Tbl t{};
    constexpr uint32_t kTmpBlk = 2048U >> 5U;
    constexpr uint32_t kB = 7168U;
    constexpr uint32_t ch[32] = {
        kB + 31U * 64U, kB + 1U * 64U, kB + 2U * 64U, kB + 0U * 64U,
        kB + 11U * 64U, kB + 8U * 64U, kB + 12U * 64U, kB + 7U * 64U,
        kB + 10U * 64U, kB + 17U * 64U, kB + 19U * 64U, kB + 21U * 64U,
        kB + 22U * 64U, kB + 20U * 64U, kB + 18U * 64U, kB + 16U * 64U,
        kB + 23U * 64U, kB + 43U * 64U, kB + 37U * 64U, kB + 35U * 64U,
        kB + 25U * 64U, kB + 34U * 64U, kB + 36U * 64U, kB + 42U * 64U,
        kB + 24U * 64U, kB + 0U * 64U, kB + 1U * 64U, kB + 2U * 64U,
        kB + 7U * 64U, kB + 10U * 64U, kB + 11U * 64U, kB + 12U * 64U
    };
    uint32_t tmp[16] = {};
    for (uint32_t grp = 0U; grp < 4U; ++grp) {
        for (uint32_t g = 0U; g < 8U; ++g) {
            tmp[2U * g] = kTmpBlk + 4U * g + grp;
            tmp[2U * g + 1U] = kTmpBlk + 34U + 4U * g + grp;
        }
        Pack16To4U64(t.va + grp * 4U, tmp);
    }
    FillTableSrcVa(t.va + 16U, ch, 4U);
    FillMask68Block(t.mask68);
    return t;
}
static const __gm__ Tiny16L4Tbl kTiny16L4Tbl __attribute__((aligned(512))) = MakeTiny16L4Tbl();

struct SmallL3Va { uint64_t w[16]; };
constexpr SmallL3Va MakeSmallL3Va()
{
    SmallL3Va t{};
    FillInterleavedDstVa(t.w, 0U);
    FillLinearSrcVa(t.w + 8U, 6144U, 320U);
    return t;
}
static const __gm__ SmallL3Va kSmallL3Va __attribute__((aligned(512))) = MakeSmallL3Va();

constexpr uint32_t kS4InBase = 6656U;
constexpr uint32_t kS4Mask3Base = 7680U;
constexpr uint32_t kS4TblBase = 7936U;
constexpr uint32_t kS4MinBase = 8704U;
constexpr uint32_t kS4Tmp32Base = 8960U;
constexpr uint32_t kS4Np1Base = 17664U;
constexpr uint32_t kS4Np2Base = 17920U;
constexpr uint32_t kS4S2Base = 18688U;
constexpr uint32_t kS4Base = 19968U;
constexpr uint32_t kS4S = 320U;

struct SmallL4Tbl { uint64_t va[32]; uint32_t mask68[72]; };
constexpr SmallL4Tbl MakeSmallL4FastTbl()
{
    SmallL4Tbl t{};
    constexpr uint32_t kTmpBlk = kS4Tmp32Base >> 5U;
    constexpr uint32_t chSlot[25] = {
        6U, 30U, 31U, 29U, 17U, 10U, 0U, 9U, 16U, 20U, 23U, 28U, 21U,
        27U, 22U, 19U, 24U, 26U, 12U, 15U, 18U, 14U, 11U, 25U, 13U
    };
    constexpr uint32_t c3P[8] = {24U, 0U, 1U, 2U, 4U, 5U, 6U, 7U};
    uint32_t tmp[16] = {};
    for (uint32_t grp = 0U; grp < 4U; ++grp) {
        for (uint32_t g = 0U; g < 8U; ++g) {
            tmp[2U * g] = kTmpBlk + 4U * g + grp;
            tmp[2U * g + 1U] = kTmpBlk + 34U + 4U * g + grp;
        }
        Pack16To4U64(t.va + grp * 4U, tmp);
    }
    uint32_t chOff[32] = {};
    for (uint32_t i = 0U; i < 32U; ++i) {
        const uint32_t ch = (i < 24U) ? i : c3P[i - 24U];
        chOff[i] = kS4Base + chSlot[ch] * kS4S;
    }
    FillTableSrcVa(t.va + 16U, chOff, 4U);
    for (uint32_t b = 0U; b < 4U; ++b) {
        FillMask68Block(t.mask68 + b * 17U);
    }
    return t;
}
static const __gm__ SmallL4Tbl kSmallL4FastTbl __attribute__((aligned(512))) = MakeSmallL4FastTbl();

constexpr uint32_t kF1InBase = 8192U;
constexpr uint32_t kF1VaBase = 14848U;
constexpr uint32_t kF1S1Base = 16896U;
constexpr uint32_t F1SlotOff(uint32_t i)
{
    constexpr uint32_t kO[7] = {32448U, 26176U, 29312U, 23040U, 19200U, 35328U, 38400U};
    return kO[i];
}
template <uint32_t IDX> struct F1Off { static constexpr uint32_t val = F1SlotOff(IDX); };

struct VaFastL1Tbl { uint64_t w[4U * 8U * 4U]; };
constexpr VaFastL1Tbl MakeVaFastL1Tbl()
{
    VaFastL1Tbl t{};
    constexpr uint32_t inBlk = kF1InBase >> 5U;
    constexpr uint32_t unpP[3] = {3U, 1U, 2U};
    uint32_t tmp[16] = {};
    for (uint32_t r = 1U; r <= 4U; ++r) {
        const uint32_t base = (r - 1U) * 32U;
        const uint32_t laneBlk = (r * 8U) >> 1U;
        for (uint32_t p = 0U; p < 3U; ++p) {
            for (uint32_t g = 0U; g < 16U; ++g) {
                tmp[g] = inBlk + g * (3U * r) + p;
            }
            Pack16To4U64(t.w + base + p * 4U, tmp);
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t col = p * 8U + j;
                const uint32_t db = (F1SlotOff(unpP[col % 3U]) >> 5U) + 2U * (col / 3U);
                tmp[2U * j] = db;
                tmp[2U * j + 1U] = db + 1U;
            }
            Pack16To4U64(t.w + base + (3U + p) * 4U, tmp);
        }
        for (uint32_t g = 0U; g < 8U; ++g) {
            tmp[2U * g] = g * laneBlk;
            tmp[2U * g + 1U] = (g + 8U) * laneBlk;
        }
        Pack16To4U64(t.w + base + 24U, tmp);
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t sb = (F1SlotOff(j & 3U) >> 5U) + (j >> 2U) * 2U;
            tmp[j] = sb;
            tmp[j + 8U] = sb + 1U;
        }
        Pack16To4U64(t.w + base + 28U, tmp);
    }
    return t;
}
static const __gm__ VaFastL1Tbl kVaFastL1 __attribute__((aligned(512))) = MakeVaFastL1Tbl();

struct Tiny16L1Tbl {
    uint64_t va[8];
    uint64_t mask[24];
    float s1[16];
    float y0[16];
    float ones[64];
};
constexpr Tiny16L1Tbl MakeTiny16L1Tbl()
{
    Tiny16L1Tbl t{};
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<1U>::val;
    constexpr uint32_t kTblBase = 1024U;
    constexpr uint32_t kOut = kTblBase + 384U;
    constexpr uint32_t bY0 = (kTblBase + 320U) >> 5U;
    constexpr uint32_t bY1 = (kOut + 64U) >> 5U;
    constexpr uint32_t bY2 = (kOut + 128U) >> 5U;
    constexpr uint32_t bY3 = kOut >> 5U;
    t.va[0U] = Pack4U16(0U, 8U, 1U, 9U);
    t.va[1U] = Pack4U16(2U, 10U, 3U, 11U);
    t.va[2U] = Pack4U16(4U, 12U, 5U, 13U);
    t.va[3U] = Pack4U16(6U, 14U, 7U, 15U);
    const uint64_t sEven = Pack4U16(bY0, bY1, bY2, bY3);
    const uint64_t sOdd = Pack4U16(bY0 + 1U, bY1 + 1U, bY2 + 1U, bY3 + 1U);
    t.va[4U] = sEven;
    t.va[5U] = sOdd;
    t.va[6U] = sEven;
    t.va[7U] = sOdd;
    t.mask[0U] = 0x0000041041041041ULL;
    t.mask[4U] = 0x0000208208208208ULL;
    t.mask[8U] = 0x0000082082082082ULL;
    t.mask[12U] = 0x0000410410410410ULL;
    t.mask[16U] = 0x0000104104104104ULL;
    t.mask[20U] = 0x0000820820820820ULL;
    for (uint32_t i = 0U; i < 16U; ++i) {
        t.s1[i] = cf.s1;
        t.y0[i] = cf.sp[0][0][0];
    }
    for (uint32_t i = 0U; i < 64U; ++i) {
        t.ones[i] = 1.0f;
    }
    return t;
}
static const __gm__ Tiny16L1Tbl kTiny16L1Tbl __attribute__((aligned(512))) = MakeTiny16L1Tbl();

}  // namespace NsSphericalHarmonicsYlm

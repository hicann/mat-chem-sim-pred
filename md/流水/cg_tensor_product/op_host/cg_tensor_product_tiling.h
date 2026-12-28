/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CG_TENSOR_PRODUCT_TILING_H_
#define CG_TENSOR_PRODUCT_TILING_H_

#include <cstddef>
#include <cstdint>
#include <limits>

struct CgTensorProductTiling
{
    uint32_t tier;
    int32_t bnWidth;
    int64_t bn;
    uint64_t shapeTiny;
    uint64_t metaWide;
};

namespace cgtp_host_plan
{
constexpr uint32_t kTierScalarOne = 0U;
constexpr uint32_t kTierRowOneW2Eq1 = 1U;
constexpr uint32_t kTierRowOneK9 = 2U;
constexpr uint32_t kTierSmallSoa = 3U;
constexpr uint32_t kTierVbrcb3x3 = 4U;
constexpr uint32_t kTierCube5Mad = 5U;
constexpr uint32_t kTierGeneral = 6U;

constexpr int64_t kCubeTileRows = 256LL;
constexpr uint64_t kCubeStageWBytes = 65536ULL;
constexpr uint64_t kCubeSlotStride = 156160ULL;
constexpr uint64_t kCubeRescueTailBytes = 278528ULL;

struct PlanDims
{
    int64_t bn;
    int32_t iw1;
    int32_t iw2;
    int32_t ip;
    int32_t ilo;
    int32_t iwidth;
    int32_t kProd;
    int32_t aic;
    int32_t aiv;
    bool oddIrrep;
    int64_t outElems;
    int64_t wElems;
};

inline int64_t CeilDivPos(int64_t num, int64_t den)
{
    if (den == 0LL || den < 0LL)
    {
        return 0LL;
    }
    return (num + den - 1LL) / den;
}

inline bool ExceedsInt64Mul(int64_t lhs, int64_t rhs)
{
    int64_t prod = 0LL;
    return __builtin_mul_overflow(lhs, rhs, &prod);
}

inline size_t ComputeCubeWsBytes(uint32_t numBlocks)
{
    return static_cast<size_t>(kCubeStageWBytes) +
           static_cast<size_t>(numBlocks) * static_cast<size_t>(kCubeSlotStride) +
           static_cast<size_t>(kCubeRescueTailBytes);
}

inline uint64_t EncodeDimsWide(int32_t w1, int32_t w2, int32_t p, int32_t lo, int32_t width)
{
    return (static_cast<uint64_t>(width) & 0xFFFFULL) |
           ((static_cast<uint64_t>(lo) & 0xFFFFULL) << 16) |
           ((static_cast<uint64_t>(p) & 0xFFFFULL) << 32) |
           ((static_cast<uint64_t>(w1) & 0xFFULL) << 48) |
           ((static_cast<uint64_t>(w2) & 0xFFULL) << 56);
}

inline bool ValidateInputs(int64_t bn, int64_t w1, int64_t w2, int64_t p, int64_t lo, int64_t width,
                           int64_t l1, int64_t l2, int64_t availAic)
{
    const bool shapeBad = (bn <= 0 || w1 <= 0 || w2 <= 0 || p <= 0 || lo <= 0);
    const bool attrBad = (width <= 0 || l1 < 0 || l2 < 0 || availAic <= 0);
    if (shapeBad || attrBad)
    {
        return false;
    }
    const bool rangeBad = (w1 > 255 || w2 > 255 || p > 65535 || lo > 65535 || width > 65535);
    if (rangeBad || ExceedsInt64Mul(bn, width))
    {
        return false;
    }
    return true;
}

inline PlanDims MakePlanDims(int64_t bn, int64_t w1, int64_t w2, int64_t p, int64_t lo, int64_t width,
                             int64_t l1, int64_t l2, int64_t availAic)
{
    PlanDims d{};
    d.bn = bn;
    d.iw1 = static_cast<int32_t>(w1);
    d.iw2 = static_cast<int32_t>(w2);
    d.ip = static_cast<int32_t>(p);
    d.ilo = static_cast<int32_t>(lo);
    d.iwidth = static_cast<int32_t>(width);
    d.kProd = d.iw1 * d.iw2;
    d.aic = (availAic > 1024) ? 1024 : static_cast<int32_t>(availAic);
    d.aiv = d.aic * 2;
    d.oddIrrep = (w1 == 2 * l1 + 1 && w2 == 2 * l2 + 1);
    d.outElems = bn * width;
    d.wElems = p * lo * static_cast<int64_t>(d.kProd);
    return d;
}

inline void InitTilingMeta(const PlanDims& d, CgTensorProductTiling& t)
{
    t = CgTensorProductTiling{};
    t.bn = d.bn;
    t.bnWidth = (d.outElems <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
                    ? static_cast<int32_t>(d.outElems)
                    : 0;
    t.shapeTiny = (static_cast<uint64_t>(d.iw1) & 0x3FULL) |
                  ((static_cast<uint64_t>(d.iw2) & 0x3FULL) << 6) |
                  ((static_cast<uint64_t>(d.ilo) & 0xFFFULL) << 12) |
                  ((static_cast<uint64_t>(d.iwidth) & 0xFFFFULL) << 24) |
                  ((static_cast<uint64_t>(d.ip) & 0xFFFFULL) << 40);
    t.metaWide = EncodeDimsWide(d.iw1, d.iw2, d.ip, d.ilo, d.iwidth);
}

inline bool TrySelectSmallTier(const PlanDims& d, CgTensorProductTiling& t, uint32_t& blockDim)
{
    if (d.outElems <= 1LL && d.wElems <= 1LL)
    {
        t.tier = kTierScalarOne;
        blockDim = 1U;
        return true;
    }
    const bool rowOneIrrep = (d.bn <= 1 && d.oddIrrep && d.iw1 <= 3 && d.iw2 <= 3);
    const bool rowOneShape = (d.ip <= 4 && d.ilo <= 5 && d.iwidth <= 16 && d.ip * d.ilo <= 20);
    if (rowOneIrrep && rowOneShape)
    {
        t.tier = (d.iw2 <= 1) ? kTierRowOneW2Eq1 : kTierRowOneK9;
        blockDim = 1U;
        return true;
    }
    return false;
}

inline bool TrySelectSmallSoaTier(const PlanDims& d, CgTensorProductTiling& t, uint32_t& blockDim)
{
    const bool soaBatch = (d.bn > 1 && d.bn <= 32 && d.outElems <= 256LL && d.oddIrrep);
    const bool soaShape = (d.iw1 <= 3 && d.iw2 <= 3 && d.ip <= 2 && d.ilo <= 5);
    const bool soaFit = (d.iwidth <= 8 && d.wElems <= 512);
    const bool soaLayout = (d.iwidth == 1 || (d.ip == 1 && d.ilo == d.iwidth));
    if (soaBatch && soaShape && soaFit && soaLayout)
    {
        t.tier = kTierSmallSoa;
        blockDim = 1U;
        return true;
    }
    return false;
}

inline bool TrySelectVbrcbTier(const PlanDims& d, CgTensorProductTiling& t, uint32_t& blockDim)
{
    const int64_t aicLim = (d.aic > 20) ? 20LL : static_cast<int64_t>(d.aic);
    const bool vbBatch = (d.bn > 1 && d.bn <= 512 && d.bn <= aicLim * 128LL && d.oddIrrep);
    const bool vbIrrep = (d.iw1 <= 3 && d.iw2 <= 3 && d.kProd == 9);
    const bool vbShape = (d.iwidth >= 2 && d.iwidth <= 16 && d.ip <= 16 && d.ilo <= 5 && d.wElems <= 1024);
    if (vbBatch && vbIrrep && vbShape)
    {
        int32_t tiles = static_cast<int32_t>((d.bn + 63) >> 6);
        if (tiles > d.aiv) tiles = d.aiv;
        if (tiles < 1) tiles = 1;
        t.tier = kTierVbrcb3x3;
        blockDim = static_cast<uint32_t>((tiles + 1) >> 1);
        return true;
    }
    return false;
}

inline bool TrySelectCubeTier(const PlanDims& d, CgTensorProductTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    const bool cubeIrrep = (d.bn >= 2048 && d.iw1 <= 7 && d.iw2 <= 7 && d.kProd >= 16);
    const bool cubeShape = (d.kProd <= 64 && d.iwidth >= 8 && d.iwidth <= 64 && d.aic >= 2);
    if (cubeIrrep && cubeShape)
    {
        int32_t nb = (d.aic > 24) ? 24 : d.aic;
        const int64_t ntiles = CeilDivPos(d.bn, kCubeTileRows);
        if (ntiles < nb) nb = static_cast<int32_t>(ntiles);
        if (nb < 1) nb = 1;
        t.tier = kTierCube5Mad;
        blockDim = static_cast<uint32_t>(nb);
        wsBytes = ComputeCubeWsBytes(blockDim);
        return true;
    }
    return false;
}

inline void SelectGeneralTier(const PlanDims& d, CgTensorProductTiling& t, uint32_t& blockDim)
{
    int64_t minRows = CeilDivPos(128LL, static_cast<int64_t>(d.iwidth));
    if (minRows < 64) minRows = 64;
    minRows = (minRows + 63) & ~63LL;
    const int64_t needAiv = CeilDivPos(d.bn, minRows);
    int32_t naiv = (needAiv < d.aiv) ? static_cast<int32_t>(needAiv) : d.aiv;
    if (naiv < 1) naiv = 1;
    if (naiv > 1)
    {
        const int64_t chunk = (CeilDivPos(d.bn, static_cast<int64_t>(naiv)) + 63LL) & ~63LL;
        naiv = static_cast<int32_t>(CeilDivPos(d.bn, chunk));
    }
    t.tier = kTierGeneral;
    blockDim = static_cast<uint32_t>((naiv + 1) >> 1);
}

inline bool BuildPlan(int64_t bn, int64_t w1, int64_t w2, int64_t p, int64_t lo, int64_t width,
                      int64_t l1, int64_t l2, int64_t availAic,
                      CgTensorProductTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    if (!ValidateInputs(bn, w1, w2, p, lo, width, l1, l2, availAic))
    {
        return false;
    }
    const PlanDims d = MakePlanDims(bn, w1, w2, p, lo, width, l1, l2, availAic);
    InitTilingMeta(d, t);
    wsBytes = 0U;

    if (TrySelectSmallTier(d, t, blockDim) || TrySelectSmallSoaTier(d, t, blockDim))
    {
        return true;
    }
    if (TrySelectVbrcbTier(d, t, blockDim) || TrySelectCubeTier(d, t, blockDim, wsBytes))
    {
        return true;
    }
    SelectGeneralTier(d, t, blockDim);
    return true;
}

}  // namespace cgtp_host_plan

#endif  // CG_TENSOR_PRODUCT_TILING_H_

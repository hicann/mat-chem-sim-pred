/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NEIGHBOR_LIST_PBC_FIXED_K_TILING_H_
#define NEIGHBOR_LIST_PBC_FIXED_K_TILING_H_

#include <cstddef>
#include <cstdint>
#include <limits>

struct NeighborListPbcFixedKTiling
{
    uint32_t kind;
    int32_t nChunks;
    int64_t bsz;
    int64_t natoms;
    int64_t kLim;
    float rCut;
};

namespace pbc_fixedk_host_plan
{
constexpr uint32_t kKindAtom1 = 1U;
constexpr uint32_t kKindAtomBatch = 2U;
constexpr uint32_t kKindMicro1 = 3U;
constexpr uint32_t kKindMicroSplit = 4U;
constexpr uint32_t kKindMicroBatch = 5U;
constexpr uint32_t kKindMicroFlat = 6U;
constexpr uint32_t kKindDirectTile = 7U;
constexpr uint32_t kKindSlabBatch = 8U;
constexpr uint32_t kKindMedScan = 9U;
constexpr uint32_t kKindCellGrid = 10U;

constexpr int64_t kMaxK = 128;
constexpr int64_t kMicroN = 16;
constexpr int64_t kDirectN = 2048;
constexpr int32_t kHashSlots = 1 << 15;
constexpr int32_t kMaxWorkers = 40;
constexpr int32_t kPassChunk = 3072;

inline int64_t ClampI64(int64_t x, int64_t lo, int64_t hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline int64_t CeilDivI64(int64_t a, int64_t b)
{
    if (b == 0 || b < 0)
    {
        return 0;
    }
    return (a + b - 1) / b;
}

inline size_t ComputeGridScratchBytes(int64_t natoms, int64_t gw, int32_t chunks)
{
    if (gw == 0 || gw < 0)
    {
        return 0U;
    }
    const int64_t perW = CeilDivI64(natoms, gw);
    const int64_t nAl = ((natoms + 31) & ~int64_t(31)) + 4096;
    const int64_t dCap = (perW * 2 > 2048) ? (perW * 2) : 2048;
    const size_t words = static_cast<size_t>(gw * chunks) * 64U + static_cast<size_t>(nAl) * 9U +
                         static_cast<size_t>(kHashSlots + 32) + static_cast<size_t>(gw) * 8U + 4096U +
                         static_cast<size_t>(gw) * static_cast<size_t>(dCap) * 3U;
    return words * sizeof(uint32_t);
}

inline bool ValidatePlanArgs(int64_t bsz, int64_t natoms, int64_t kLim, float rCut, int64_t availAic)
{
    const bool badDims = (bsz <= 0) || (natoms <= 0) || (kLim <= 0) || (kLim > kMaxK);
    const bool badScalar = !(rCut > 0.0F) || (availAic <= 0);
    if (badDims || badScalar)
    {
        return false;
    }
    int64_t bn = 0;
    int64_t bnk = 0;
    if (__builtin_mul_overflow(bsz, natoms, &bn) || __builtin_mul_overflow(bn, kLim, &bnk))
    {
        return false;
    }
    return true;
}

inline void PlanMicro(int64_t bsz, int64_t natoms, int64_t kLim, int64_t dieAic, int64_t dieAiv,
                      NeighborListPbcFixedKTiling& t, uint32_t& blockDim)
{
    if (bsz <= dieAiv && natoms * kLim <= 4096)
    {
        if (bsz == 1)
        {
            if (natoms <= 8)
            {
                t.kind = kKindMicro1;
                blockDim = 1U;
                return;
            }
            t.kind = kKindMicroSplit;
            blockDim = static_cast<uint32_t>((dieAic >= 2) ? 2 : 1);
            return;
        }
        t.kind = kKindMicroBatch;
        blockDim = static_cast<uint32_t>((bsz + 1) / 2);
        return;
    }
    const int64_t workers = ClampI64(bsz, 1, dieAiv);
    t.kind = kKindMicroFlat;
    blockDim = static_cast<uint32_t>((workers + 1) / 2);
}

inline void PlanSmallOrMedium(int64_t bsz, int64_t natoms, int64_t kLim, int64_t dieAiv, int64_t chipAiv,
                              NeighborListPbcFixedKTiling& t, uint32_t& blockDim)
{
    if (natoms <= 128)
    {
        if (bsz * natoms <= 128)
        {
            const int64_t tileR = (kLim >= 64) ? 4 : 6;
            const int64_t capW = (dieAiv >= 40) ? (dieAiv / 2) : dieAiv;
            const int64_t workers = ClampI64(bsz * CeilDivI64(natoms, tileR), 1, capW);
            t.kind = kKindDirectTile;
            blockDim = static_cast<uint32_t>((workers + 1) / 2);
            return;
        }
        const int64_t workers = ClampI64(bsz * ((natoms + 1) / 2), 2, chipAiv);
        t.kind = kKindSlabBatch;
        blockDim = static_cast<uint32_t>((workers + 1) / 2);
        return;
    }
    const int64_t capMed = (bsz * natoms >= 256) ? chipAiv : dieAiv;
    const int64_t workers = ClampI64(bsz * natoms, 1, capMed);
    t.kind = kKindMedScan;
    blockDim = static_cast<uint32_t>((workers + 1) / 2);
}

inline void PlanCellGrid(int64_t natoms, int64_t chipAiv, NeighborListPbcFixedKTiling& t,
                         uint32_t& blockDim, size_t& wsBytes)
{
    const int64_t gw = ClampI64(chipAiv, 2, kMaxWorkers) & ~int64_t(1);
    const int64_t perW = CeilDivI64(natoms, gw);
    int32_t chunks = static_cast<int32_t>((perW + kPassChunk - 1) / kPassChunk);
    if (chunks < 1)
    {
        chunks = 1;
    }
    t.kind = kKindCellGrid;
    t.nChunks = chunks;
    blockDim = static_cast<uint32_t>(gw / 2);
    wsBytes = ComputeGridScratchBytes(natoms, gw, chunks);
}

inline bool BuildPlan(int64_t bsz, int64_t natoms, int64_t kLim, float rCut, int64_t availAic,
                      NeighborListPbcFixedKTiling& t, uint32_t& blockDim, size_t& wsBytes)
{
    if (!ValidatePlanArgs(bsz, natoms, kLim, rCut, availAic))
    {
        return false;
    }

    const int64_t dieAic = (availAic > 10) ? 10 : availAic;
    const int64_t dieAiv = dieAic * 2;
    const int64_t chipAiv = availAic * 2;

    t = NeighborListPbcFixedKTiling{};
    t.bsz = bsz;
    t.natoms = natoms;
    t.kLim = kLim;
    t.rCut = rCut;
    wsBytes = 0U;

    if (natoms <= 1)
    {
        t.kind = (bsz == 1 && kLim <= 64) ? kKindAtom1 : kKindAtomBatch;
        blockDim = (t.kind == kKindAtom1) ? 1U : static_cast<uint32_t>(ClampI64((bsz + 63) / 64, 1, dieAic));
        return true;
    }
    if (natoms <= kMicroN)
    {
        PlanMicro(bsz, natoms, kLim, dieAic, dieAiv, t, blockDim);
        return true;
    }
    if (natoms <= kDirectN)
    {
        PlanSmallOrMedium(bsz, natoms, kLim, dieAiv, chipAiv, t, blockDim);
        return true;
    }
    PlanCellGrid(natoms, chipAiv, t, blockDim, wsBytes);
    return true;
}

}  // namespace pbc_fixedk_host_plan

#endif  // NEIGHBOR_LIST_PBC_FIXED_K_TILING_H_

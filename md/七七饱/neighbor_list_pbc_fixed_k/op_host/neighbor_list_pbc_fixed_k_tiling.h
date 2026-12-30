/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MD_NEIGHBOR_LIST_PBC_FIXED_K_TILING_H
#define MD_NEIGHBOR_LIST_PBC_FIXED_K_TILING_H

#include <cmath>
#include <cstdint>

namespace neighbor_list_pbc_fixed_k
{

constexpr int64_t kMaxBatch = 4096;
constexpr int64_t kMaxAtoms = 100000;
constexpr int64_t kMaxK = 128;
constexpr int64_t kMaxSlots = int64_t{2147483647};
constexpr uint32_t kDefaultMaxCores = 40U;
constexpr uint32_t kMaxCells = 32768U;
constexpr uint32_t kSmallResidentLimit = 512U;

constexpr uint32_t kPathSmallResident = 0U;
constexpr uint32_t kPathCellList = 1U;

union FloatBits
{
    float f;
    uint32_t u;
};

struct NeighborListTilingPlan
{
    uint32_t batch;
    uint32_t atoms;
    uint32_t kCap;
    uint32_t rcutBits;
    uint32_t pathKey;
    uint32_t blockDim;
    uint32_t wsPerCoreBytes;
};

inline uint32_t FloatToBits(float v)
{
    FloatBits b{};
    b.f = v;
    return b.u;
}

inline uint32_t MinU32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

inline uint32_t Align64(uint32_t n) { return (n + 63U) & ~63U; }

inline uint64_t ComputeCellWorkspacePerBatch(uint32_t atoms)
{
    const uint64_t fracB = Align64(atoms * 3U * 4U);
    const uint64_t cellB = Align64(atoms * 4U);
    const uint64_t listB = Align64(atoms * 4U);
    const uint64_t cntB = Align64((kMaxCells + 1U) * 4U);
    return fracB + cellB + listB + cntB * 3ULL;
}

inline bool ValidateNeighborArgs(int64_t batch, int64_t atoms, int64_t kCap, float rCut)
{
    if (batch < 1 || batch > kMaxBatch || atoms < 1 || atoms > kMaxAtoms || kCap < 1 || kCap > kMaxK)
    {
        return false;
    }
    if (!std::isfinite(rCut) || rCut < 3.0F || rCut > 8.0F)
    {
        return false;
    }
    const int64_t bn = batch * atoms;
    return bn <= kMaxSlots && bn * kCap <= kMaxSlots;
}

inline bool PlanNeighborListPbcFixedK(int64_t batch, int64_t atoms, int64_t kCap, float rCut, uint32_t availableCores,
                                      NeighborListTilingPlan* plan, uint64_t* workspaceBytes)
{
    if (plan == nullptr || workspaceBytes == nullptr || availableCores == 0U ||
        !ValidateNeighborArgs(batch, atoms, kCap, rCut))
    {
        return false;
    }
    *plan = NeighborListTilingPlan{};
    plan->batch = static_cast<uint32_t>(batch);
    plan->atoms = static_cast<uint32_t>(atoms);
    plan->kCap = static_cast<uint32_t>(kCap);
    plan->rcutBits = FloatToBits(rCut);

    const uint32_t maxCores = MinU32(availableCores, 24U);
    if (plan->atoms <= kSmallResidentLimit)
    {
        plan->pathKey = kPathSmallResident;
        plan->blockDim = MinU32(maxCores, plan->batch);
        plan->wsPerCoreBytes = 0U;
        *workspaceBytes = 0ULL;
        return true;
    }
    plan->pathKey = kPathCellList;
    plan->blockDim = MinU32(maxCores, plan->batch);
    const uint64_t perCore = ComputeCellWorkspacePerBatch(plan->atoms);
    plan->wsPerCoreBytes = static_cast<uint32_t>(perCore);
    *workspaceBytes = perCore * static_cast<uint64_t>(plan->blockDim);
    return true;
}

}  // namespace neighbor_list_pbc_fixed_k

#endif  // MD_NEIGHBOR_LIST_PBC_FIXED_K_TILING_H

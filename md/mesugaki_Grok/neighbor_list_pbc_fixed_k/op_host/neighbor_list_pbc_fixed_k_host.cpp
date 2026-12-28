/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_list_pbc_fixed_k_host.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include "acl/acl.h"

extern "C" {
uint32_t aclrtlaunch_neighbor_single_atom_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* idxGm, void* distGm, void* numGm, int32_t B, int32_t K);

uint32_t aclrtlaunch_neighbor_tiny_allpairs_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* posGm, void* boxGm, void* idxGm, void* distGm, void* numGm,
    int32_t B, int32_t N, int32_t K, float rc);

uint32_t aclrtlaunch_neighbor_med128_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* posGm, void* boxGm, void* idxGm, void* distGm, void* numGm,
    int32_t B, int32_t N, int32_t K, float rc, int32_t atomUnit, int32_t coresPerBatch);

uint32_t aclrtlaunch_neighbor_med_allpairs_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* posGm, void* boxGm, void* idxGm, void* distGm, void* numGm,
    int32_t B, int32_t N, int32_t K, float rc, int32_t atomUnit, int32_t coresPerBatch);

uint32_t aclrtlaunch_neighbor_cell_list_kernel(
    uint32_t blockDim, aclrtStream stream,
    void* posGm, void* boxGm, void* idxGm, void* distGm, void* numGm,
    void* extWsGm, int32_t B, int32_t N, int32_t K, float rc);
}

namespace {
constexpr int32_t kTier1MaxN = 1024;
constexpr int64_t kMaxT2Cores = 48;
constexpr int32_t kMaxCells = 32768;
constexpr int64_t kMaxB = 4096;
constexpr int64_t kMaxN = 100000;
constexpr int64_t kMaxK = 128;
constexpr int64_t kMaxTotalSlots = 2147483647LL;

struct NlpLaunchArgs {
    void* pos;
    void* box;
    void* idx;
    void* dist;
    void* num;
    int64_t batchSize;
    int64_t numAtoms;
    int64_t kMax;
    float rCut;
    int64_t availableCoreNum;
    aclrtStream stream;
};

bool ValidatePointersAndCore(const NlpLaunchArgs& a)
{
    return a.pos != nullptr && a.box != nullptr && a.idx != nullptr &&
           a.dist != nullptr && a.num != nullptr && a.stream != nullptr &&
           a.availableCoreNum >= 1;
}

bool ValidateShapesAndCutoff(const NlpLaunchArgs& a)
{
    if (a.batchSize < 1 || a.batchSize > kMaxB || a.numAtoms < 1 || a.numAtoms > kMaxN) {
        return false;
    }
    if (a.kMax < 1 || a.kMax > kMaxK || !std::isfinite(a.rCut) || a.rCut <= 0.0f) {
        return false;
    }
    const int64_t totalAtoms = a.batchSize * a.numAtoms;
    return totalAtoms <= kMaxTotalSlots / a.kMax;
}

int64_t ClampNlpBlocks(int64_t blocks)
{
    if (blocks == 8) {
        blocks = 7;
    }
    if (blocks == 16) {
        blocks = 15;
    }
    if (blocks < 1) {
        blocks = 1;
    }
    return blocks;
}

int32_t LaunchSingleAtomTier(const NlpLaunchArgs& a)
{
    const int64_t outBytes = a.batchSize * a.kMax * 4LL;
    int64_t blocks = (outBytes + 511LL) / 512LL;
    if (blocks > a.batchSize) {
        blocks = a.batchSize;
    }
    if (blocks > a.availableCoreNum) {
        blocks = a.availableCoreNum;
    }
    blocks = ClampNlpBlocks(blocks);
    const uint32_t rc = aclrtlaunch_neighbor_single_atom_kernel(
        static_cast<uint32_t>(blocks), a.stream, a.idx, a.dist, a.num,
        static_cast<int32_t>(a.batchSize), static_cast<int32_t>(a.kMax));
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

int64_t ComputeTinyBlocks(const NlpLaunchArgs& a)
{
    const int64_t batchOutBytes = a.numAtoms * a.kMax * 4LL;
    int64_t blocks = 1;
    if (a.batchSize <= a.availableCoreNum && a.numAtoms >= 4) {
        blocks = a.batchSize;
    } else {
        int64_t minBatches = (256LL + batchOutBytes - 1LL) / batchOutBytes;
        if (minBatches < 1) {
            minBatches = 1;
        }
        blocks = a.batchSize / minBatches;
    }
    if (blocks > a.batchSize) {
        blocks = a.batchSize;
    }
    int64_t maxTinyCores = a.availableCoreNum;
    const int64_t totalAtoms = a.batchSize * a.numAtoms;
    if (totalAtoms * a.numAtoms >= 1048576LL && a.availableCoreNum > 1) {
        maxTinyCores = a.availableCoreNum * 2;
    }
    if (blocks > maxTinyCores) {
        blocks = maxTinyCores;
    }
    return ClampNlpBlocks(blocks);
}

int32_t LaunchTinyAllPairsTier(const NlpLaunchArgs& a)
{
    const int64_t blocks = ComputeTinyBlocks(a);
    const uint32_t rc = aclrtlaunch_neighbor_tiny_allpairs_kernel(
        static_cast<uint32_t>(blocks), a.stream, a.pos, a.box, a.idx, a.dist, a.num,
        static_cast<int32_t>(a.batchSize), static_cast<int32_t>(a.numAtoms),
        static_cast<int32_t>(a.kMax), a.rCut);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

void SelectMedGrid(
    const NlpLaunchArgs& a, int64_t atomUnit, int64_t& blocks, int32_t& coresPerBatch)
{
    const int64_t safeAtomUnit = atomUnit > 0LL ? atomUnit : 1LL;
    const int64_t totalAtoms = a.batchSize * a.numAtoms;
    int64_t maxMedCores = a.availableCoreNum;
    if (totalAtoms * a.numAtoms >= 65536LL && a.availableCoreNum > 1) {
        maxMedCores = a.availableCoreNum * 2;
    }
    const int64_t totalUnits = (totalAtoms + safeAtomUnit - 1LL) / safeAtomUnit;
    blocks = ClampNlpBlocks(totalUnits < maxMedCores ? totalUnits : maxMedCores);
    coresPerBatch = 0;
    if (a.batchSize <= 1 || maxMedCores < a.batchSize) {
        return;
    }
    const int64_t batchUnits = (a.numAtoms + safeAtomUnit - 1LL) / safeAtomUnit;
    int64_t cpb = maxMedCores / a.batchSize;
    if (cpb > batchUnits) {
        cpb = batchUnits;
    }
    if (cpb < 1) {
        cpb = 1;
    }
    const int64_t candBlocks = a.batchSize * cpb;
    if (candBlocks != 8 && candBlocks != 16) {
        coresPerBatch = static_cast<int32_t>(cpb);
        blocks = candBlocks;
    }
}

int32_t LaunchMedTier(const NlpLaunchArgs& a)
{
    const int64_t atomUnit = ((a.kMax & 7) == 0) ? 1LL : 8LL;
    int64_t blocks = 1;
    int32_t coresPerBatch = 0;
    SelectMedGrid(a, atomUnit, blocks, coresPerBatch);
    const int32_t bVal = static_cast<int32_t>(a.batchSize);
    const int32_t nVal = static_cast<int32_t>(a.numAtoms);
    const int32_t kVal = static_cast<int32_t>(a.kMax);
    const uint32_t rc = (nVal <= 128)
        ? aclrtlaunch_neighbor_med128_kernel(
              static_cast<uint32_t>(blocks), a.stream, a.pos, a.box, a.idx, a.dist, a.num,
              bVal, nVal, kVal, a.rCut, static_cast<int32_t>(atomUnit), coresPerBatch)
        : aclrtlaunch_neighbor_med_allpairs_kernel(
              static_cast<uint32_t>(blocks), a.stream, a.pos, a.box, a.idx, a.dist, a.num,
              bVal, nVal, kVal, a.rCut, static_cast<int32_t>(atomUnit), coresPerBatch);
    return rc == 0U ? ACL_SUCCESS : static_cast<int32_t>(rc);
}

int64_t ComputeCellListBlocks(const NlpLaunchArgs& a)
{
    int64_t blocks = a.availableCoreNum;
    if (a.numAtoms >= 4096 && a.availableCoreNum > 1) {
        blocks = a.availableCoreNum * 2;
    }
    if (blocks > kMaxT2Cores) {
        blocks = kMaxT2Cores;
    }
    const int64_t maxUnits = (a.numAtoms + 7LL) >> 3;
    if (blocks > maxUnits) {
        blocks = maxUnits;
    }
    if (blocks < 1) {
        blocks = 1;
    }
    return blocks;
}

int64_t ComputeCellListWsBytes(int64_t numAtoms, int64_t cores)
{
    const int64_t coresPad = (cores + 7LL) & ~7LL;
    int32_t mMax = static_cast<int32_t>(numAtoms) / 2;
    if (mMax > kMaxCells) {
        mMax = kMaxCells;
    }
    if (mMax < 64) {
        mMax = 64;
    }
    const int64_t sortedCap = (numAtoms + cores * 8LL + 7LL) & ~7LL;
    const int64_t sortedBytes = sortedCap * 16LL;
    const int64_t cellArrBytes = ((static_cast<int64_t>(mMax) * 3LL * 4LL) + 31LL) & ~31LL;
    const int64_t flagsBytes = cores * 32LL;
    const int64_t pencilLenBytes = ((static_cast<int64_t>(mMax) * 4LL) + 31LL) & ~31LL;
    const int64_t c2Bytes = cores * coresPad * 4LL;
    const int64_t compactBytes = sortedBytes + 2LL * cellArrBytes + flagsBytes + pencilLenBytes;
    const int64_t tmpCap = (numAtoms + cores * cores * 8LL + 7LL) & ~7LL;
    const int64_t buildBytes = tmpCap * 20LL + 2LL * c2Bytes;
    return compactBytes + buildBytes + 256LL;
}

int32_t LaunchCellListTier(const NlpLaunchArgs& a)
{
    const int64_t blocks = ComputeCellListBlocks(a);
    const int64_t wsBytes64 = ComputeCellListWsBytes(a.numAtoms, blocks);
    if (wsBytes64 <= 0 || static_cast<uint64_t>(wsBytes64) > std::numeric_limits<size_t>::max()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* wsPtr = nullptr;
    const aclError mallocRet = aclrtMalloc(&wsPtr, static_cast<size_t>(wsBytes64), ACL_MEM_MALLOC_HUGE_FIRST);
    if (mallocRet != ACL_SUCCESS || !wsPtr) {
        return static_cast<int32_t>(mallocRet != ACL_SUCCESS ? mallocRet : ACL_ERROR_BAD_ALLOC);
    }
    const uint32_t rc = aclrtlaunch_neighbor_cell_list_kernel(
        static_cast<uint32_t>(blocks), a.stream, a.pos, a.box, a.idx, a.dist, a.num, wsPtr,
        static_cast<int32_t>(a.batchSize), static_cast<int32_t>(a.numAtoms),
        static_cast<int32_t>(a.kMax), a.rCut);
    const aclError syncRet = aclrtSynchronizeStream(a.stream);
    (void)aclrtFree(wsPtr);
    if (rc != 0U) {
        return static_cast<int32_t>(rc);
    }
    return syncRet == ACL_SUCCESS ? ACL_SUCCESS : static_cast<int32_t>(syncRet);
}

}  // namespace

extern "C" int32_t aclnnNeighborListPbcFixedK(
    void* pos, void* box, void* idx, void* dist, void* num,
    int64_t batchSize, int64_t numAtoms, int64_t kMax,
    float rCut, int64_t availableCoreNum, void* stream)
{
    const NlpLaunchArgs args{
        pos, box, idx, dist, num, batchSize, numAtoms, kMax, rCut, availableCoreNum,
        reinterpret_cast<aclrtStream>(stream)};
    if (!ValidatePointersAndCore(args) || !ValidateShapesAndCutoff(args)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (numAtoms == 1) {
        return LaunchSingleAtomTier(args);
    }
    if (numAtoms <= 32) {
        return LaunchTinyAllPairsTier(args);
    }
    if (numAtoms <= kTier1MaxN) {
        return LaunchMedTier(args);
    }
    return LaunchCellListTier(args);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_RAGGED_DENSE_SCATTER_PLAN_H_
#define MATTERGEN_RAGGED_DENSE_SCATTER_PLAN_H_

#include <cstdint>
#include <limits>

namespace mattergen_rds_detail
{

constexpr uint64_t kZeroTileBytes = 16384U;
constexpr uint64_t kCopyTileBytes = 16384U;
constexpr uint64_t kZeroMinBytesPerCore = 32768U;
constexpr uint32_t kCopyMinRowsPerCore = 256U;
constexpr uint64_t kWorkspaceAlign = 64U;
constexpr uint32_t kZeroWordAlignment = 32U;  // 128 bytes per core, avoiding shared cache lines.
constexpr uint32_t kDtypeFloat32 = 1U;
constexpr uint32_t kDtypeFloat16 = 2U;
constexpr uint32_t kDtypeBFloat16 = 3U;

struct Plan
{
    uint32_t numRows = 0U;
    uint32_t numCols = 0U;
    uint32_t numEdges = 0U;
    uint32_t kmax = 0U;
    uint64_t outputRows = 0U;
    uint64_t outputBytes = 0U;
    uint64_t numWords = 0U;
    uint64_t wordsPerCore = kZeroWordAlignment;
    uint32_t tailU16 = 0U;
    uint32_t zeroBlocks = 1U;
    uint32_t copyBlocks = 1U;
    uint32_t rowsPerCore = 1U;
    uint32_t gridDim = 1U;
    uint64_t flatBytes = 0U;
    uint64_t flatWorkspaceBytes = 0U;
};

inline bool CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs != 0U && rhs > std::numeric_limits<uint64_t>::max() / lhs)
    {
        return false;
    }
    result = lhs * rhs;
    return true;
}

inline uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0U ? 0U : value / divisor + (value % divisor != 0U ? 1U : 0U);
}

inline bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result)
{
    if (alignment == 0U)
    {
        return false;
    }
    const uint64_t remainder = value % alignment;
    if (remainder != 0U && value > std::numeric_limits<uint64_t>::max() - (alignment - remainder))
    {
        return false;
    }
    result = remainder == 0U ? value : value + alignment - remainder;
    return true;
}

inline bool ValidatePlanParameters(int64_t numRows, int64_t numCols, int64_t numEdges, int64_t kmax,
                                   uint64_t elementSize)
{
    const int64_t dimensions[] = {numRows, numCols, numEdges, kmax};
    for (const int64_t value : dimensions)
    {
        if (value < 0)
        {
            return false;
        }
    }
    for (const int64_t value : dimensions)
    {
        if (static_cast<uint64_t>(value) > std::numeric_limits<uint32_t>::max())
        {
            return false;
        }
    }
    if (elementSize != sizeof(float) && elementSize != sizeof(uint16_t))
    {
        return false;
    }
    return numRows <= 0 || (numEdges != 0 && kmax != 0);
}

inline bool CalculatePlanSizes(int64_t numRows, int64_t numCols, int64_t numEdges, int64_t kmax, uint64_t elementSize,
                               Plan& candidate)
{
    candidate.numRows = static_cast<uint32_t>(numRows);
    candidate.numCols = static_cast<uint32_t>(numCols);
    candidate.numEdges = static_cast<uint32_t>(numEdges);
    candidate.kmax = static_cast<uint32_t>(kmax);
    uint64_t outputNumel = 0U;
    uint64_t srcNumel = 0U;
    if (!CheckedMul(static_cast<uint64_t>(numEdges), static_cast<uint64_t>(kmax), candidate.outputRows) ||
        !CheckedMul(candidate.outputRows, static_cast<uint64_t>(numCols), outputNumel) ||
        !CheckedMul(static_cast<uint64_t>(numRows), static_cast<uint64_t>(numCols), srcNumel) ||
        outputNumel > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        srcNumel > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        !CheckedMul(outputNumel, elementSize, candidate.outputBytes) ||
        !CheckedMul(static_cast<uint64_t>(numRows), sizeof(int64_t), candidate.flatBytes) ||
        !AlignUp(candidate.flatBytes, kWorkspaceAlign, candidate.flatWorkspaceBytes))
    {
        return false;
    }
    if (candidate.outputBytes % sizeof(uint16_t) != 0U)
    {
        return false;
    }
    candidate.numWords = candidate.outputBytes / sizeof(uint32_t);
    candidate.tailU16 = static_cast<uint32_t>((candidate.outputBytes % sizeof(uint32_t)) / sizeof(uint16_t));
    return true;
}

inline bool ScheduleZero(Plan& candidate, uint32_t coreLimit)
{
    const uint64_t cores = coreLimit == 0U ? 1U : static_cast<uint64_t>(coreLimit);
    uint64_t zeroBlocks = candidate.outputBytes == 0U ? 1U : CeilDiv(candidate.outputBytes, kZeroMinBytesPerCore);
    zeroBlocks = zeroBlocks < cores ? zeroBlocks : cores;
    zeroBlocks = zeroBlocks == 0U ? 1U : zeroBlocks;
    const uint64_t initialWords =
        candidate.numWords == 0U ? kZeroWordAlignment : CeilDiv(candidate.numWords, zeroBlocks);
    if (!AlignUp(initialWords, kZeroWordAlignment, candidate.wordsPerCore))
    {
        return false;
    }
    zeroBlocks = candidate.numWords == 0U ? 1U : CeilDiv(candidate.numWords, candidate.wordsPerCore);
    candidate.zeroBlocks = static_cast<uint32_t>(zeroBlocks == 0U ? 1U : zeroBlocks);
    return true;
}

inline void ScheduleCopy(Plan& candidate, uint32_t coreLimit)
{
    uint32_t copyBlocks =
        candidate.numRows == 0U ? 1U : static_cast<uint32_t>(CeilDiv(candidate.numRows, kCopyMinRowsPerCore));
    copyBlocks = copyBlocks < coreLimit ? copyBlocks : coreLimit;
    copyBlocks = copyBlocks == 0U ? 1U : copyBlocks;
    candidate.copyBlocks = copyBlocks;
    candidate.rowsPerCore =
        candidate.numRows == 0U ? 1U : static_cast<uint32_t>(CeilDiv(candidate.numRows, candidate.copyBlocks));
    candidate.copyBlocks =
        candidate.numRows == 0U ? 1U : static_cast<uint32_t>(CeilDiv(candidate.numRows, candidate.rowsPerCore));
    candidate.gridDim = candidate.zeroBlocks > candidate.copyBlocks ? candidate.zeroBlocks : candidate.copyBlocks;
}

inline bool MakePlan(int64_t numRows, int64_t numCols, int64_t numEdges, int64_t kmax, uint64_t elementSize,
                     uint32_t coreLimit, Plan& plan)
{
    if (!ValidatePlanParameters(numRows, numCols, numEdges, kmax, elementSize))
    {
        return false;
    }
    Plan candidate;
    if (!CalculatePlanSizes(numRows, numCols, numEdges, kmax, elementSize, candidate) ||
        !ScheduleZero(candidate, coreLimit))
    {
        return false;
    }
    ScheduleCopy(candidate, coreLimit);
    plan = candidate;
    return true;
}

}  // namespace mattergen_rds_detail

#endif  // MATTERGEN_RAGGED_DENSE_SCATTER_PLAN_H_

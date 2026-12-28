/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GATHER_RAGGED_DENSE_TILING_H_
#define MATTERGEN_GATHER_RAGGED_DENSE_TILING_H_

#include <cstdint>

// FP32 rows start on 32-byte boundaries and occupy at most one 16 KiB UB tile.
constexpr uint32_t MATTERGEN_GRD_ZERO_TILE_BYTES = 16384U;
constexpr uint32_t MATTERGEN_GRD_COPY_TILE_BYTES = 16384U;
constexpr uint32_t MATTERGEN_GRD_ZERO_MIN_BYTES_PER_CORE = 32768U;
constexpr uint32_t MATTERGEN_GRD_COPY_MIN_ROWS_PER_CORE = 256U;
constexpr uint32_t MATTERGEN_GRD_ZERO_WORD_ALIGNMENT = 32U;  // 128 bytes
constexpr uint64_t MATTERGEN_GRD_WORKSPACE_ALIGN = 64U;

struct MattergenGrdPublicKernelTiling
{
    uint32_t numWords;
    uint32_t zeroWordsPerCore;
    uint32_t zeroBlockNum;
    uint32_t numRows;
    uint32_t numEdges;
    uint32_t kmax;
    uint32_t numCols;
    uint32_t rowsPerCore;
    uint32_t copyBlockNum;
};

struct MattergenGrdZeroKernelTiling
{
    uint32_t numWords;
    uint32_t zeroWordsPerCore;
    uint32_t zeroBlockNum;
    uint32_t numRows;
    uint32_t kmax;
    uint32_t rowsPerCore;
    uint32_t copyBlockNum;
};

struct MattergenGrdCopyKernelTiling
{
    uint32_t numRows;
    uint32_t numEdges;
    uint32_t kmax;
    uint32_t numCols;
    uint32_t rowsPerCore;
    uint32_t blockNum;
};

struct MattergenGrdSchedule
{
    uint32_t numRows = 0U;
    uint32_t numEdges = 0U;
    uint32_t kmax = 0U;
    uint32_t numCols = 0U;
    uint32_t numWords = 0U;
    uint32_t zeroWordsPerCore = 1U;
    uint32_t zeroBlockNum = 1U;
    uint32_t rowsPerCore = 1U;
    uint32_t copyBlockNum = 1U;
    uint32_t publicBlockNum = 1U;
    uint64_t flatBytes = 0U;
};

inline uint64_t MattergenGrdCeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0U ? 0U : value / divisor + (value % divisor == 0U ? 0U : 1U);
}

inline uint64_t MattergenGrdAlignUp(uint64_t value, uint64_t alignment)
{
    return MattergenGrdCeilDiv(value, alignment) * alignment;
}

inline uint64_t MattergenGrdWorkspaceBytes(uint32_t numWords, uint32_t numRows)
{
    return numWords == 0U || numRows == 0U
               ? 0U
               : MattergenGrdAlignUp(static_cast<uint64_t>(numRows) * sizeof(int64_t), MATTERGEN_GRD_WORKSPACE_ALIGN);
}

inline bool MattergenGrdValidateShapeRanges(uint64_t numRows, uint64_t numEdges, uint64_t kmax)
{
    constexpr uint64_t maxU32 = 4294967295ULL;
    if (numRows > maxU32 || numEdges > maxU32 || kmax > maxU32)
    {
        return false;
    }
    return numRows == 0U || (numEdges != 0U && kmax != 0U);
}

inline bool MattergenGrdValidateColumnLayout(uint64_t numCols)
{
    constexpr uint64_t maxU32 = 4294967295ULL;
    return numCols != 0U && numCols <= maxU32 && numCols % 8U == 0U &&
           numCols * sizeof(float) <= MATTERGEN_GRD_COPY_TILE_BYTES;
}

inline bool MattergenGrdComputeOutputWords(uint64_t numEdges, uint64_t kmax, uint64_t numCols, uint64_t& numWords)
{
    constexpr uint64_t maxU32 = 4294967295ULL;
    numWords = 0U;
    if (numEdges == 0U || kmax == 0U)
    {
        return true;
    }
    const uint64_t slots = numEdges * kmax;  // Both factors fit uint32_t.
    if (numCols == 0U || slots > maxU32 / numCols)
    {
        return false;
    }
    numWords = slots * numCols;
    return true;
}

inline void MattergenGrdInitializeSchedule(uint64_t numRows, uint64_t numEdges, uint64_t kmax, uint64_t numCols,
                                           uint64_t numWords, MattergenGrdSchedule& schedule)
{
    schedule = {};
    schedule.numRows = static_cast<uint32_t>(numRows);
    schedule.numEdges = static_cast<uint32_t>(numEdges);
    schedule.kmax = static_cast<uint32_t>(kmax);
    schedule.numCols = static_cast<uint32_t>(numCols);
    schedule.numWords = static_cast<uint32_t>(numWords);
    schedule.flatBytes = MattergenGrdWorkspaceBytes(schedule.numWords, schedule.numRows);
}

inline void MattergenGrdBuildZeroSchedule(uint64_t numWords, uint64_t cores, MattergenGrdSchedule& schedule)
{
    if (numWords == 0U)
    {
        return;
    }
    uint64_t blocks = MattergenGrdCeilDiv(numWords * sizeof(float), MATTERGEN_GRD_ZERO_MIN_BYTES_PER_CORE);
    blocks = blocks == 0U ? 1U : (blocks > cores ? cores : blocks);
    const uint64_t wordsPerCore =
        MattergenGrdAlignUp(MattergenGrdCeilDiv(numWords, blocks), MATTERGEN_GRD_ZERO_WORD_ALIGNMENT);
    schedule.zeroWordsPerCore = static_cast<uint32_t>(wordsPerCore);
    schedule.zeroBlockNum = static_cast<uint32_t>(MattergenGrdCeilDiv(numWords, wordsPerCore));
}

inline void MattergenGrdBuildCopySchedule(uint64_t numRows, uint64_t cores, MattergenGrdSchedule& schedule)
{
    if (numRows == 0U)
    {
        return;
    }
    uint64_t blocks = MattergenGrdCeilDiv(numRows, MATTERGEN_GRD_COPY_MIN_ROWS_PER_CORE);
    blocks = blocks == 0U ? 1U : (blocks > cores ? cores : blocks);
    schedule.rowsPerCore = static_cast<uint32_t>(MattergenGrdCeilDiv(numRows, blocks));
    schedule.copyBlockNum = static_cast<uint32_t>(MattergenGrdCeilDiv(numRows, schedule.rowsPerCore));
}

// Validate before narrowing. The caller separately checks ranks, dtypes, equal
// index lengths, output dimensions and srcRows == numEdges.
inline bool MattergenGrdBuildSchedule(uint64_t numRows, uint64_t numEdges, uint64_t kmax, uint64_t numCols,
                                      uint32_t coreLimit, MattergenGrdSchedule& schedule)
{
    if (!MattergenGrdValidateShapeRanges(numRows, numEdges, kmax) || !MattergenGrdValidateColumnLayout(numCols))
    {
        return false;
    }
    uint64_t numWords = 0U;
    if (!MattergenGrdComputeOutputWords(numEdges, kmax, numCols, numWords))
    {
        return false;
    }
    MattergenGrdInitializeSchedule(numRows, numEdges, kmax, numCols, numWords, schedule);
    const uint64_t cores = coreLimit == 0U ? 1U : coreLimit;
    MattergenGrdBuildZeroSchedule(numWords, cores, schedule);
    MattergenGrdBuildCopySchedule(numRows, cores, schedule);
    schedule.publicBlockNum =
        schedule.zeroBlockNum > schedule.copyBlockNum ? schedule.zeroBlockNum : schedule.copyBlockNum;
    return true;
}

#endif  // MATTERGEN_GATHER_RAGGED_DENSE_TILING_H_

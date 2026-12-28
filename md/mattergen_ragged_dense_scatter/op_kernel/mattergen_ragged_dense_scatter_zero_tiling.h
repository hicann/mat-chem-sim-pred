/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_RAGGED_DENSE_SCATTER_ZERO_KERNEL_TILING_H_
#define MATTERGEN_RAGGED_DENSE_SCATTER_ZERO_KERNEL_TILING_H_

#include <cstdint>

// Field order must match optiling::MattergenRaggedDenseScatterZeroTilingData.
struct MattergenRaggedDenseScatterZeroKernelTiling
{
    uint64_t numWords;
    uint64_t wordsPerCore;
    uint32_t tailU16;
    uint32_t zeroBlocks;
    uint32_t flatBlocks;
    uint32_t rowsPerCore;
    uint32_t numRows;
    uint32_t kmax;
};

#endif  // MATTERGEN_RAGGED_DENSE_SCATTER_ZERO_KERNEL_TILING_H_

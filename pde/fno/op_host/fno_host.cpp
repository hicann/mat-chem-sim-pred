/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fno_host.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "acl/acl.h"

using namespace optiling;

constexpr int32_t FNO_MAX_CORES = 32;
constexpr uint64_t FNO_ALIGNMENT = 32;

static uint64_t AlignUp32(uint64_t value) { return ((value + FNO_ALIGNMENT - 1) / FNO_ALIGNMENT) * FNO_ALIGNMENT; }

extern "C" void aclrtlaunch_fno_forward_kernel(uint32_t blockDim, aclrtStream stream, void* input, void* weights,
                                               void* output, void* tiling);

static int32_t ComputeCoreCount(int32_t batchSize)
{
    uint64_t cores = (static_cast<uint64_t>(batchSize) + 3) / 4;
    return static_cast<int32_t>(std::min(cores, static_cast<uint64_t>(FNO_MAX_CORES)));
}

static uint64_t ComputeWorkspaceSize(int32_t batchSize, int32_t gridDim, int32_t inCh, int32_t outCh, int32_t hiddenCh,
                                     int32_t modes, int32_t& totalWeights)
{
    if (batchSize <= 0 || gridDim <= 0 || inCh <= 0 || outCh <= 0 || hiddenCh <= 0 || modes <= 0)
    {
        return 0;
    }
    // Kernel element and weight indices are signed 32-bit. Check before any
    // narrowing or multiplication with three user-controlled dimensions.
    constexpr uint64_t maxIndex = std::numeric_limits<int32_t>::max();
    uint64_t points = static_cast<uint64_t>(batchSize) * gridDim;
    uint64_t hiddenPoints = static_cast<uint64_t>(hiddenCh) * gridDim;
    uint64_t spectralChannels = static_cast<uint64_t>(hiddenCh) * hiddenCh;
    uint64_t lift = static_cast<uint64_t>(inCh) * hiddenCh + hiddenCh;
    uint64_t project = static_cast<uint64_t>(hiddenCh) * outCh + outCh;
    // These first-stage bounds make each following uint64 multiplication safe.
    if (points > maxIndex || hiddenPoints > maxIndex || spectralChannels > maxIndex || lift > maxIndex ||
        project > maxIndex)
    {
        return 0;
    }
    uint64_t inputElements = points * static_cast<uint64_t>(inCh);
    uint64_t outputElements = points * static_cast<uint64_t>(outCh);
    uint64_t spectralWeights = spectralChannels * static_cast<uint64_t>(modes) * 2;
    if (inputElements > maxIndex || outputElements > maxIndex || spectralWeights > maxIndex)
    {
        return 0;
    }
    uint64_t weights = lift + spectralWeights + project;
    if (weights > maxIndex)
    {
        return 0;
    }
    totalWeights = static_cast<int32_t>(weights);
    uint64_t bufferBytes = AlignUp32(hiddenPoints * sizeof(float));
    uint64_t tilingBytes = AlignUp32(sizeof(FnoTilingData));
    uint64_t buffers = static_cast<uint64_t>(ComputeCoreCount(batchSize)) * 3;
    // hiddenPoints <= INT32_MAX and cores <= 32 bound scratch below 2^40
    // bytes, including alignment and tiling. The uint64 product cannot overflow.
    return tilingBytes + buffers * bufferBytes;
}

extern "C" int32_t aclnnFNOForward(void* inputAddr, void* weightsAddr, void* outputAddr, int32_t batchSize,
                                   int32_t gridDim, int32_t inChannels, int32_t outChannels, int32_t hiddenChannels,
                                   int32_t modes, void* workspaceAddr, uint64_t workspaceSize, void* stream)
{
    int32_t totalWeights = 0;
    uint64_t required =
        ComputeWorkspaceSize(batchSize, gridDim, inChannels, outChannels, hiddenChannels, modes, totalWeights);
    if (required == 0 || inputAddr == nullptr || weightsAddr == nullptr || outputAddr == nullptr ||
        workspaceAddr == nullptr || workspaceSize < required ||
        reinterpret_cast<uintptr_t>(workspaceAddr) % FNO_ALIGNMENT != 0)
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    FnoTilingData tiling;
    tiling.batchSize = batchSize;
    tiling.gridDim = gridDim;
    tiling.inChannels = inChannels;
    tiling.outChannels = outChannels;
    tiling.hiddenChannels = hiddenChannels;
    tiling.modes = modes;
    tiling.coreNum = ComputeCoreCount(batchSize);
    tiling.tileSize = gridDim;
    tiling.totalWeightSize = totalWeights;

    aclError status = aclrtMemcpyAsync(workspaceAddr, workspaceSize, &tiling, sizeof(FnoTilingData),
                                       ACL_MEMCPY_HOST_TO_DEVICE, (aclrtStream)stream);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    status = aclrtSynchronizeStream((aclrtStream)stream);
    if (status != ACL_SUCCESS)
    {
        return status;
    }

    aclrtlaunch_fno_forward_kernel(tiling.coreNum, (aclrtStream)stream, inputAddr, weightsAddr, outputAddr,
                                   workspaceAddr);
    return ACL_SUCCESS;
}

extern "C" uint64_t aclnnFNOForwardGetWorkspaceSize(int32_t batchSize, int32_t gridDim, int32_t inChannels,
                                                    int32_t outChannels, int32_t hiddenChannels, int32_t modes)
{
    int32_t totalWeights = 0;
    return ComputeWorkspaceSize(batchSize, gridDim, inChannels, outChannels, hiddenChannels, modes, totalWeights);
}

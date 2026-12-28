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

#include <cstdint>

namespace qiji_rb_host {

enum RbHostDispatchKind : uint32_t {
    kRbHostLeafF32Nb1 = 1U,
    kRbHostLeafF32Nb2 = 2U,
    kRbHostTinyF32Nb8 = 3U,
    kRbHostMedF32Nb8 = 4U,
    kRbHostLeafF32Nb9To16 = 5U,
    kRbHostLeafF16Nb16 = 6U,
    kRbHostStreamF32Nb8 = 7U,
    kRbHostGeneralStrided = 8U
};

struct RbBatchShapeDesc {
    int64_t batchSize;
    int64_t atomCount;
    int64_t neighborCount;
    int64_t basisCount;
    int64_t envOrder;
    float rCut;
    float rMin;
    bool isFp16;
};

struct RbBatchTilingDesc {
    uint32_t dispatchMode;
    uint32_t blockDim;
    uint64_t totalEdges;
    uint64_t metaWord;
    float rMin;
    float rCut;
    float scaleParam;
    float cScaleParam;
};

struct RbBatchOpSpec {
    const char* opType;
    int32_t minBasisChannels;
    int32_t maxBasisChannels;
    int32_t minEnvOrder;
    int32_t maxEnvOrder;
};

const RbBatchOpSpec& GetRbBatchOpSpec();

bool ValidateRbBatchShape(const RbBatchShapeDesc& shape, uint64_t& totalEdgesOut);

bool InferRbBatchOutputDims(const RbBatchShapeDesc& shape, int64_t outDims[4]);

bool ComputeRbBatchTiling(
    const RbBatchShapeDesc& shape,
    uint32_t maxCores,
    RbBatchTilingDesc& outDesc);

}

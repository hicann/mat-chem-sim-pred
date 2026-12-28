/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_tiling.h"

namespace qiji_rb_host {

const RbBatchOpSpec& GetRbBatchOpSpec()
{
    static const RbBatchOpSpec kSpec = {
        "RadialBasisBatch",
        1,
        16,
        1,
        64
    };
    return kSpec;
}

bool ValidateRbBatchShape(const RbBatchShapeDesc& shape, uint64_t& totalEdgesOut)
{
    const RbBatchOpSpec& spec = GetRbBatchOpSpec();
    if (shape.batchSize <= 0 || shape.atomCount <= 0 || shape.neighborCount <= 0) {
        return false;
    }
    if (shape.basisCount < spec.minBasisChannels || shape.basisCount > spec.maxBasisChannels) {
        return false;
    }
    if (shape.envOrder < spec.minEnvOrder || shape.envOrder > spec.maxEnvOrder) {
        return false;
    }
    if (shape.rCut <= 0.0f || shape.rCut <= shape.rMin) {
        return false;
    }
    uint64_t bn = 0ULL;
    if (__builtin_mul_overflow(static_cast<uint64_t>(shape.batchSize),
                               static_cast<uint64_t>(shape.atomCount), &bn)) {
        return false;
    }
    uint64_t total = 0ULL;
    if (__builtin_mul_overflow(bn, static_cast<uint64_t>(shape.neighborCount), &total)) {
        return false;
    }
    uint64_t outElems = 0ULL;
    if (__builtin_mul_overflow(total, static_cast<uint64_t>(shape.basisCount), &outElems)) {
        return false;
    }
    totalEdgesOut = total;
    return true;
}

bool InferRbBatchOutputDims(const RbBatchShapeDesc& shape, int64_t outDims[4])
{
    uint64_t totalEdges = 0ULL;
    if (outDims == nullptr || !ValidateRbBatchShape(shape, totalEdges)) {
        return false;
    }
    outDims[0] = shape.batchSize;
    outDims[1] = shape.atomCount;
    outDims[2] = shape.neighborCount;
    outDims[3] = shape.basisCount;
    return true;
}

}

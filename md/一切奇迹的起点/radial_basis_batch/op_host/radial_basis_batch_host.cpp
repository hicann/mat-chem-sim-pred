/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "radial_basis_batch_host.h"

#include <cmath>
#include <cstdint>
#include "aclrtlaunch_radial_basis_batch_kernel.h"

namespace qiji_rb_host {

namespace {

struct RbScaleBundle {
    float invSpan;
    float invS2;
    float cScaleU;
    float cScaleQ;
    bool fastScale;
};

bool BuildRbScaleBundle(const RbBatchShapeDesc& shape, RbScaleBundle& bundle)
{
    const double rcD = static_cast<double>(shape.rCut);
    const double spanD = rcD - static_cast<double>(shape.rMin);
    if (spanD <= 0.0 || rcD <= 0.0) {
        return false;
    }
    const double invSpanD = 1.0 / spanD;
    const double invRcD = 1.0 / rcD;
    const double ratioD = spanD * invRcD;
    double invRcPow = 1.0;
    double ratioPow = 1.0;
    for (int64_t k = 0; k < shape.envOrder; ++k) {
        invRcPow *= invRcD;
        ratioPow *= ratioD;
    }
    constexpr double kPiD = 3.14159265358979323846;
    const double signD = ((shape.envOrder & 1) != 0) ? -1.0 : 1.0;
    const double basePref = 0.5 * std::sqrt(2.0 * invSpanD) * kPiD * invSpanD;
    bundle.invSpan = static_cast<float>(invSpanD);
    bundle.invS2 = static_cast<float>(invSpanD * invSpanD);
    bundle.cScaleU = static_cast<float>(signD * ratioPow * basePref);
    bundle.cScaleQ = static_cast<float>(signD * invRcPow * basePref);
    const bool validOrder = (shape.envOrder == 4) || (shape.envOrder == 5);
    const bool validSpan = (spanD >= 1.0e-2) && (spanD <= 1.0e2);
    const bool validRc = (rcD >= 1.0e-2) && (rcD <= 1.0e2);
    bundle.fastScale = validOrder && validSpan && validRc;
    return true;
}

bool PlanBalancedLeafChunk(
    uint64_t totalEdges,
    uint32_t maxCores,
    uint64_t initChunk,
    uint64_t alignMask,
    uint32_t& gridOut,
    uint64_t& chunkOut)
{
    if (maxCores == 0U || initChunk == 0ULL) {
        return false;
    }
    uint64_t chunk = initChunk;
    uint32_t grid = static_cast<uint32_t>((totalEdges + chunk - 1ULL) / chunk);
    if (grid > maxCores) {
        grid = maxCores;
        const uint64_t perCore = (totalEdges + static_cast<uint64_t>(grid) - 1ULL) / static_cast<uint64_t>(grid);
        chunk = (perCore + alignMask) & (~alignMask);
    }
    if (chunk > 256ULL || grid == 0U) {
        return false;
    }
    gridOut = grid;
    chunkOut = chunk;
    return true;
}

bool TrySelectRbSmallLeaf(
    const RbBatchShapeDesc& shape,
    uint64_t totalEdges,
    uint32_t maxCores,
    const RbScaleBundle& scale,
    RbBatchTilingDesc& desc)
{
    if (shape.isFp16) {
        return false;
    }
    const uint64_t ordU64 = static_cast<uint64_t>(static_cast<uint32_t>(shape.envOrder));
    if (shape.basisCount == 1 && totalEdges <= 512ULL) {
        desc.dispatchMode = kRbHostLeafF32Nb1;
        desc.blockDim = 1U;
        desc.metaWord = totalEdges | (ordU64 << 32);
        return true;
    }
    if (shape.basisCount == 2 && totalEdges <= 64ULL) {
        desc.dispatchMode = kRbHostLeafF32Nb2;
        desc.blockDim = 1U;
        desc.metaWord = totalEdges | (ordU64 << 32);
        return true;
    }
    if (shape.basisCount == 8 && totalEdges <= 64ULL) {
        desc.dispatchMode = kRbHostTinyF32Nb8;
        desc.blockDim = 1U;
        desc.metaWord = totalEdges | (ordU64 << 32);
        return true;
    }
    if (shape.basisCount == 8 && totalEdges <= 2048ULL) {
        uint32_t grid = 1U;
        uint64_t chunk = 64ULL;
        if (PlanBalancedLeafChunk(totalEdges, maxCores, 64ULL, 15ULL, grid, chunk)) {
            desc.dispatchMode = kRbHostMedF32Nb8;
            desc.blockDim = grid;
            desc.metaWord = totalEdges | (chunk << 32) | (ordU64 << 48);
            return true;
        }
    }
    (void)scale;
    return false;
}

bool TrySelectRbWideLeaf(
    const RbBatchShapeDesc& shape,
    uint64_t totalEdges,
    uint32_t maxCores,
    RbBatchTilingDesc& desc)
{
    const uint64_t ordU64 = static_cast<uint64_t>(static_cast<uint32_t>(shape.envOrder));
    const uint64_t nbU64 = static_cast<uint64_t>(static_cast<uint32_t>(shape.basisCount));
    if (!shape.isFp16 && shape.basisCount >= 9 && shape.basisCount <= 16 && totalEdges <= 4096ULL) {
        uint32_t grid = 1U;
        uint64_t chunk = totalEdges;
        const uint64_t initChunk = (totalEdges <= 512ULL) ? 64ULL : 128ULL;
        const bool ok = (totalEdges <= 64ULL) ||
                        PlanBalancedLeafChunk(totalEdges, maxCores, initChunk, 7ULL, grid, chunk);
        if (ok) {
            desc.dispatchMode = kRbHostLeafF32Nb9To16;
            desc.blockDim = grid;
            desc.metaWord = totalEdges | (chunk << 32) | (nbU64 << 48) | (ordU64 << 56);
            return true;
        }
        return false;
    }
    if (shape.isFp16 && shape.basisCount == 16 && totalEdges <= 4096ULL) {
        uint32_t grid = 1U;
        uint64_t chunk = totalEdges;
        const bool ok = (totalEdges <= 64ULL) ||
                        PlanBalancedLeafChunk(totalEdges, maxCores, 64ULL, 15ULL, grid, chunk);
        if (ok) {
            desc.dispatchMode = kRbHostLeafF16Nb16;
            desc.blockDim = grid;
            desc.metaWord = totalEdges | (chunk << 32) | (ordU64 << 48);
            return true;
        }
    }
    return false;
}

bool TrySelectRbStreamNb8(
    const RbBatchShapeDesc& shape,
    uint64_t totalEdges,
    uint32_t maxCores,
    RbBatchTilingDesc& desc)
{
    if (shape.isFp16 || shape.basisCount != 8) {
        return false;
    }
    const uint64_t totalChunks = (totalEdges + 15ULL) >> 4;
    uint32_t grid = maxCores;
    if (totalChunks < static_cast<uint64_t>(grid)) {
        grid = static_cast<uint32_t>(totalChunks);
    }
    if (grid == 0U) {
        return false;
    }
    const uint64_t ordU64 = static_cast<uint64_t>(static_cast<uint32_t>(shape.envOrder));
    const uint64_t baseChunks = totalChunks / static_cast<uint64_t>(grid);
    const uint64_t remCores = totalChunks % static_cast<uint64_t>(grid);
    desc.dispatchMode = kRbHostStreamF32Nb8;
    desc.blockDim = grid;
    desc.metaWord = (baseChunks << 20) | (remCores << 4) | (ordU64 & 0xFULL);
    return true;
}

bool SelectRbGeneralPlan(
    const RbBatchShapeDesc& shape,
    uint64_t totalEdges,
    uint32_t maxCores,
    const RbScaleBundle& scale,
    RbBatchTilingDesc& desc)
{
    const uint64_t totalChunks = (totalEdges + 15ULL) >> 4;
    uint32_t grid = 1U;
    if (totalEdges > 64ULL) {
        uint64_t desired = (totalEdges + 63ULL) >> 6;
        if (desired > static_cast<uint64_t>(maxCores)) {
            desired = static_cast<uint64_t>(maxCores);
        }
        if (desired > totalChunks) {
            desired = totalChunks;
        }
        grid = static_cast<uint32_t>((desired > 0ULL) ? desired : 1ULL);
    }
    if (grid == 0U) {
        return false;
    }
    const uint64_t baseChunks = totalChunks / static_cast<uint64_t>(grid);
    const uint64_t remCores = totalChunks % static_cast<uint64_t>(grid);
    const uint64_t fp16Flag = shape.isFp16 ? 1ULL : 0ULL;
    desc.dispatchMode = kRbHostGeneralStrided;
    desc.blockDim = grid;
    desc.metaWord = (baseChunks << 32) |
                    ((remCores & 0xFFFULL) << 20) |
                    ((fp16Flag & 0xFULL) << 16) |
                    ((static_cast<uint64_t>(shape.envOrder) & 0xFFULL) << 8) |
                    (static_cast<uint64_t>(shape.basisCount) & 0xFFULL);
    desc.scaleParam = scale.invSpan;
    desc.cScaleParam = scale.cScaleU;
    return true;
}

}

bool ComputeRbBatchTiling(
    const RbBatchShapeDesc& shape,
    uint32_t maxCores,
    RbBatchTilingDesc& outDesc)
{
    uint64_t totalEdges = 0ULL;
    if (!ValidateRbBatchShape(shape, totalEdges)) {
        return false;
    }
    RbScaleBundle scale;
    if (!BuildRbScaleBundle(shape, scale)) {
        return false;
    }
    const uint32_t coreCap = (maxCores > 0U) ? maxCores : 1U;
    outDesc.totalEdges = totalEdges;
    outDesc.rMin = shape.rMin;
    outDesc.rCut = shape.rCut;
    outDesc.scaleParam = scale.invS2;
    outDesc.cScaleParam = scale.cScaleQ;

    if (scale.fastScale) {
        if (TrySelectRbSmallLeaf(shape, totalEdges, coreCap, scale, outDesc) ||
            TrySelectRbWideLeaf(shape, totalEdges, coreCap, outDesc) ||
            TrySelectRbStreamNb8(shape, totalEdges, coreCap, outDesc)) {
            return true;
        }
    }
    return SelectRbGeneralPlan(shape, totalEdges, coreCap, scale, outDesc);
}

aclError LaunchRadialBasisBatchDirect(
    void* dDev,
    void* idxDev,
    void* rbfDev,
    const RbBatchShapeDesc& shape,
    uint32_t coreLimit,
    aclrtStream stream)
{
    if (dDev == nullptr || idxDev == nullptr || rbfDev == nullptr || stream == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    RbBatchTilingDesc tiling;
    if (!ComputeRbBatchTiling(shape, coreLimit, tiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t ret = aclrtlaunch_radial_basis_batch_kernel(
        tiling.blockDim,
        stream,
        dDev,
        idxDev,
        rbfDev,
        tiling.dispatchMode,
        tiling.totalEdges,
        tiling.metaWord,
        tiling.rMin,
        tiling.rCut,
        tiling.scaleParam,
        tiling.cScaleParam);
    return (ret == 0U) ? ACL_SUCCESS : static_cast<aclError>(ret);
}

aclError aclnnRadialBasisBatch(
    void* dDev,
    void* idxDev,
    void* rbfDev,
    const RbBatchShapeDesc& shape,
    aclrtStream stream)
{
    int32_t devId = 0;
    uint32_t coreNum = 1U;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS) {
        int64_t aivCores = 0;
        if (aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &aivCores) == ACL_SUCCESS &&
            aivCores > 0) {
            coreNum = static_cast<uint32_t>(aivCores);
        }
    }
    return LaunchRadialBasisBatchDirect(dDev, idxDev, rbfDev, shape, coreNum, stream);
}

}

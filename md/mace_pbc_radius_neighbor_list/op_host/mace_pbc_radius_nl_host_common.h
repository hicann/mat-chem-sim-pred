/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_PBC_RADIUS_NL_HOST_COMMON_H_
#define MACE_PBC_RADIUS_NL_HOST_COMMON_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "../../common/mace_alignment.h"
#include "../../common/mace_off_host_utils.h"

namespace mace_pbc_host
{
struct PbcCommonAttrs
{
    float cutoff = 0.0F;
    int64_t eMax = 0;
    int64_t maxGraphN = 0;
};

struct PbcShapeInfo
{
    int64_t n = 0;
    int64_t graphs = 0;
    int64_t numShifts = 0;
};

struct PbcGeometry
{
    uint32_t tileJ = 0;
    uint32_t rowsPerBatch = 0;
    uint64_t maskStrideRow = 0;
    uint64_t maskBytes = 0;
};

struct PbcMaskTilingInput
{
    PbcShapeInfo shape;
    PbcCommonAttrs attrs;
    PbcGeometry geometry;
};

constexpr uint64_t kMaxMaskBytes = 1ULL << 30;

inline bool ReadCommonAttrs(gert::TilingContext* context, PbcCommonAttrs& attrs)
{
    if (context == nullptr || context->GetAttrs() == nullptr) return false;
    const float* cutoff = context->GetAttrs()->GetAttrPointer<float>(0);
    const int64_t* eMax = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    const int64_t* maxGraphN = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (cutoff == nullptr || eMax == nullptr || maxGraphN == nullptr || !std::isfinite(*cutoff) || *cutoff <= 0.0F ||
        *eMax < 0 || *eMax > INT32_MAX || *maxGraphN < 1)
        return false;
    attrs.cutoff = *cutoff;
    attrs.eMax = *eMax;
    attrs.maxGraphN = *maxGraphN;
    return true;
}

inline bool ValidateMaskDimensions(const gert::Shape& pos, const gert::Shape& ptr, const gert::Shape& cell,
                                   const gert::Shape& shifts)
{
    return pos.GetDimNum() == 2U && pos.GetDim(1) == 3 && ptr.GetDimNum() == 1U && ptr.GetDim(0) >= 2 &&
           cell.GetDimNum() == 3U && cell.GetDim(1) == 3 && cell.GetDim(2) == 3 && shifts.GetDimNum() == 2U &&
           shifts.GetDim(1) == 3;
}

inline bool ValidateMaskShapeRange(const PbcShapeInfo& info, const gert::Shape& cell)
{
    return info.n >= 1 && info.n <= 4096 && info.graphs >= 1 && info.graphs <= 4096 && cell.GetDim(0) == info.graphs &&
           info.numShifts >= 1 && info.numShifts <= 1024;
}

inline bool ValidateMaskShapes(gert::TilingContext* context, PbcShapeInfo& info)
{
    if (context == nullptr) return false;
    for (size_t i = 0; i < 4U; ++i)
        if (context->GetInputShape(i) == nullptr) return false;
    const auto& pos = context->GetInputShape(0)->GetStorageShape();
    const auto& ptr = context->GetInputShape(1)->GetStorageShape();
    const auto& cell = context->GetInputShape(2)->GetStorageShape();
    const auto& shifts = context->GetInputShape(3)->GetStorageShape();
    if (!ValidateMaskDimensions(pos, ptr, cell, shifts)) return false;
    info.n = pos.GetDim(0);
    info.graphs = ptr.GetDim(0) - 1;
    info.numShifts = shifts.GetDim(0);
    return ValidateMaskShapeRange(info, cell);
}

inline bool BuildGeometry(int64_t n, int64_t numShifts, int64_t maxGraphN, PbcGeometry& geometry)
{
    if (maxGraphN < 1 || maxGraphN > n || maxGraphN > 256) return false;
    geometry.tileJ = std::max(256U, (static_cast<uint32_t>(maxGraphN) + 63U) / 64U * 64U);
    // CWE-20 fix: guard every lane division before deriving the row batch size.
    if (geometry.tileJ == 0U) return false;
    geometry.rowsPerBatch = std::min(8U, 1024U / geometry.tileJ);
    if (geometry.rowsPerBatch == 0U) return false;
    geometry.maskStrideRow = mace_off_host::AlignUp32(static_cast<uint64_t>(maxGraphN) * 2U);
    if (geometry.maskStrideRow > std::numeric_limits<uint32_t>::max()) return false;
    geometry.maskBytes = static_cast<uint64_t>(n) * static_cast<uint64_t>(numShifts) * (geometry.tileJ / 8U);
    return true;
}

inline bool CheckPairBound(int64_t n, int64_t numShifts)
{
    const uint64_t bound = static_cast<uint64_t>(n) * static_cast<uint64_t>(n - 1) * static_cast<uint64_t>(numShifts) +
                           static_cast<uint64_t>(n) * static_cast<uint64_t>(numShifts - 1);
    return bound <= static_cast<uint64_t>(INT32_MAX);
}

inline bool ValidateMaskTilingInput(gert::TilingContext* context, PbcMaskTilingInput& input)
{
    return ValidateMaskShapes(context, input.shape) && ReadCommonAttrs(context, input.attrs) &&
           CheckPairBound(input.shape.n, input.shape.numShifts) &&
           BuildGeometry(input.shape.n, input.shape.numShifts, input.attrs.maxGraphN, input.geometry) &&
           input.geometry.maskBytes <= kMaxMaskBytes;
}

template <typename TilingData>
void ApplyCommonTiling(gert::TilingContext* context, const PbcCommonAttrs& attrs, const PbcShapeInfo& shape,
                       const PbcGeometry& geometry, TilingData& tiling)
{
    const uint32_t blockNum =
        mace_off_host::SelectBlockDim(static_cast<uint32_t>(shape.n), mace_off_host::GetVectorCoreCount(context));
    tiling.set_blockNum(blockNum);
    tiling.set_nTotal(static_cast<uint32_t>(shape.n));
    tiling.set_numGraphs(static_cast<uint32_t>(shape.graphs));
    tiling.set_hasPtr(1U);
    tiling.set_eMax(static_cast<uint32_t>(attrs.eMax));
    tiling.set_maskStrideRow(static_cast<uint32_t>(geometry.maskStrideRow));
    tiling.set_numShifts(static_cast<uint32_t>(shape.numShifts));
    tiling.set_tileJ(geometry.tileJ);
    tiling.set_rowsPerBatch(geometry.rowsPerBatch);
    tiling.set_cutoffSq(attrs.cutoff * attrs.cutoff);
    context->SetBlockDim(blockNum);
}

template <typename TilingData>
bool PrepareMaskTiling(gert::TilingContext* context, PbcMaskTilingInput& input, TilingData& tiling)
{
    if (!ValidateMaskTilingInput(context, input)) return false;
    ApplyCommonTiling(context, input.attrs, input.shape, input.geometry, tiling);
    return true;
}

inline ge::graphStatus SetInt32OutputDataTypes(gert::InferDataTypeContext* context, size_t count)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < count; ++i)
    {
        const auto status = context->SetOutputDataType(i, ge::DT_INT32);
        if (status != ge::GRAPH_SUCCESS) return status;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace mace_pbc_host

#endif  // MACE_PBC_RADIUS_NL_HOST_COMMON_H_

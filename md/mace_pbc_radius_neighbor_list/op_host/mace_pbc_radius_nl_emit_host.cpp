/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mace_pbc_radius_nl_emit_tiling.h"
#include "mace_pbc_radius_nl_host_common.h"

namespace
{
bool ValidateEmitDimensions(const gert::Shape& ptr, const gert::Shape& shifts, const gert::Shape& mask,
                            const gert::Shape& counts, const gert::Shape& graphs)
{
    return ptr.GetDimNum() == 1U && ptr.GetDim(0) >= 2 && shifts.GetDimNum() == 2U && shifts.GetDim(1) == 3 &&
           mask.GetDimNum() == 1U && counts.GetDimNum() == 1U && graphs.GetDimNum() == 1U &&
           counts.GetDim(0) == graphs.GetDim(0);
}

bool ReadEmitShape(gert::TilingContext* context, mace_pbc_host::PbcShapeInfo& shape, int64_t& maskBytes)
{
    if (context == nullptr) return false;
    for (size_t i = 0; i < 5U; ++i)
        if (context->GetInputShape(i) == nullptr) return false;
    const auto& ptr = context->GetInputShape(0)->GetStorageShape();
    const auto& shifts = context->GetInputShape(1)->GetStorageShape();
    const auto& mask = context->GetInputShape(2)->GetStorageShape();
    const auto& counts = context->GetInputShape(3)->GetStorageShape();
    const auto& graphs = context->GetInputShape(4)->GetStorageShape();
    if (!ValidateEmitDimensions(ptr, shifts, mask, counts, graphs)) return false;
    shape.n = counts.GetDim(0);
    shape.graphs = ptr.GetDim(0) - 1;
    shape.numShifts = shifts.GetDim(0);
    maskBytes = mask.GetDim(0);
    return true;
}

bool ValidateEmitGeometry(gert::TilingContext* context, const mace_pbc_host::PbcShapeInfo& shape, int64_t maskBytes,
                          mace_pbc_host::PbcCommonAttrs& attrs, mace_pbc_host::PbcGeometry& geometry)
{
    if (shape.n < 1 || shape.n > 4096 || shape.graphs < 1 || shape.graphs > 4096 || shape.numShifts < 1 ||
        shape.numShifts > 1024)
        return false;
    return mace_pbc_host::ReadCommonAttrs(context, attrs) &&
           mace_pbc_host::BuildGeometry(shape.n, shape.numShifts, attrs.maxGraphN, geometry) &&
           maskBytes == static_cast<int64_t>(geometry.maskBytes);
}

bool ValidateAndBuild(gert::TilingContext* context, optiling::MacePbcRadiusNlEmitTilingData& tiling)
{
    mace_pbc_host::PbcShapeInfo shape;
    int64_t maskBytes = 0;
    if (!ReadEmitShape(context, shape, maskBytes)) return false;
    mace_pbc_host::PbcCommonAttrs attrs;
    mace_pbc_host::PbcGeometry geometry;
    if (!ValidateEmitGeometry(context, shape, maskBytes, attrs, geometry)) return false;
    mace_pbc_host::ApplyCommonTiling(context, attrs, shape, geometry, tiling);
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MacePbcRadiusNlEmitTiling(gert::TilingContext* context)
{
    MacePbcRadiusNlEmitTilingData tiling;
    if (!ValidateAndBuild(context, tiling)) return ge::GRAPH_FAILED;
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMacePbcRadiusNlEmitShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr || context->GetOutputShape(2) == nullptr ||
        context->GetOutputShape(3) == nullptr || context->GetAttrs() == nullptr)
        return GRAPH_FAILED;
    const auto* eMax = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (eMax == nullptr || *eMax < 0 || *eMax > INT32_MAX) return GRAPH_FAILED;
    const auto& ptr = *context->GetInputShape(0);
    if (ptr.GetDimNum() != 1U || ptr.GetDim(0) < 2) return GRAPH_FAILED;
    *context->GetOutputShape(0) = gert::Shape({2, *eMax});
    *context->GetOutputShape(1) = gert::Shape({*eMax});
    *context->GetOutputShape(2) = gert::Shape({ptr.GetDim(0) - 1});
    *context->GetOutputShape(3) = gert::Shape({1});
    return GRAPH_SUCCESS;
}

graphStatus InferMacePbcRadiusNlEmitDataType(gert::InferDataTypeContext* context)
{
    return mace_pbc_host::SetInt32OutputDataTypes(context, 4U);
}
}  // namespace ge

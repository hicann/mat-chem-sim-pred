/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mace_pbc_radius_nl_host_common.h"
#include "mace_pbc_radius_nl_mask_tiling.h"

namespace optiling
{
ge::graphStatus MacePbcRadiusNlMaskTiling(gert::TilingContext* context)
{
    MacePbcRadiusNlMaskTilingData tiling;
    mace_pbc_host::PbcMaskTilingInput input;
    if (!mace_pbc_host::PrepareMaskTiling(context, input, tiling)) return ge::GRAPH_FAILED;
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMacePbcRadiusNlMaskShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(3) == nullptr ||
        context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr ||
        context->GetOutputShape(2) == nullptr || context->GetAttrs() == nullptr)
        return GRAPH_FAILED;
    const auto* maxGraphN = context->GetAttrs()->GetAttrPointer<int64_t>(2);
    if (maxGraphN == nullptr) return GRAPH_FAILED;
    const auto& pos = *context->GetInputShape(0);
    const auto& shifts = *context->GetInputShape(3);
    if (pos.GetDimNum() != 2U || shifts.GetDimNum() != 2U) return GRAPH_FAILED;
    mace_pbc_host::PbcGeometry geometry;
    if (!mace_pbc_host::BuildGeometry(pos.GetDim(0), shifts.GetDim(0), *maxGraphN, geometry) ||
        geometry.maskBytes > mace_pbc_host::kMaxMaskBytes)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = gert::Shape({static_cast<int64_t>(geometry.maskBytes)});
    *context->GetOutputShape(1) = gert::Shape({pos.GetDim(0)});
    *context->GetOutputShape(2) = gert::Shape({pos.GetDim(0)});
    return GRAPH_SUCCESS;
}

graphStatus InferMacePbcRadiusNlMaskDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return GRAPH_FAILED;
    if (context->SetOutputDataType(0, ge::DT_UINT8) != GRAPH_SUCCESS) return GRAPH_FAILED;
    if (context->SetOutputDataType(1, ge::DT_INT32) != GRAPH_SUCCESS) return GRAPH_FAILED;
    return context->SetOutputDataType(2, ge::DT_INT32);
}
}  // namespace ge

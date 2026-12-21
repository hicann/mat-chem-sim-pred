/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mace_pbc_radius_neighbor_list_tiling.h"
#include "mace_pbc_radius_nl_host_common.h"

namespace
{
bool ValidateAndBuild(gert::TilingContext* context, optiling::MacePbcRadiusNeighborListTilingData& tiling,
                      uint64_t& workspaceBytes)
{
    mace_pbc_host::PbcMaskTilingInput input;
    if (!mace_pbc_host::PrepareMaskTiling(context, input, tiling)) return false;
    workspaceBytes = input.geometry.maskBytes +
                     2U * mace_off_host::AlignUp32(static_cast<uint64_t>(input.shape.n) * sizeof(int32_t)) +
                     mace_off_host::AlignUp32(static_cast<uint64_t>(input.attrs.eMax) * sizeof(int32_t));
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MacePbcRadiusNeighborListTiling(gert::TilingContext* context)
{
    MacePbcRadiusNeighborListTilingData tiling;
    uint64_t workspaceBytes = 0;
    if (!ValidateAndBuild(context, tiling, workspaceBytes) ||
        !mace_off_host::SetWorkspaceBytes(context, workspaceBytes))
        return ge::GRAPH_FAILED;
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMacePbcRadiusNeighborListShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(1) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr || context->GetOutputShape(2) == nullptr ||
        context->GetOutputShape(3) == nullptr || context->GetAttrs() == nullptr)
        return GRAPH_FAILED;
    const auto* eMax = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (eMax == nullptr || *eMax < 0 || *eMax > INT32_MAX) return GRAPH_FAILED;
    const auto& ptr = *context->GetInputShape(1);
    if (ptr.GetDimNum() != 1U || ptr.GetDim(0) < 2) return GRAPH_FAILED;
    *context->GetOutputShape(0) = gert::Shape({2, *eMax});
    *context->GetOutputShape(1) = gert::Shape({3, *eMax});
    *context->GetOutputShape(2) = gert::Shape({ptr.GetDim(0) - 1});
    *context->GetOutputShape(3) = gert::Shape({1});
    return GRAPH_SUCCESS;
}

graphStatus InferMacePbcRadiusNeighborListDataType(gert::InferDataTypeContext* context)
{
    return mace_pbc_host::SetInt32OutputDataTypes(context, 4U);
}
}  // namespace ge

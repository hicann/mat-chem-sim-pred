/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>

#include "../op_kernel/mattergen_gather_ragged_dense_tiling.h"
#include "mattergen_gather_ragged_dense_tiling.h"
#include "register/op_def_registry.h"

namespace
{
bool ValidatePublicShapes(const gert::Shape& src, const gert::Shape& idSrc, const gert::Shape& idEdge,
                          const gert::Shape& idSlot, int64_t numEdges, int64_t kmax, MattergenGrdSchedule& schedule)
{
    if (src.GetDimNum() != 2U || idSrc.GetDimNum() != 1U || idEdge.GetDimNum() != 1U || idSlot.GetDimNum() != 1U ||
        src.GetDim(0) < 0 || src.GetDim(1) < 0 || idSrc.GetDim(0) < 0 || numEdges < 0 || kmax < 0 ||
        src.GetDim(0) != numEdges || idEdge.GetDim(0) != idSrc.GetDim(0) || idSlot.GetDim(0) != idSrc.GetDim(0))
    {
        return false;
    }
    return MattergenGrdBuildSchedule(static_cast<uint64_t>(idSrc.GetDim(0)), static_cast<uint64_t>(numEdges),
                                     static_cast<uint64_t>(kmax), static_cast<uint64_t>(src.GetDim(1)), 1U, schedule);
}
}  // namespace

namespace optiling
{
ge::graphStatus MattergenGatherRaggedDenseTiling(gert::TilingContext* context)
{
    // This resource-only public entry cannot encode the ordered Zero/GatherCopy
    // launches without a prohibited grid-wide barrier. Use public ACLNN instead.
    (void)context;
    return ge::GRAPH_FAILED;
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenGatherRaggedDenseShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 4U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return GRAPH_FAILED;
        }
    }
    const auto* numEdges = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto* kmax = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (numEdges == nullptr || kmax == nullptr)
    {
        return GRAPH_FAILED;
    }
    MattergenGrdSchedule schedule;
    if (!ValidatePublicShapes(*context->GetInputShape(0), *context->GetInputShape(1), *context->GetInputShape(2),
                              *context->GetInputShape(3), *numEdges, *kmax, schedule))
    {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = gert::Shape({*numEdges, *kmax, context->GetInputShape(0)->GetDim(1)});
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenGatherRaggedDenseDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

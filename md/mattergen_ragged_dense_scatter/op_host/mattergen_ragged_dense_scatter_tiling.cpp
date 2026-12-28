/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mattergen_ragged_dense_scatter_tiling.h"

#include "mattergen_ragged_dense_scatter_host_common.h"

namespace optiling
{
ge::graphStatus MattergenRaggedDenseScatterTiling(gert::TilingContext* context)
{
    (void)context;
    // Public OpDef graph mode is unsupported. Use public ACLNN, which composes
    // the internal Zero/Copy executors on the caller's stream.
    return ge::GRAPH_FAILED;
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenRaggedDenseScatterShape(gert::InferShapeContext* context)
{
    using namespace mattergen_rds_detail;
    if (context == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 3U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return GRAPH_FAILED;
        }
    }
    const auto& src = *context->GetInputShape(0);
    const auto& idEdge = *context->GetInputShape(1);
    const auto& idSlot = *context->GetInputShape(2);
    if (src.GetDimNum() != 2U || !IsVector(idEdge, src.GetDim(0)) || !IsVector(idSlot, src.GetDim(0)))
    {
        return GRAPH_FAILED;
    }
    return MakeDenseShape(src, context->GetAttrs(), *context->GetOutputShape(0)) ? GRAPH_SUCCESS : GRAPH_FAILED;
}

graphStatus InferMattergenRaggedDenseScatterDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

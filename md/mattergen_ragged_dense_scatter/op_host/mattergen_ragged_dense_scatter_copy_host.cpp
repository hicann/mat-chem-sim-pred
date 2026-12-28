/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../common/mattergen_op_host_utils.h"
#include "mattergen_ragged_dense_scatter_copy_tiling.h"
#include "mattergen_ragged_dense_scatter_host_common.h"

namespace optiling
{
ge::graphStatus MattergenRaggedDenseScatterCopyTiling(gert::TilingContext* context)
{
    using namespace mattergen_rds_detail;
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 2U; ++i)
    {
        if (context->GetInputShape(i) == nullptr || context->GetInputDesc(i) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetOutputShape(0) == nullptr || context->GetOutputDesc(0) == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    int64_t numEdges = 0;
    int64_t kmax = 0;
    uint64_t elementSize = 0U;
    uint32_t dtype = 0U;
    Plan plan;
    if (!GetAttrs(context->GetAttrs(), numEdges, kmax) || context->GetInputDesc(1)->GetDataType() != ge::DT_INT64 ||
        !ElementSize(context->GetInputDesc(0)->GetDataType(), elementSize) ||
        !DtypeCode(context->GetInputDesc(0)->GetDataType(), dtype) ||
        context->GetOutputDesc(0)->GetDataType() != context->GetInputDesc(0)->GetDataType() ||
        !ValidateCopyShapes(context->GetInputShape(0)->GetStorageShape(), context->GetInputShape(1)->GetStorageShape(),
                            context->GetOutputShape(0)->GetStorageShape(), numEdges, kmax, elementSize,
                            mattergen_host::GetVectorCoreCount(context), plan))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenRaggedDenseScatterCopyTilingData tiling;
    tiling.set_outputRows(plan.outputRows);
    tiling.set_copyBlocks(plan.copyBlocks);
    tiling.set_rowsPerCore(plan.rowsPerCore);
    tiling.set_numRows(plan.numRows);
    tiling.set_numCols(plan.numCols);
    tiling.set_dtype(dtype);
    context->SetBlockDim(plan.copyBlocks);
    return mattergen_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenRaggedDenseScatterCopyShape(gert::InferShapeContext* context)
{
    using namespace mattergen_rds_detail;
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetOutputShape(0) == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto& src = *context->GetInputShape(0);
    if (src.GetDimNum() != 2U || !IsVector(*context->GetInputShape(1), src.GetDim(0)))
    {
        return GRAPH_FAILED;
    }
    gert::Shape denseShape;
    if (!MakeDenseShape(src, context->GetAttrs(), denseShape))
    {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = denseShape;
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenRaggedDenseScatterCopyDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

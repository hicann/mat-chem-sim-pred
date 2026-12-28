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
#include "mattergen_ragged_dense_scatter_host_common.h"
#include "mattergen_ragged_dense_scatter_zero_tiling.h"

namespace
{
template <typename Context>
bool HasInputShape(Context* context, size_t index)
{
    return context->GetInputShape(index) != nullptr;
}
}  // namespace

namespace optiling
{
ge::graphStatus MattergenRaggedDenseScatterZeroTiling(gert::TilingContext* context)
{
    using namespace mattergen_rds_detail;
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 3U; ++i)
    {
        if (!HasInputShape(context, i) || context->GetInputDesc(i) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0U; i < 2U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr || context->GetOutputDesc(i) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
    }
    int64_t numEdges = 0;
    int64_t kmax = 0;
    uint64_t elementSize = 0U;
    Plan plan;
    if (!GetAttrs(context->GetAttrs(), numEdges, kmax) || context->GetInputDesc(1)->GetDataType() != ge::DT_INT64 ||
        context->GetInputDesc(2)->GetDataType() != ge::DT_INT64 ||
        !ElementSize(context->GetInputDesc(0)->GetDataType(), elementSize) ||
        context->GetOutputDesc(0)->GetDataType() != context->GetInputDesc(0)->GetDataType() ||
        context->GetOutputDesc(1)->GetDataType() != ge::DT_INT64 ||
        !ValidateCommonShapes(
            context->GetInputShape(0)->GetStorageShape(), context->GetInputShape(1)->GetStorageShape(),
            context->GetInputShape(2)->GetStorageShape(), context->GetOutputShape(0)->GetStorageShape(), numEdges, kmax,
            elementSize, mattergen_host::GetVectorCoreCount(context), plan) ||
        !IsVector(context->GetOutputShape(1)->GetStorageShape(), plan.numRows))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenRaggedDenseScatterZeroTilingData tiling;
    tiling.set_numWords(plan.numWords);
    tiling.set_wordsPerCore(plan.wordsPerCore);
    tiling.set_tailU16(plan.tailU16);
    tiling.set_zeroBlocks(plan.zeroBlocks);
    tiling.set_flatBlocks(plan.copyBlocks);
    tiling.set_rowsPerCore(plan.rowsPerCore);
    tiling.set_numRows(plan.numRows);
    tiling.set_kmax(plan.kmax);
    context->SetBlockDim(plan.gridDim);
    return mattergen_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenRaggedDenseScatterZeroShape(gert::InferShapeContext* context)
{
    using namespace mattergen_rds_detail;
    if (context == nullptr || context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr)
    {
        return GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 3U; ++i)
    {
        if (!HasInputShape(context, i))
        {
            return GRAPH_FAILED;
        }
    }
    const auto& src = *context->GetInputShape(0);
    if (src.GetDimNum() != 2U || !IsVector(*context->GetInputShape(1), src.GetDim(0)) ||
        !IsVector(*context->GetInputShape(2), src.GetDim(0)))
    {
        return GRAPH_FAILED;
    }
    if (!MakeDenseShape(src, context->GetAttrs(), *context->GetOutputShape(0)))
    {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(1) = gert::Shape({src.GetDim(0)});
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenRaggedDenseScatterZeroDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    const graphStatus status = context->SetOutputDataType(0, context->GetInputDataType(0));
    return status == GRAPH_SUCCESS ? context->SetOutputDataType(1, ge::DT_INT64) : status;
}
}  // namespace ge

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

#include "../../common/mattergen_op_host_utils.h"
#include "../op_kernel/mattergen_gather_ragged_dense_tiling.h"
#include "mattergen_gather_ragged_dense_gather_copy_tiling.h"

namespace optiling
{
ge::graphStatus MattergenGatherRaggedDenseGatherCopyTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 3U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
    }
    const auto& src = context->GetInputShape(0)->GetStorageShape();
    const auto& idSrc = context->GetInputShape(1)->GetStorageShape();
    const auto& flat = context->GetInputShape(2)->GetStorageShape();
    const auto* numEdges = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto* kmax = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (src.GetDimNum() != 2U || idSrc.GetDimNum() != 1U || flat.GetDimNum() != 1U || numEdges == nullptr ||
        kmax == nullptr || *numEdges < 0 || *kmax < 0 || src.GetDim(0) != *numEdges || src.GetDim(1) < 0 ||
        idSrc.GetDim(0) < 0 || flat.GetDim(0) != idSrc.GetDim(0))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenGrdSchedule schedule;
    if (!MattergenGrdBuildSchedule(static_cast<uint64_t>(idSrc.GetDim(0)), static_cast<uint64_t>(*numEdges),
                                   static_cast<uint64_t>(*kmax), static_cast<uint64_t>(src.GetDim(1)),
                                   mattergen_host::GetVectorCoreCount(context), schedule))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenGatherRaggedDenseGatherCopyTilingData tiling;
    tiling.set_numRows(schedule.numRows);
    tiling.set_numEdges(schedule.numEdges);
    tiling.set_kmax(schedule.kmax);
    tiling.set_numCols(schedule.numCols);
    tiling.set_rowsPerCore(schedule.rowsPerCore);
    tiling.set_blockNum(schedule.copyBlockNum);
    context->SetBlockDim(schedule.copyBlockNum);
    if (!mattergen_host::SetWorkspaceBytes(context, 0U))
    {
        return ge::GRAPH_FAILED;
    }
    return mattergen_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenGatherRaggedDenseGatherCopyShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetOutputShape(0) == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto& src = *context->GetInputShape(0);
    const auto* numEdges = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto* kmax = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (src.GetDimNum() != 2U || numEdges == nullptr || kmax == nullptr || *numEdges < 0 || *kmax < 0)
    {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = gert::Shape({*numEdges, *kmax, src.GetDim(1)});
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenGatherRaggedDenseGatherCopyDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, ge::DT_FLOAT);
}
}  // namespace ge

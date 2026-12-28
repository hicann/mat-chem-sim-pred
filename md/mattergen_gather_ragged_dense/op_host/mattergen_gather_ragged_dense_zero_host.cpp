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
#include "mattergen_gather_ragged_dense_zero_tiling.h"

namespace
{
template <typename Context>
bool HasInputShape(Context* context, size_t index)
{
    return context->GetInputShape(index) != nullptr;
}

bool ReadNonNegativeAttrs(const gert::RuntimeAttrs* attrs, const int64_t*& numEdges, const int64_t*& kmax)
{
    numEdges = attrs->GetAttrPointer<int64_t>(0);
    kmax = attrs->GetAttrPointer<int64_t>(1);
    return numEdges != nullptr && kmax != nullptr && *numEdges >= 0 && *kmax >= 0;
}
}  // namespace

namespace optiling
{
ge::graphStatus MattergenGatherRaggedDenseZeroTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 3U; ++i)
    {
        if (!HasInputShape(context, i))
        {
            return ge::GRAPH_FAILED;
        }
    }
    const auto& src = context->GetInputShape(0)->GetStorageShape();
    const auto& idEdge = context->GetInputShape(1)->GetStorageShape();
    const auto& idSlot = context->GetInputShape(2)->GetStorageShape();
    const int64_t* numEdges = nullptr;
    const int64_t* kmax = nullptr;
    const bool validAttrs = ReadNonNegativeAttrs(context->GetAttrs(), numEdges, kmax);
    if (src.GetDimNum() != 2U || idEdge.GetDimNum() != 1U || idSlot.GetDimNum() != 1U || !validAttrs ||
        src.GetDim(0) != *numEdges || src.GetDim(1) < 0 || idEdge.GetDim(0) < 0 || idSlot.GetDim(0) != idEdge.GetDim(0))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenGrdSchedule schedule;
    if (!MattergenGrdBuildSchedule(static_cast<uint64_t>(idEdge.GetDim(0)), static_cast<uint64_t>(*numEdges),
                                   static_cast<uint64_t>(*kmax), static_cast<uint64_t>(src.GetDim(1)),
                                   mattergen_host::GetVectorCoreCount(context), schedule))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenGatherRaggedDenseZeroTilingData tiling;
    tiling.set_numWords(schedule.numWords);
    tiling.set_zeroWordsPerCore(schedule.zeroWordsPerCore);
    tiling.set_zeroBlockNum(schedule.zeroBlockNum);
    tiling.set_numRows(schedule.numRows);
    tiling.set_kmax(schedule.kmax);
    tiling.set_rowsPerCore(schedule.rowsPerCore);
    tiling.set_copyBlockNum(schedule.copyBlockNum);
    context->SetBlockDim(schedule.publicBlockNum);
    return mattergen_host::SetWorkspaceBytes(context, 0U) ? mattergen_host::StoreTilingData(context, tiling)
                                                          : ge::GRAPH_FAILED;
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenGatherRaggedDenseZeroShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || !HasInputShape(context, 0U) ||
        !HasInputShape(context, 1U) || context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto& src = *context->GetInputShape(0);
    const auto& idEdge = *context->GetInputShape(1);
    const int64_t* numEdges = nullptr;
    const int64_t* kmax = nullptr;
    const bool validAttrs = ReadNonNegativeAttrs(context->GetAttrs(), numEdges, kmax);
    if (src.GetDimNum() != 2U || idEdge.GetDimNum() != 1U || !validAttrs)
    {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = gert::Shape({*numEdges, *kmax, src.GetDim(1)});
    *context->GetOutputShape(1) = gert::Shape({idEdge.GetDim(0)});
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenGatherRaggedDenseZeroDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto status = context->SetOutputDataType(0, ge::DT_FLOAT);
    return status == GRAPH_SUCCESS ? context->SetOutputDataType(1, ge::DT_INT64) : status;
}
}  // namespace ge

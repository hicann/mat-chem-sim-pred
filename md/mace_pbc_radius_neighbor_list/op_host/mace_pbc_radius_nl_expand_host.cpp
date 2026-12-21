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

#include "../../common/mace_off_host_utils.h"
#include "mace_pbc_radius_nl_expand_tiling.h"

namespace optiling
{
ge::graphStatus MacePbcRadiusNlExpandTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
        if (context->GetInputShape(i) == nullptr) return ge::GRAPH_FAILED;
    const auto* eMax = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto& sid = context->GetInputShape(0)->GetStorageShape();
    const auto& shifts = context->GetInputShape(1)->GetStorageShape();
    const auto& total = context->GetInputShape(2)->GetStorageShape();
    if (eMax == nullptr || *eMax < 0 || *eMax > INT32_MAX || sid.GetDimNum() != 1U || sid.GetDim(0) != *eMax ||
        shifts.GetDimNum() != 2U || shifts.GetDim(1) != 3 || total.GetDimNum() != 1U || total.GetDim(0) != 1)
        return ge::GRAPH_FAILED;
    MacePbcRadiusNlExpandTilingData tiling;
    const uint32_t blockNum = mace_off_host::GetVectorCoreCount(context);
    tiling.set_blockNum(blockNum);
    tiling.set_nTotal(0U);
    tiling.set_numGraphs(0U);
    tiling.set_hasPtr(1U);
    tiling.set_eMax(static_cast<uint32_t>(*eMax));
    tiling.set_maskStrideRow(0U);
    tiling.set_numShifts(static_cast<uint32_t>(shifts.GetDim(0)));
    tiling.set_tileJ(256U);
    tiling.set_rowsPerBatch(1U);
    tiling.set_cutoffSq(0.0F);
    context->SetBlockDim(blockNum);
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMacePbcRadiusNlExpandShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetOutputShape(0) == nullptr || context->GetAttrs() == nullptr)
        return GRAPH_FAILED;
    const auto* eMax = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (eMax == nullptr || *eMax < 0) return GRAPH_FAILED;
    *context->GetOutputShape(0) = gert::Shape({3, *eMax});
    return GRAPH_SUCCESS;
}
graphStatus InferMacePbcRadiusNlExpandDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, ge::DT_INT32);
}
}  // namespace ge

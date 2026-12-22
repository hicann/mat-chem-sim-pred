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
#include "mace_sma_bwd_edge_tiling.h"
#include "mace_sma_bwd_shape_validation.h"

using namespace mace_sma_bwd_host;

namespace optiling
{
ge::graphStatus MaceSmaBwdEdgeTiling(gert::TilingContext* context)
{
    uint32_t n = 0, e = 0;
    if (!ValidateEdgeInputs(context, n, e)) return ge::GRAPH_FAILED;
    const uint32_t blockNum = mace_off_host::SelectBlockDim(n, mace_off_host::GetVectorCoreCount(context));
    MaceSmaBwdEdgeTilingData tiling;
    tiling.set_blockNum(blockNum);
    tiling.set_nTotal(n);
    tiling.set_eTotal(e);
    context->SetBlockDim(blockNum);
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceSmaBwdEdgeShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(2) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr || context->GetOutputShape(2) == nullptr)
        return GRAPH_FAILED;
    const auto& y = *context->GetInputShape(2);
    // CWE-20 fix: rank-two input is required before copying metadata and calling SetDim(1, ...).
    if (y.GetDimNum() != 2U || y.GetDim(1) != kNumL) return GRAPH_FAILED;
    *context->GetOutputShape(0) = y;
    *context->GetOutputShape(1) = y;
    *context->GetOutputShape(2) = y;
    context->GetOutputShape(0)->SetDim(1, kWeightStride);
    context->GetOutputShape(1)->SetDim(1, kNumU);
    return GRAPH_SUCCESS;
}
graphStatus InferMaceSmaBwdEdgeDataType(gert::InferDataTypeContext* context) { return InferSmaDataTypes(context); }
}  // namespace ge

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
#include "mace_sc_bwd_a_tiling.h"
#include "mace_sc_bwd_stage_utils.h"

namespace
{
bool ValidateMainShapes(gert::TilingContext* context, int64_t& m)
{
    return mace_sc_bwd_host::HasInputShapes(context, 10U) && mace_sc_bwd_host::ValidateCommonStageShapes(context, m);
}

bool Validate(gert::TilingContext* context, int64_t& m, int64_t& p, int64_t& p2)
{
    return ValidateMainShapes(context, m) && mace_sc_bwd_host::ReadTableSizes(context, 4U, 7U, p, p2, true);
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScBwdATiling(gert::TilingContext* context)
{
    int64_t m = 0, p = 0, p2 = 0;
    if (!Validate(context, m, p, p2)) return ge::GRAPH_FAILED;
    MaceScBwdATilingData tiling;
    return mace_sc_bwd_host::StoreStageTiling(context, m, p, p2, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScBwdAShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    *context->GetOutputShape(1) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}
graphStatus InferMaceScBwdADataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return GRAPH_FAILED;
    const auto a = context->SetOutputDataType(0, context->GetInputDataType(0));
    const auto b = context->SetOutputDataType(1, context->GetInputDataType(0));
    return a == GRAPH_SUCCESS && b == GRAPH_SUCCESS ? GRAPH_SUCCESS : GRAPH_FAILED;
}
}  // namespace ge

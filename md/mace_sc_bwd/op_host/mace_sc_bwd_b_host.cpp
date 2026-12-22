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
#include "mace_sc_bwd_b_tiling.h"
#include "mace_sc_bwd_stage_utils.h"

namespace
{
bool ValidateMainShapes(gert::TilingContext* context, int64_t& m)
{
    using namespace mace_sc_bwd_host;
    if (!HasInputShapes(context, 14U) || !ValidateCommonStageShapes(context, m)) return false;
    const auto& z3 = context->GetInputShape(4)->GetStorageShape();
    const auto& u1 = context->GetInputShape(5)->GetStorageShape();
    return IsVectorOfSize(z3, m) && IsVectorOfSize(u1, 16);
}

bool ValidateIntermediateShapes(gert::TilingContext* context, int64_t m)
{
    for (size_t i : {6U, 7U})
    {
        const auto& shape = context->GetInputShape(i)->GetStorageShape();
        if (!mace_sc_bwd_host::IsMatrixWithRows(shape, 16) || !mace_sc_bwd_host::IsMatrixWithWidth(shape, m))
        {
            return false;
        }
    }
    return true;
}

bool Validate(gert::TilingContext* context, int64_t& m, int64_t& p, int64_t& p2)
{
    return ValidateMainShapes(context, m) && ValidateIntermediateShapes(context, m) &&
           mace_sc_bwd_host::ReadTableSizes(context, 8U, 11U, p, p2, true);
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScBwdBTiling(gert::TilingContext* context)
{
    int64_t m = 0, p = 0, p2 = 0;
    if (!Validate(context, m, p, p2)) return ge::GRAPH_FAILED;
    MaceScBwdBTilingData tiling;
    return mace_sc_bwd_host::StoreStageTiling(context, m, p, p2, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScBwdBShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}
graphStatus InferMaceScBwdBDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

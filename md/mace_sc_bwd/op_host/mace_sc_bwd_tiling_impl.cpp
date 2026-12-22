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
#include <limits>

#include "../../common/mace_off_host_utils.h"
#include "mace_sc_bwd_tiling.h"

namespace optiling
{
ge::graphStatus MaceScBwdTiling(gert::TilingContext* context)
{
    // The formal entry reserves the public binary resource. Full semantics require the
    // ordered Prepare/A/B launches and are available only through the public ACLNN wrapper.
    (void)context;
    return ge::GRAPH_FAILED;
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScBwdShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(1) == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto& x = *context->GetInputShape(1);
    if (x.GetDimNum() != 3U || x.GetDim(1) != 96 || x.GetDim(2) != 16 || x.GetDim(0) < 0)
    {
        return GRAPH_FAILED;
    }
    const int64_t n = x.GetDim(0);
    // CWE-190 fix: reject row counts whose flattened dimension would overflow int64_t.
    if (n > std::numeric_limits<int64_t>::max() / 96) return GRAPH_FAILED;
    *context->GetOutputShape(0) = gert::Shape({16, n * 96});
    return GRAPH_SUCCESS;
}

graphStatus InferMaceScBwdDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(1));
}
}  // namespace ge

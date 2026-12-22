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
#include "mace_sc_gen_a_tiling.h"

namespace
{
bool Validate(gert::TilingContext* context, uint32_t& validNodes)
{
    if (context == nullptr) return false;
    for (size_t i = 0; i < 3U; ++i)
        if (context->GetInputShape(i) == nullptr) return false;
    const auto& xt = context->GetInputShape(0)->GetStorageShape();
    const auto& z1 = context->GetInputShape(1)->GetStorageShape();
    const auto& z2 = context->GetInputShape(2)->GetStorageShape();
    if (xt.GetDimNum() != 3U || z1.GetDimNum() != 3U || z2.GetDimNum() != 3U || xt.GetDim(1) != 16 ||
        xt.GetDim(2) != 96 || z1.GetDim(1) != 23 || z1.GetDim(2) != 96 || z2.GetDim(1) != 4 || z2.GetDim(2) != 96)
        return false;
    const int64_t n = xt.GetDim(0);
    if (n <= 0 || n > 512 || z1.GetDim(0) != n || z2.GetDim(0) != n) return false;
    validNodes = static_cast<uint32_t>(n);
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScGenATiling(gert::TilingContext* context)
{
    uint32_t validNodes = 0;
    if (!Validate(context, validNodes)) return ge::GRAPH_FAILED;
    MaceScGenATilingData tiling;
    tiling.set_blockNum(mace_off_host::GetVectorCoreCount(context));
    tiling.set_node0(0U);
    tiling.set_validNodes(validNodes);
    tiling.set_mc(validNodes * 96U);
    tiling.set_pad0(0U);
    tiling.set_pad1(0U);
    context->SetBlockDim(mace_off_host::GetVectorCoreCount(context));
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScGenAShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
        return GRAPH_FAILED;
    const auto& xt = *context->GetInputShape(0);
    if (xt.GetDimNum() != 3U || xt.GetDim(0) < 0 || xt.GetDim(1) != 16 || xt.GetDim(2) != 96) return GRAPH_FAILED;
    const int64_t n = xt.GetDim(0);
    // CWE-190 fix: reject row counts whose flattened dimension would overflow int64_t.
    if (n > std::numeric_limits<int64_t>::max() / 96) return GRAPH_FAILED;
    *context->GetOutputShape(0) = gert::Shape({384, n * 96});
    return GRAPH_SUCCESS;
}
graphStatus InferMaceScGenADataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

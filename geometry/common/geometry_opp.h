/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/tilingdata_base.h"

namespace geometry_opp
{
inline const gert::Shape* Input(gert::InferShapeContext* ctx, size_t index)
{
    return ctx->GetInputShape(index);
}

inline const gert::Shape* Input(gert::TilingContext* ctx, size_t index)
{
    const auto* shape = ctx->GetInputShape(index);
    return shape == nullptr ? nullptr : &shape->GetStorageShape();
}

inline bool Output(gert::InferShapeContext* ctx, size_t index, std::initializer_list<int64_t> dims)
{
    auto* shape = ctx->GetOutputShape(index);
    if (shape == nullptr) return false;
    shape->SetDimNum(dims.size());
    size_t axis = 0;
    for (auto dim : dims) shape->SetDim(axis++, dim);
    return true;
}

inline bool Output(gert::TilingContext* ctx, size_t index, std::initializer_list<int64_t> dims)
{
    const auto* output = ctx->GetOutputShape(index);
    if (output == nullptr || output->GetStorageShape().GetDimNum() != dims.size()) return false;
    size_t axis = 0;
    for (auto dim : dims)
    {
        if (output->GetStorageShape().GetDim(axis++) != dim) return false;
    }
    return true;
}

template <ge::DataType Type, size_t Count>
ge::graphStatus InferTypes(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < Count; ++i) ctx->SetOutputDataType(i, Type);
    return ge::GRAPH_SUCCESS;
}

template <typename Data>
ge::graphStatus Save(gert::TilingContext* ctx, Data& data, uint32_t blocks)
{
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr)
        return ge::GRAPH_FAILED;
    workspace[0] = 0;
    ctx->SetBlockDim(blocks);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace geometry_opp

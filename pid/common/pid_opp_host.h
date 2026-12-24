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

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/tilingdata_base.h"
#include "pid_scalar_host.h"

namespace pid_opp {
using Dims = std::initializer_list<int64_t>;

inline bool Matches(const gert::Shape& shape, Dims dims)
{
    if (shape.GetDimNum() != dims.size()) return false;
    size_t axis = 0;
    int64_t elements = 1;
    for (auto dim : dims) {
        if (dim <= 0 || shape.GetDim(axis++) != dim || elements > INT64_MAX / 4 / dim) return false;
        elements *= dim;
    }
    return true;
}

inline bool Input(gert::InferShapeContext* ctx, size_t index, Dims dims)
{
    const auto* shape = ctx->GetInputShape(index);
    return shape != nullptr && Matches(*shape, dims);
}

inline bool Input(gert::TilingContext* ctx, size_t index, Dims dims)
{
    const auto* shape = ctx->GetInputShape(index);
    return shape != nullptr && Matches(shape->GetStorageShape(), dims);
}

inline bool Output(gert::InferShapeContext* ctx, size_t index, Dims dims)
{
    auto* shape = ctx->GetOutputShape(index);
    if (shape == nullptr) return false;
    shape->SetDimNum(dims.size());
    size_t axis = 0;
    for (auto dim : dims) shape->SetDim(axis++, dim);
    return Matches(*shape, dims);
}

inline bool Output(gert::TilingContext* ctx, size_t index, Dims dims)
{
    const auto* shape = ctx->GetOutputShape(index);
    return shape != nullptr && Matches(shape->GetStorageShape(), dims);
}

template <typename Context>
inline bool Positive(Context* ctx, size_t index, uint32_t& out)
{
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) return false;
    const auto* value = ctx->GetAttrs()->GetInt(index);
    if (value == nullptr || *value <= 0 || *value > UINT32_MAX) return false;
    out = static_cast<uint32_t>(*value);
    return true;
}

template <typename Data>
inline void SetResidualTiling(Data& data, uint32_t batch, uint32_t samples, uint32_t lag)
{
    data.set_batch(batch);
    data.set_sample_count(samples);
    data.set_max_lag(lag);
    data.set_core_num(pid_scalar::kSingleCore);
    data.set_metric_count(8);
}

template <ge::DataType... Types>
ge::graphStatus InferTypes(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) return ge::GRAPH_FAILED;
    size_t index = 0;
    for (auto type : {Types...}) ctx->SetOutputDataType(index++, type);
    return ge::GRAPH_SUCCESS;
}

template <typename Data, bool (*Validate)(gert::InferShapeContext*, Data&)>
ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    Data data;
    return Validate(ctx, data) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

template <typename Data, bool (*Validate)(gert::TilingContext*, Data&)>
ge::graphStatus Tile(gert::TilingContext* ctx)
{
    Data data;
    if (!Validate(ctx, data)) return ge::GRAPH_FAILED;
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr)
        return ge::GRAPH_FAILED;
    workspace[0] = 0;
    ctx->SetBlockDim(data.get_core_num());
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace pid_opp

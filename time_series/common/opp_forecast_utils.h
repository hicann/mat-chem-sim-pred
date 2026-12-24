/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_OPP_FORECAST_UTILS_H
#define TIME_SERIES_OPP_FORECAST_UTILS_H

#include <cstdint>
#include <initializer_list>
#include "op_host_utils.h"

namespace timeseries_host {

inline bool ReadIntAttr(const gert::RuntimeAttrs* attrs, size_t index, int64_t low, int64_t high, int64_t& value)
{
    const auto* attr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(index);
    if (attr == nullptr || *attr < low || *attr > high) {
        return false;
    }
    value = *attr;
    return true;
}

template <typename Params>
inline bool ReadPatchCounts(const gert::RuntimeAttrs* attrs, int64_t maxInput, Params& p)
{
    return ReadIntAttr(attrs, 0, 1, 4096, p.batch) &&
           ReadIntAttr(attrs, 1, 1, maxInput, p.input_patches) &&
           ReadIntAttr(attrs, 2, p.input_patches, 2 * p.input_patches, p.output_patches);
}

inline bool Matches(const gert::StorageShape* tensor, std::initializer_list<int64_t> dims)
{
    if (tensor == nullptr || tensor->GetStorageShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t i = 0;
    for (int64_t dim : dims) {
        if (tensor->GetStorageShape().GetDim(i++) != dim) {
            return false;
        }
    }
    return true;
}

// Inference and tiling use the same output dimensions, in registration order.
inline bool OutputShape(gert::TilingContext* context, size_t index, std::initializer_list<int64_t> dims)
{
    return Matches(context->GetOutputShape(index), dims);
}

inline bool OutputShape(gert::InferShapeContext* context, size_t index, std::initializer_list<int64_t> dims)
{
    auto* shape = context->GetOutputShape(index);
    if (shape == nullptr) {
        return false;
    }
    shape->SetDimNum(dims.size());
    size_t i = 0;
    for (int64_t dim : dims) {
        shape->SetDim(i++, dim);
    }
    return true;
}

template <typename Params, bool (*Read)(const gert::RuntimeAttrs*, Params&),
          bool (*SetOutputs)(gert::InferShapeContext*, const Params&)>
inline ge::graphStatus InferForecastShape(gert::InferShapeContext* context)
{
    Params p{};
    if (context == nullptr || !Read(context->GetAttrs(), p) || !SetOutputs(context, p)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

template <typename TilingData>
inline ge::graphStatus FinishForecastTiling(gert::TilingContext* context, TilingData& data, uint32_t work)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    context->SetBlockDim(SelectBlockDim(work, GetVectorCoreCount(context)));
    return StoreTilingData(context, data);
}

template <size_t Inputs, size_t Outputs>
inline ge::graphStatus InferFloatTypes(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < Inputs; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT) {
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0; i < Outputs; ++i) {
        if (context->SetOutputDataType(i, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace timeseries_host

#endif  // TIME_SERIES_OPP_FORECAST_UTILS_H

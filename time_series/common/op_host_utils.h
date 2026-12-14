/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_FORECAST_OP_HOST_UTILS_H
#define TIME_SERIES_FORECAST_OP_HOST_UTILS_H

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace timeseries_host {

inline uint32_t SelectBlockDim(uint32_t workItems, uint32_t coreLimit)
{
    if (workItems == 0U || coreLimit == 0U) {
        return 1U;
    }
    return workItems < coreLimit ? workItems : coreLimit;
}

inline uint32_t GetVectorCoreCount(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return 1U;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    return platform.GetCoreNumAiv();
}

template <typename TilingData>
inline ge::graphStatus StoreTilingData(gert::TilingContext* context, TilingData& tiling)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CopyFirstInputShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CopyFirstInputDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

inline ge::graphStatus InferElementwiseShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return CopyFirstInputShape(context);
}

inline ge::graphStatus InferElementwiseDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? ge::GRAPH_FAILED : CopyFirstInputDataType(context);
}

inline bool GetMatchingInputLength(const gert::TilingContext* context, size_t inputCount, uint32_t& length)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr) {
        return false;
    }
    const auto& first = context->GetInputShape(0)->GetStorageShape();
    const size_t rank = first.GetDimNum();
    for (size_t input = 1; input < inputCount; ++input) {
        const auto* storage = context->GetInputShape(input);
        if (storage == nullptr || storage->GetStorageShape().GetDimNum() != rank) {
            return false;
        }
        for (size_t i = 0; i < rank; ++i) {
            if (storage->GetStorageShape().GetDim(i) != first.GetDim(i)) {
                return false;
            }
        }
    }
    uint64_t total = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = first.GetDim(i);
        if (dim <= 0 || static_cast<uint64_t>(dim) > UINT32_MAX / total) {
            return false;
        }
        total *= static_cast<uint64_t>(dim);
    }
    length = static_cast<uint32_t>(total);
    return true;
}

template <typename TilingData>
inline ge::graphStatus BuildElementwiseTiling(gert::TilingContext* context, uint32_t totalLength,
                                             uint32_t defaultAttr)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* attr = attrs == nullptr ? nullptr : attrs->GetInt(0);
    const uint32_t tileNum = (totalLength + 1023U) / 1024U;
    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_attrParam(attr != nullptr && *attr > 0 ? static_cast<uint32_t>(*attr) : defaultAttr);
    tiling.set_tileNum(tileNum == 0 ? 1U : tileNum);

    context->SetBlockDim(40);
    return StoreTilingData(context, tiling);
}

template <typename TilingData>
inline ge::graphStatus BuildFirstInputElementwiseTiling(gert::TilingContext* context, uint32_t defaultAttr)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = 1;
    const auto& shape = context->GetInputShape(0)->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }
    return BuildElementwiseTiling<TilingData>(context, totalLength, defaultAttr);
}

inline ge::graphStatus InferScanOutputShape(gert::InferShapeContext* context, uint32_t hiddenDivisor)
{
    if (context == nullptr || hiddenDivisor == 0U) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* inputShape = context->GetInputShape(0);
    const gert::Shape* weightShape = context->GetInputShape(1);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || weightShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (inputShape->GetDimNum() < 1U || weightShape->GetDimNum() < 2U) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    outputShape->SetDim(inputShape->GetDimNum() - 1, weightShape->GetDim(1) / hiddenDivisor);
    return ge::GRAPH_SUCCESS;
}

template <typename TilingData>
inline ge::graphStatus BuildScanTiling(gert::TilingContext* context, uint32_t hiddenDivisor)
{
    if (context == nullptr || hiddenDivisor == 0U) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& inputShape = context->GetInputShape(0)->GetStorageShape();
    const auto& weightShape = context->GetInputShape(1)->GetStorageShape();
    if (inputShape.GetDimNum() < 3U || weightShape.GetDimNum() < 2U) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t batch = static_cast<uint32_t>(inputShape.GetDim(0));

    TilingData tiling;
    tiling.set_batch(batch);
    tiling.set_length(static_cast<uint32_t>(inputShape.GetDim(1)));
    tiling.set_in_size(static_cast<uint32_t>(inputShape.GetDim(2)));
    tiling.set_hidden(static_cast<uint32_t>(weightShape.GetDim(1)) / hiddenDivisor);

    context->SetBlockDim(SelectBlockDim(batch, 32U));
    return StoreTilingData(context, tiling);
}

}  // namespace timeseries_host

#endif  // TIME_SERIES_FORECAST_OP_HOST_UTILS_H

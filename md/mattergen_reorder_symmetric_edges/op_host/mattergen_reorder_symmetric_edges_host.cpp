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
#include <initializer_list>
#include <limits>

#include "../../common/mattergen_op_host_utils.h"
#include "mattergen_reorder_symmetric_edges_tiling.h"

namespace
{
constexpr int64_t kMaxSize = std::numeric_limits<int32_t>::max();

bool IsShape(const gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size())
    {
        return false;
    }
    size_t i = 0;
    for (const int64_t dim : dims)
    {
        if (shape.GetDim(i++) != dim)
        {
            return false;
        }
    }
    return true;
}

ge::graphStatus SetTypes(gert::InferDataTypeContext* context, std::initializer_list<ge::DataType> types)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    size_t i = 0;
    for (const ge::DataType type : types)
    {
        const ge::graphStatus status = context->SetOutputDataType(i++, type);
        if (status != ge::GRAPH_SUCCESS)
        {
            return status;
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool CheckWriteInputPointers(gert::TilingContext* context)
{
    for (size_t i = 0; i < 8U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return false;
        }
    }
    return true;
}

bool ReadWriteCapacity(gert::TilingContext* context, int64_t& capacity)
{
    const int64_t* value = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (value == nullptr || *value < 0 || *value > kMaxSize)
    {
        return false;
    }
    capacity = *value;
    return true;
}

bool ValidateWriteInputShapes(gert::TilingContext* context, int64_t& edges)
{
    const auto& edge = context->GetInputShape(0)->GetStorageShape();
    if (edge.GetDimNum() != 2U || edge.GetDim(0) != 2 || edge.GetDim(1) < 0 || edge.GetDim(1) > kMaxSize)
    {
        return false;
    }
    edges = edge.GetDim(1);
    return IsShape(context->GetInputShape(1)->GetStorageShape(), {edges, 3}) &&
           IsShape(context->GetInputShape(2)->GetStorageShape(), {edges}) &&
           IsShape(context->GetInputShape(3)->GetStorageShape(), {edges, 3});
}

bool ValidateWritePhaseShapes(gert::TilingContext* context, int64_t edges)
{
    return IsShape(context->GetInputShape(4)->GetStorageShape(), {edges}) &&
           IsShape(context->GetInputShape(5)->GetStorageShape(), {edges}) &&
           context->GetInputShape(6)->GetStorageShape().GetDimNum() == 1U &&
           IsShape(context->GetInputShape(7)->GetStorageShape(), {1});
}

bool ValidateWriteOutputShapes(gert::TilingContext* context, int64_t capacity)
{
    for (size_t i = 0; i < 4U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr)
        {
            return false;
        }
    }
    return IsShape(context->GetOutputShape(0)->GetStorageShape(), {2, capacity}) &&
           IsShape(context->GetOutputShape(1)->GetStorageShape(), {capacity, 3}) &&
           IsShape(context->GetOutputShape(2)->GetStorageShape(), {capacity}) &&
           IsShape(context->GetOutputShape(3)->GetStorageShape(), {capacity, 3});
}
}  // namespace

namespace optiling
{
ge::graphStatus MattergenReorderSymmetricEdgesTiling(gert::TilingContext* context)
{
    // The public graph fusion is intentionally not exposed until it has a graph-mode
    // implementation.  ACLNN uses the two internal stages below on one stream.
    (void)context;
    return ge::GRAPH_FAILED;
}

ge::graphStatus MattergenReorderSymmetricEdgesPrepTiling(gert::TilingContext* context)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
    }
    const auto& edge = context->GetInputShape(0)->GetStorageShape();
    const auto& cell = context->GetInputShape(1)->GetStorageShape();
    const auto& neighbors = context->GetInputShape(2)->GetStorageShape();
    if (edge.GetDimNum() != 2U || edge.GetDim(0) != 2 || edge.GetDim(1) < 0 || edge.GetDim(1) > kMaxSize ||
        neighbors.GetDimNum() != 1U || neighbors.GetDim(0) < 0 || neighbors.GetDim(0) > kMaxSize)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t edges = edge.GetDim(1);
    const int64_t images = neighbors.GetDim(0);
    if (!IsShape(cell, {edges, 3}))
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t expected[][2] = {{edges, 0}, {edges, 0}, {images, 0}, {images, 0}};
    for (size_t i = 0; i < 4U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr ||
            !IsShape(context->GetOutputShape(i)->GetStorageShape(), {expected[i][0]}))
        {
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetOutputShape(4) == nullptr || !IsShape(context->GetOutputShape(4)->GetStorageShape(), {1}))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenReorderSymmetricEdgesPrepTilingData tiling;
    tiling.set_numEdges(static_cast<uint32_t>(edges));
    tiling.set_numImages(static_cast<uint32_t>(images));
    context->SetBlockDim(1U);
    return mattergen_host::StoreTilingData(context, tiling);
}

ge::graphStatus MattergenReorderSymmetricEdgesWriteTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    if (!CheckWriteInputPointers(context))
    {
        return ge::GRAPH_FAILED;
    }
    int64_t capacity = 0;
    if (!ReadWriteCapacity(context, capacity))
    {
        return ge::GRAPH_FAILED;
    }
    int64_t edges = 0;
    if (!ValidateWriteInputShapes(context, edges) || !ValidateWritePhaseShapes(context, edges) ||
        !ValidateWriteOutputShapes(context, capacity))
    {
        return ge::GRAPH_FAILED;
    }
    MattergenReorderSymmetricEdgesWriteTilingData tiling;
    tiling.set_numEdges(static_cast<uint32_t>(edges));
    tiling.set_edgeCapacity(static_cast<uint32_t>(capacity));
    context->SetBlockDim(1U);
    return mattergen_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMattergenReorderSymmetricEdgesShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(2) == nullptr ||
        context->GetAttrs() == nullptr)
    {
        return GRAPH_FAILED;
    }
    const int64_t* capacity = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (capacity == nullptr || *capacity < 0)
    {
        return GRAPH_FAILED;
    }
    const auto& neighbors = *context->GetInputShape(2);
    if (neighbors.GetDimNum() != 1U)
    {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < 6U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr)
        {
            return GRAPH_FAILED;
        }
    }
    *context->GetOutputShape(0) = gert::Shape({2, *capacity});
    *context->GetOutputShape(1) = gert::Shape({*capacity, 3});
    *context->GetOutputShape(2) = gert::Shape({neighbors.GetDim(0)});
    *context->GetOutputShape(3) = gert::Shape({*capacity});
    *context->GetOutputShape(4) = gert::Shape({*capacity, 3});
    *context->GetOutputShape(5) = gert::Shape({1});
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenReorderSymmetricEdgesDataType(gert::InferDataTypeContext* context)
{
    return SetTypes(context, {DT_INT64, DT_FLOAT, DT_INT64, DT_FLOAT, DT_FLOAT, DT_INT64});
}

graphStatus InferMattergenReorderSymmetricEdgesPrepShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(2) == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto& edge = *context->GetInputShape(0);
    const auto& neighbors = *context->GetInputShape(2);
    if (edge.GetDimNum() != 2U || edge.GetDim(0) != 2 || neighbors.GetDimNum() != 1U)
    {
        return GRAPH_FAILED;
    }
    const int64_t edges = edge.GetDim(1);
    const int64_t images = neighbors.GetDim(0);
    const gert::Shape shapes[] = {gert::Shape({edges}), gert::Shape({edges}), gert::Shape({images}),
                                  gert::Shape({images}), gert::Shape({1})};
    for (size_t i = 0; i < 5U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr)
        {
            return GRAPH_FAILED;
        }
        *context->GetOutputShape(i) = shapes[i];
    }
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenReorderSymmetricEdgesPrepDataType(gert::InferDataTypeContext* context)
{
    return SetTypes(context, {DT_INT64, DT_INT32, DT_INT64, DT_INT64, DT_INT64});
}

graphStatus InferMattergenReorderSymmetricEdgesWriteShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr)
    {
        return GRAPH_FAILED;
    }
    const int64_t* capacity = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (capacity == nullptr || *capacity < 0)
    {
        return GRAPH_FAILED;
    }
    const gert::Shape shapes[] = {gert::Shape({2, *capacity}), gert::Shape({*capacity, 3}), gert::Shape({*capacity}),
                                  gert::Shape({*capacity, 3})};
    for (size_t i = 0; i < 4U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr)
        {
            return GRAPH_FAILED;
        }
        *context->GetOutputShape(i) = shapes[i];
    }
    return GRAPH_SUCCESS;
}

graphStatus InferMattergenReorderSymmetricEdgesWriteDataType(gert::InferDataTypeContext* context)
{
    return SetTypes(context, {DT_INT64, DT_FLOAT, DT_FLOAT, DT_FLOAT});
}
}  // namespace ge

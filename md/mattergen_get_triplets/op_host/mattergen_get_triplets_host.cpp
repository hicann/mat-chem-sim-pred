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
#include "mattergen_get_triplets_tiling.h"
namespace
{
constexpr int64_t kMaxSize = std::numeric_limits<int32_t>::max();
bool IsShape(const gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (int64_t dim : dims)
        if (shape.GetDim(i++) != dim) return false;
    return true;
}
ge::graphStatus AllInt64(gert::InferDataTypeContext* context, size_t count)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < count; ++i)
    {
        ge::graphStatus status = context->SetOutputDataType(i, ge::DT_INT64);
        if (status != ge::GRAPH_SUCCESS) return status;
    }
    return ge::GRAPH_SUCCESS;
}
bool Attrs(gert::TilingContext* context, int64_t& atoms, int64_t& capacity, bool needAtoms)
{
    if (context == nullptr || context->GetAttrs() == nullptr) return false;
    const int64_t* a = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t* c = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (c == nullptr || *c < 0 || *c > kMaxSize || (needAtoms && (a == nullptr || *a <= 0 || *a > kMaxSize)))
        return false;
    if (a != nullptr) atoms = *a;
    capacity = *c;
    return true;
}
}  // namespace
namespace optiling
{
ge::graphStatus MattergenGetTripletsTiling(gert::TilingContext* context)
{
    (void)context;
    return ge::GRAPH_FAILED;  // Public graph mode is intentionally not implemented.
}
ge::graphStatus MattergenGetTripletsPrepTiling(gert::TilingContext* context)
{
    int64_t atoms = 0;
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputShape(0) == nullptr)
        return ge::GRAPH_FAILED;
    const int64_t* atomPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (atomPtr == nullptr || *atomPtr <= 0 || *atomPtr > kMaxSize) return ge::GRAPH_FAILED;
    atoms = *atomPtr;
    const auto& edge = context->GetInputShape(0)->GetStorageShape();
    if (edge.GetDimNum() != 2U || edge.GetDim(0) != 2 || edge.GetDim(1) < 0 || edge.GetDim(1) > kMaxSize)
        return ge::GRAPH_FAILED;
    const int64_t edges = edge.GetDim(1);
    const int64_t expected[] = {atoms, atoms + 1, edges, edges, atoms, edges + 1, 1};
    for (size_t i = 0; i < 7U; ++i)
        if (context->GetOutputShape(i) == nullptr ||
            !IsShape(context->GetOutputShape(i)->GetStorageShape(), {expected[i]}))
            return ge::GRAPH_FAILED;
    MattergenGetTripletsPrepTilingData tiling;
    tiling.set_numEdges(static_cast<uint32_t>(edges));
    tiling.set_numAtoms(static_cast<uint32_t>(atoms));
    context->SetBlockDim(1U);
    return mattergen_host::StoreTilingData(context, tiling);
}
ge::graphStatus MattergenGetTripletsWriteTiling(gert::TilingContext* context)
{
    int64_t atoms = 0, capacity = 0;
    if (!Attrs(context, atoms, capacity, true)) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 5U; ++i)
        if (context->GetInputShape(i) == nullptr) return ge::GRAPH_FAILED;
    const auto& target = context->GetInputShape(0)->GetStorageShape();
    if (target.GetDimNum() != 1U || target.GetDim(0) < 0 || target.GetDim(0) > kMaxSize) return ge::GRAPH_FAILED;
    const int64_t edges = target.GetDim(0);
    if (!IsShape(context->GetInputShape(1)->GetStorageShape(), {atoms + 1}) ||
        !IsShape(context->GetInputShape(2)->GetStorageShape(), {edges}) ||
        !IsShape(context->GetInputShape(3)->GetStorageShape(), {edges + 1}) ||
        !IsShape(context->GetInputShape(4)->GetStorageShape(), {1}))
        return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
        if (context->GetOutputShape(i) == nullptr ||
            !IsShape(context->GetOutputShape(i)->GetStorageShape(), {capacity}))
            return ge::GRAPH_FAILED;
    MattergenGetTripletsWriteTilingData tiling;
    tiling.set_numEdges(static_cast<uint32_t>(edges));
    tiling.set_tripletCapacity(static_cast<uint32_t>(capacity));
    context->SetBlockDim(1U);
    return mattergen_host::StoreTilingData(context, tiling);
}
}  // namespace optiling
namespace ge
{
graphStatus InferMattergenGetTripletsShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) return GRAPH_FAILED;
    const int64_t* capacity = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (capacity == nullptr || *capacity < 0) return GRAPH_FAILED;
    const gert::Shape shapes[] = {{*capacity}, {*capacity}, {*capacity}, {1}};
    for (size_t i = 0; i < 4U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr) return GRAPH_FAILED;
        *context->GetOutputShape(i) = shapes[i];
    }
    return GRAPH_SUCCESS;
}
graphStatus InferMattergenGetTripletsDataType(gert::InferDataTypeContext* context) { return AllInt64(context, 4); }
graphStatus InferMattergenGetTripletsPrepShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetInputShape(0) == nullptr)
        return GRAPH_FAILED;
    const int64_t* atoms = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto& edge = *context->GetInputShape(0);
    if (atoms == nullptr || *atoms <= 0 || edge.GetDimNum() != 2U || edge.GetDim(0) != 2) return GRAPH_FAILED;
    const int64_t e = edge.GetDim(1), n = *atoms;
    const gert::Shape shapes[] = {{n}, {n + 1}, {e}, {e}, {n}, {e + 1}, {1}};
    for (size_t i = 0; i < 7U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr) return GRAPH_FAILED;
        *context->GetOutputShape(i) = shapes[i];
    }
    return GRAPH_SUCCESS;
}
graphStatus InferMattergenGetTripletsPrepDataType(gert::InferDataTypeContext* context) { return AllInt64(context, 7); }
graphStatus InferMattergenGetTripletsWriteShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) return GRAPH_FAILED;
    const int64_t* capacity = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (capacity == nullptr || *capacity < 0) return GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
    {
        if (context->GetOutputShape(i) == nullptr) return GRAPH_FAILED;
        *context->GetOutputShape(i) = gert::Shape({*capacity});
    }
    return GRAPH_SUCCESS;
}
graphStatus InferMattergenGetTripletsWriteDataType(gert::InferDataTypeContext* context) { return AllInt64(context, 3); }
}  // namespace ge

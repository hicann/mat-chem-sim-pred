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

#include "../../common/mattergen_op_host_utils.h"
#include "mattergen_sorted_csr_triplet_enumerate_tiling.h"
namespace
{
constexpr int64_t kMaxSize = std::numeric_limits<int32_t>::max();
bool Vector(const gert::Shape& s, int64_t n) { return s.GetDimNum() == 1U && s.GetDim(0) == n; }
ge::graphStatus Int64Outputs(gert::InferDataTypeContext* c, size_t n)
{
    if (c == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < n; ++i)
    {
        auto status = c->SetOutputDataType(i, ge::DT_INT64);
        if (status != ge::GRAPH_SUCCESS) return status;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace
namespace optiling
{
ge::graphStatus MattergenSortedCsrTripletEnumerateTiling(gert::TilingContext* context)
{
    (void)context;
    return ge::GRAPH_FAILED;  // No public graph implementation; fail rather than emit partial output.
}
ge::graphStatus MattergenSortedCsrTripletEnumeratePrepTiling(gert::TilingContext* c)
{
    if (c == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
        if (c->GetInputShape(i) == nullptr) return ge::GRAPH_FAILED;
    const auto& value = c->GetInputShape(0)->GetStorageShape();
    const auto& ptr = c->GetInputShape(1)->GetStorageShape();
    const auto& query = c->GetInputShape(2)->GetStorageShape();
    if (value.GetDimNum() != 1U || ptr.GetDimNum() != 1U || query.GetDimNum() != 1U || ptr.GetDim(0) < 1 ||
        value.GetDim(0) < 0 || value.GetDim(0) > kMaxSize || query.GetDim(0) < 0 || query.GetDim(0) > kMaxSize ||
        ptr.GetDim(0) - 1 > kMaxSize)
        return ge::GRAPH_FAILED;
    const int64_t q = query.GetDim(0);
    if (c->GetOutputShape(0) == nullptr || c->GetOutputShape(1) == nullptr ||
        !Vector(c->GetOutputShape(0)->GetStorageShape(), q + 1) || !Vector(c->GetOutputShape(1)->GetStorageShape(), 1))
        return ge::GRAPH_FAILED;
    MattergenSortedCsrTripletEnumeratePrepTilingData t;
    t.set_numQueries(q);
    t.set_numValues(value.GetDim(0));
    t.set_numRows(ptr.GetDim(0) - 1);
    c->SetBlockDim(1U);
    return mattergen_host::StoreTilingData(c, t);
}
ge::graphStatus MattergenSortedCsrTripletEnumerateWriteTiling(gert::TilingContext* c)
{
    if (c == nullptr || c->GetAttrs() == nullptr) return ge::GRAPH_FAILED;
    const int64_t* cap = c->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (cap == nullptr || *cap < 0 || *cap > kMaxSize) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 5U; ++i)
        if (c->GetInputShape(i) == nullptr) return ge::GRAPH_FAILED;
    const auto& value = c->GetInputShape(0)->GetStorageShape();
    const auto& ptr = c->GetInputShape(1)->GetStorageShape();
    const auto& query = c->GetInputShape(2)->GetStorageShape();
    if (value.GetDimNum() != 1U || ptr.GetDimNum() != 1U || query.GetDimNum() != 1U || ptr.GetDim(0) < 1 ||
        query.GetDim(0) < 0 || query.GetDim(0) > kMaxSize ||
        !Vector(c->GetInputShape(3)->GetStorageShape(), query.GetDim(0) + 1) ||
        !Vector(c->GetInputShape(4)->GetStorageShape(), 1))
        return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
        if (c->GetOutputShape(i) == nullptr || !Vector(c->GetOutputShape(i)->GetStorageShape(), *cap))
            return ge::GRAPH_FAILED;
    MattergenSortedCsrTripletEnumerateWriteTilingData t;
    t.set_numQueries(query.GetDim(0));
    t.set_tripletCapacity(*cap);
    c->SetBlockDim(1U);
    return mattergen_host::StoreTilingData(c, t);
}
}  // namespace optiling
namespace ge
{
graphStatus InferMattergenSortedCsrTripletEnumerateShape(gert::InferShapeContext* c)
{
    if (c == nullptr || c->GetAttrs() == nullptr) return GRAPH_FAILED;
    const int64_t* cap = c->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (cap == nullptr || *cap < 0) return GRAPH_FAILED;
    const gert::Shape shapes[] = {{*cap}, {*cap}, {*cap}, {1}};
    for (size_t i = 0; i < 4U; ++i)
    {
        if (c->GetOutputShape(i) == nullptr) return GRAPH_FAILED;
        *c->GetOutputShape(i) = shapes[i];
    }
    return GRAPH_SUCCESS;
}
graphStatus InferMattergenSortedCsrTripletEnumerateDataType(gert::InferDataTypeContext* c)
{
    return Int64Outputs(c, 4);
}
graphStatus InferMattergenSortedCsrTripletEnumeratePrepShape(gert::InferShapeContext* c)
{
    if (c == nullptr || c->GetInputShape(2) == nullptr || c->GetOutputShape(0) == nullptr ||
        c->GetOutputShape(1) == nullptr)
        return GRAPH_FAILED;
    const auto& query = *c->GetInputShape(2);
    if (query.GetDimNum() != 1U) return GRAPH_FAILED;
    *c->GetOutputShape(0) = gert::Shape({query.GetDim(0) + 1});
    *c->GetOutputShape(1) = gert::Shape({1});
    return GRAPH_SUCCESS;
}
graphStatus InferMattergenSortedCsrTripletEnumeratePrepDataType(gert::InferDataTypeContext* c)
{
    return Int64Outputs(c, 2);
}
graphStatus InferMattergenSortedCsrTripletEnumerateWriteShape(gert::InferShapeContext* c)
{
    if (c == nullptr || c->GetAttrs() == nullptr) return GRAPH_FAILED;
    const int64_t* cap = c->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (cap == nullptr || *cap < 0) return GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
    {
        if (c->GetOutputShape(i) == nullptr) return GRAPH_FAILED;
        *c->GetOutputShape(i) = gert::Shape({*cap});
    }
    return GRAPH_SUCCESS;
}
graphStatus InferMattergenSortedCsrTripletEnumerateWriteDataType(gert::InferDataTypeContext* c)
{
    return Int64Outputs(c, 3);
}
}  // namespace ge

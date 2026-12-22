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

#include "../../common/mace_off_host_utils.h"
#include "mace_sc_sparse_cg_tiling.h"

namespace
{
constexpr int64_t kChannels = 96;
constexpr int64_t kDim = 16;
constexpr int64_t kMaxNodes = 500000;
constexpr uint32_t kChunkNodes = 512U;

bool ShapeIs(const gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (const int64_t dim : dims)
    {
        if (shape.GetDim(i++) != dim) return false;
    }
    return true;
}

bool NumelIs(const gert::Shape& shape, int64_t expected)
{
    int64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i)
    {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || dim > expected || count > expected) return false;
        count *= dim;
    }
    return count == expected;
}

bool HasInputShapes(gert::TilingContext* context)
{
    for (size_t i = 0; i < 11U; ++i)
    {
        if (context->GetInputShape(i) == nullptr) return false;
    }
    return true;
}

bool ValidateDataShapes(gert::TilingContext* context, int64_t& nodes)
{
    const auto& x = context->GetInputShape(0)->GetStorageShape();
    if (x.GetDimNum() != 3U || x.GetDim(1) != kChannels || x.GetDim(2) != kDim) return false;
    nodes = x.GetDim(0);
    if (nodes < 0 || nodes > kMaxNodes) return false;
    return ShapeIs(context->GetInputShape(1)->GetStorageShape(), {nodes, kDim, kChannels}) &&
           ShapeIs(context->GetInputShape(2)->GetStorageShape(), {kDim, nodes * kChannels}) &&
           ShapeIs(context->GetInputShape(3)->GetStorageShape(), {nodes, 23, kChannels}) &&
           ShapeIs(context->GetInputShape(4)->GetStorageShape(), {nodes, 4, kChannels}) &&
           ShapeIs(context->GetInputShape(5)->GetStorageShape(), {nodes, kChannels}) &&
           NumelIs(context->GetInputShape(6)->GetStorageShape(), kDim);
}

bool PaddedTableCount(const gert::Shape& shape, int64_t& padded)
{
    int64_t count = 1;
    for (size_t d = 0; d < shape.GetDimNum(); ++d)
    {
        const int64_t dim = shape.GetDim(d);
        if (dim < 0 || dim > 1024 || count > 1024) return false;
        count *= dim;
    }
    if (count > 1024) return false;
    padded = count == 0 ? 8 : (count + 7) / 8 * 8;
    return padded <= 1024;
}

bool ValidateTables(gert::TilingContext* context, int64_t& padded)
{
    for (size_t i = 7U; i < 11U; ++i)
    {
        int64_t current = 0;
        if (!PaddedTableCount(context->GetInputShape(i)->GetStorageShape(), current)) return false;
        if (i == 7U)
        {
            padded = current;
        }
        else if (current != padded)
        {
            return false;
        }
    }
    return true;
}

bool Validate(gert::TilingContext* context, uint32_t& n, uint32_t& pPad)
{
    if (context == nullptr || !HasInputShapes(context)) return false;
    int64_t nodes = 0;
    int64_t padded = 0;
    if (!ValidateDataShapes(context, nodes) || !ValidateTables(context, padded)) return false;
    n = static_cast<uint32_t>(nodes);
    pPad = static_cast<uint32_t>(padded);
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScSparseCgTiling(gert::TilingContext* context)
{
    uint32_t n = 0;
    uint32_t pPad = 0;
    if (!Validate(context, n, pPad)) return ge::GRAPH_FAILED;
    MaceScSparseCgTilingData tiling;
    tiling.set_nTotal(n);
    tiling.set_pPad(pPad);
    tiling.set_chunkNodes(kChunkNodes);
    tiling.set_reserved(0U);
    context->SetBlockDim(mace_off_host::SelectBlockDim(n, mace_off_host::GetVectorCoreCount(context)));
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScSparseCgShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(5) == nullptr || context->GetOutputShape(0) == nullptr)
        return GRAPH_FAILED;
    *context->GetOutputShape(0) = *context->GetInputShape(5);
    return GRAPH_SUCCESS;
}

graphStatus InferMaceScSparseCgDataType(gert::InferDataTypeContext* context)
{
    return context == nullptr ? GRAPH_FAILED : context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

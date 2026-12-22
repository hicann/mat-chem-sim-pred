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

#include "../../common/mace_off_host_utils.h"
#include "mace_scatter_mul_add_tiling.h"

namespace
{
constexpr uint32_t kNumU = 96U;
constexpr uint32_t kNumL = 16U;
constexpr uint32_t kWeightStride = 384U;
constexpr uint32_t kOutDim = 1536U;
constexpr uint32_t kMaxNodes = 500000U;

bool IsVector(const gert::Shape& shape, int64_t length) { return shape.GetDimNum() == 1U && shape.GetDim(0) == length; }

bool ValidateShapes(const gert::TilingContext* context, uint32_t& n, uint32_t& e)
{
    if (context == nullptr)
    {
        return false;
    }
    for (size_t i = 0; i < 7U; ++i)
    {
        if (context->GetInputShape(i) == nullptr)
        {
            return false;
        }
    }
    const auto& x = context->GetInputShape(0)->GetStorageShape();
    const auto& y = context->GetInputShape(1)->GetStorageShape();
    const auto& w = context->GetInputShape(2)->GetStorageShape();
    const auto& offsets = context->GetInputShape(3)->GetStorageShape();
    const auto& csrE = context->GetInputShape(4)->GetStorageShape();
    const auto& csrSnd = context->GetInputShape(5)->GetStorageShape();
    const auto& perm = context->GetInputShape(6)->GetStorageShape();
    if (x.GetDimNum() != 2U || y.GetDimNum() != 2U || w.GetDimNum() != 2U || x.GetDim(1) != kNumU ||
        y.GetDim(1) != kNumL || w.GetDim(1) != kWeightStride)
    {
        return false;
    }
    const int64_t n64 = x.GetDim(0);
    const int64_t e64 = y.GetDim(0);
    // CWE-20 fix: an empty node domain would produce blockDim=0 and division by zero in the kernel.
    if (n64 <= 0 || n64 > kMaxNodes || e64 < 0 || e64 > INT32_MAX || w.GetDim(0) != e64)
    {
        return false;
    }
    if (!IsVector(offsets, n64 + 1) || !IsVector(csrE, e64) || !IsVector(csrSnd, e64) || !IsVector(perm, kOutDim))
    {
        return false;
    }
    n = static_cast<uint32_t>(n64);
    e = static_cast<uint32_t>(e64);
    return true;
}
}  // namespace

namespace optiling
{
ge::graphStatus MaceScatterMulAddTiling(gert::TilingContext* context)
{
    uint32_t n = 0;
    uint32_t e = 0;
    if (!ValidateShapes(context, n, e))
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t blockNum = mace_off_host::SelectBlockDim(n, mace_off_host::GetVectorCoreCount(context));
    MaceScatterMulAddTilingData tiling;
    tiling.set_blockNum(blockNum);
    tiling.set_nTotal(n);
    tiling.set_eTotal(e);
    context->SetBlockDim(blockNum);
    return mace_off_host::StoreTilingData(context, tiling);
}
}  // namespace optiling

namespace ge
{
graphStatus InferMaceScatterMulAddShape(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr)
    {
        return GRAPH_FAILED;
    }
    const auto& x = *context->GetInputShape(0);
    if (x.GetDimNum() != 2U || x.GetDim(1) != kNumU)
    {
        return GRAPH_FAILED;
    }
    auto& out = *context->GetOutputShape(0);
    out = x;
    out.SetDim(1, kOutDim);
    return GRAPH_SUCCESS;
}

graphStatus InferMaceScatterMulAddDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

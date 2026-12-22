/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_SMA_BWD_SHAPE_VALIDATION_H_
#define MACE_SMA_BWD_SHAPE_VALIDATION_H_

#include <cstddef>
#include <cstdint>

#include "register/op_def_registry.h"

namespace mace_sma_bwd_host
{
constexpr uint32_t kNumU = 96U;
constexpr uint32_t kNumL = 16U;
constexpr uint32_t kWeightStride = 384U;
constexpr uint32_t kOutDim = 1536U;
constexpr int64_t kMaxNodes = 500000;

inline bool IsVector(const gert::Shape& shape, int64_t length)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0) == length;
}

inline bool HasInputShapes(gert::TilingContext* context, size_t count)
{
    if (context == nullptr) return false;
    for (size_t i = 0; i < count; ++i)
    {
        if (context->GetInputShape(i) == nullptr) return false;
    }
    return true;
}

inline bool HasDenseRanks(gert::TilingContext* context)
{
    return context->GetInputShape(0)->GetStorageShape().GetDimNum() == 2U &&
           context->GetInputShape(1)->GetStorageShape().GetDimNum() == 2U &&
           context->GetInputShape(2)->GetStorageShape().GetDimNum() == 2U &&
           context->GetInputShape(3)->GetStorageShape().GetDimNum() == 2U;
}

inline bool HasDenseWidths(gert::TilingContext* context)
{
    return context->GetInputShape(0)->GetStorageShape().GetDim(1) == kOutDim &&
           context->GetInputShape(1)->GetStorageShape().GetDim(1) == kNumU &&
           context->GetInputShape(2)->GetStorageShape().GetDim(1) == kNumL &&
           context->GetInputShape(3)->GetStorageShape().GetDim(1) == kWeightStride;
}

inline bool SetDenseSizes(gert::TilingContext* context, int64_t& n, int64_t& e)
{
    n = context->GetInputShape(1)->GetStorageShape().GetDim(0);
    e = context->GetInputShape(2)->GetStorageShape().GetDim(0);
    if (n < 0 || n > kMaxNodes || e < 0 || e > INT32_MAX) return false;
    return context->GetInputShape(0)->GetStorageShape().GetDim(0) == n &&
           context->GetInputShape(3)->GetStorageShape().GetDim(0) == e;
}

inline bool ValidateDenseInputs(gert::TilingContext* context, int64_t& n, int64_t& e)
{
    return HasDenseRanks(context) && HasDenseWidths(context) && SetDenseSizes(context, n, e);
}

inline bool ValidateReceiverCsr(gert::TilingContext* context, int64_t n, int64_t e)
{
    return IsVector(context->GetInputShape(4)->GetStorageShape(), n + 1) &&
           IsVector(context->GetInputShape(5)->GetStorageShape(), e) &&
           IsVector(context->GetInputShape(6)->GetStorageShape(), e);
}

inline bool ValidateEdgeInputs(gert::TilingContext* context, uint32_t& n, uint32_t& e)
{
    int64_t n64 = 0;
    int64_t e64 = 0;
    if (!HasInputShapes(context, 8U) || !ValidateDenseInputs(context, n64, e64) ||
        !ValidateReceiverCsr(context, n64, e64) || !IsVector(context->GetInputShape(7)->GetStorageShape(), kOutDim))
        return false;
    n = static_cast<uint32_t>(n64);
    e = static_cast<uint32_t>(e64);
    return true;
}

inline bool ValidatePublicInputs(gert::TilingContext* context, uint32_t& n, uint32_t& e)
{
    int64_t n64 = 0;
    int64_t e64 = 0;
    if (!HasInputShapes(context, 10U) || !ValidateDenseInputs(context, n64, e64) ||
        !ValidateReceiverCsr(context, n64, e64) || !IsVector(context->GetInputShape(7)->GetStorageShape(), n64 + 1) ||
        !IsVector(context->GetInputShape(8)->GetStorageShape(), e64) ||
        !IsVector(context->GetInputShape(9)->GetStorageShape(), kOutDim))
        return false;
    n = static_cast<uint32_t>(n64);
    e = static_cast<uint32_t>(e64);
    return true;
}

inline ge::graphStatus InferSmaDataTypes(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 3U; ++i)
    {
        const auto status = context->SetOutputDataType(i, context->GetInputDataType(0));
        if (status != ge::GRAPH_SUCCESS) return status;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace mace_sma_bwd_host

#endif  // MACE_SMA_BWD_SHAPE_VALIDATION_H_

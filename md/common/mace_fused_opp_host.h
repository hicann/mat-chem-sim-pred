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
#include <type_traits>
#include "mace_off_host_utils.h"

namespace mace_fused_host
{
inline bool Matches(const gert::Shape& shape, const gert::Shape& expected)
{
    if (shape.GetDimNum() != expected.GetDimNum()) return false;
    for (size_t i = 0; i < expected.GetDimNum(); ++i)
    {
        if (shape.GetDim(i) != expected.GetDim(i)) return false;
    }
    return true;
}

inline bool Output(gert::InferShapeContext* ctx, size_t index, const gert::Shape& expected)
{
    auto* shape = ctx->GetOutputShape(index);
    if (shape == nullptr) return false;
    *shape = expected;
    return true;
}

inline bool Output(gert::TilingContext* ctx, size_t index, const gert::Shape& expected)
{
    const auto* shape = ctx->GetOutputShape(index);
    return shape != nullptr && Matches(shape->GetStorageShape(), expected);
}

inline const gert::Shape* Input(gert::InferShapeContext* ctx, size_t index) { return ctx->GetInputShape(index); }

inline const gert::Shape* Input(gert::TilingContext* ctx, size_t index)
{
    const auto* shape = ctx->GetInputShape(index);
    return shape == nullptr ? nullptr : &shape->GetStorageShape();
}

inline bool InRange(const int64_t* value, int64_t lower, int64_t upper)
{
    return value != nullptr && *value >= lower && *value <= upper;
}

template <typename T>
ge::graphStatus StorePayload(gert::TilingContext* ctx, const T& data)
{
    static_assert(std::is_trivially_copyable<T>::value, "tiling must be byte-copyable");
    if (!ctx) return ge::GRAPH_FAILED;
    auto* raw = ctx->GetRawTilingData();
    // CWE-787 fix: check the complete payload, including reserved words, before writing.
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(data)) return ge::GRAPH_FAILED;
    auto* dest = reinterpret_cast<unsigned char*>(raw->GetData());
    std::copy_n(reinterpret_cast<const unsigned char*>(&data), sizeof(data), dest);
    raw->SetDataSize(sizeof(data));
    ctx->SetBlockDim(data.blockNum);
    return ge::GRAPH_SUCCESS;
}
}  // namespace mace_fused_host

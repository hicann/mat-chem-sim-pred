/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_OPP_CONTROL_UTILS_H
#define TIME_SERIES_OPP_CONTROL_UTILS_H

#include <cstdint>
#include <initializer_list>
#include <limits>
#include "op_host_utils.h"

namespace timeseries_host {
inline bool MatchesControlShape(const gert::StorageShape* tensor, std::initializer_list<int64_t> dims)
{
    if (tensor == nullptr) {
        return false;
    }
    const auto& shape = tensor->GetStorageShape();
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    for (size_t i = 0; i < dims.size(); ++i) {
        if (shape.GetDim(i) != dims.begin()[i]) {
            return false;
        }
    }
    return true;
}

inline bool ReadControlAttr(const gert::RuntimeAttrs* attrs, size_t index, int64_t low, int64_t high, int64_t& value)
{
    const auto* attr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(index);
    if (attr == nullptr || *attr < low || *attr > high) {
        return false;
    }
    value = *attr;
    return true;
}

inline bool ReadBatchSequence(gert::TilingContext* context, int64_t& batch, int64_t& length)
{
    const auto* attrs = context == nullptr ? nullptr : context->GetAttrs();
    const int64_t limit = std::numeric_limits<int32_t>::max();
    return ReadControlAttr(attrs, 0, 1, limit, batch) && ReadControlAttr(attrs, 1, 1, limit, length);
}

template <typename TilingData>
inline ge::graphStatus StoreControlTiling(gert::TilingContext* context, TilingData& data, uint32_t batch)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    context->SetBlockDim(SelectBlockDim(batch, GetVectorCoreCount(context)));
    return StoreTilingData(context, data);
}
} // namespace timeseries_host

#endif // TIME_SERIES_OPP_CONTROL_UTILS_H

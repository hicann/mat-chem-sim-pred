/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>
#include "../../common/op_host_utils.h"
#include "register/tilingdata_base.h"
#include "selective_scan_limits.h"

namespace optiling {
static_assert(selective_scan::HasValidShape(2, 3, 2, 5), "unaligned state");
static_assert(selective_scan::HasValidShape(1, 1, 1, 4096), "UB boundary");
static_assert(!selective_scan::HasValidShape(1, 1, 1, 4097), "UB overflow");
static_assert(!selective_scan::HasValidShape(1, 0, 1, 1), "empty sequence");
static_assert(!selective_scan::HasValidShape(65536, 65536, 1, 1), "step overflow");
static_assert(!selective_scan::HasValidShape(1, 1, 1LL << 30, 4), "A extent overflow");
static_assert(!selective_scan::HasValidShape(1, 1LL << 30, 1, 4), "B/C extent overflow");

BEGIN_TILING_DATA_DEF(SelectiveScan1DTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, length);
    TILING_DATA_FIELD_DEF(uint32_t, dim);
    TILING_DATA_FIELD_DEF(uint32_t, state);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SelectiveScan1D, SelectiveScan1DTilingData)

static bool Matches(const gert::StorageShape* tensor, std::initializer_list<int64_t> dims)
{
    if (tensor == nullptr || tensor->GetStorageShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t i = 0;
    for (auto dim : dims) {
        if (tensor->GetStorageShape().GetDim(i++) != dim) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus TileSelectiveScan(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* batch = attrs->GetAttrPointer<int64_t>(0);
    const auto* length = attrs->GetAttrPointer<int64_t>(1);
    const auto* dim = attrs->GetAttrPointer<int64_t>(2);
    const auto* state = attrs->GetAttrPointer<int64_t>(3);
    if (batch == nullptr || length == nullptr || dim == nullptr || state == nullptr ||
        !selective_scan::HasValidShape(*batch, *length, *dim, *state)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t b = *batch, l = *length, d = *dim, n = *state;
    if (!Matches(context->GetInputShape(0), {b, l, d}) || !Matches(context->GetInputShape(1), {b, l, d}) ||
        !Matches(context->GetInputShape(2), {d, n}) || !Matches(context->GetInputShape(3), {b, l, n}) ||
        !Matches(context->GetInputShape(4), {b, l, n}) || !Matches(context->GetInputShape(5), {d}) ||
        !Matches(context->GetOutputShape(0), {b, l, d})) {
        return ge::GRAPH_FAILED;
    }
    SelectiveScan1DTilingData data;
    data.set_batch(static_cast<uint32_t>(b));
    data.set_length(static_cast<uint32_t>(l));
    data.set_dim(static_cast<uint32_t>(d));
    data.set_state(static_cast<uint32_t>(n));
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    const auto cores = timeseries_host::GetVectorCoreCount(context);
    context->SetBlockDim(timeseries_host::SelectBlockDim(static_cast<uint32_t>(b * d), cores));
    return timeseries_host::StoreTilingData(context, data);
}
} // namespace optiling

#define SELECTIVE_SCAN_OPP
#include "selective_scan_1d_def.h"

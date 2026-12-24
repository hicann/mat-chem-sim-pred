/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../common/op_host_utils.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Toto2QuantileSort9FusedTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, groups);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Toto2QuantileSort9Fused, Toto2QuantileSort9FusedTilingData)

static bool Matches(const gert::StorageShape* tensor, int64_t groups)
{
    if (tensor == nullptr) {
        return false;
    }
    const auto& shape = tensor->GetStorageShape();
    return shape.GetDimNum() == 2 && shape.GetDim(0) == 9 && shape.GetDim(1) == groups;
}

static ge::graphStatus TileSort9(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* groups = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (groups == nullptr || *groups <= 0 || *groups > (1LL << 31) ||
        !Matches(context->GetInputShape(0), *groups) || !Matches(context->GetOutputShape(0), *groups)) {
        return ge::GRAPH_FAILED;
    }
    Toto2QuantileSort9FusedTilingData data;
    data.set_groups(static_cast<uint32_t>(*groups));
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (workspace == nullptr || raw == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    const auto tiles = static_cast<uint32_t>((*groups + 127) / 128);
    context->SetBlockDim(timeseries_host::SelectBlockDim(tiles, timeseries_host::GetVectorCoreCount(context)));
    return timeseries_host::StoreTilingData(context, data);
}
} // namespace optiling

#define TOTO2_SORT9_OPP
#include "toto2_quantile_sort9_fused_def.h"

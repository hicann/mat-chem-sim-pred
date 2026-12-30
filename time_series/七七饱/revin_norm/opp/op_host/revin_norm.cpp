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

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "revin_norm_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(RevINNormTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, length);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, affine);
TILING_DATA_FIELD_DEF(uint32_t, epsBits);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, tileRows);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RevinNorm, RevINNormTilingData)

namespace
{

bool ReadAttrs(const gert::RuntimeAttrs* attrs, float* eps, bool* affine)
{
    if (attrs == nullptr || eps == nullptr || affine == nullptr)
    {
        return false;
    }
    const float* epsPtr = attrs->GetAttrPointer<float>(0);
    const bool* affPtr = attrs->GetAttrPointer<bool>(1);
    *eps = (epsPtr != nullptr) ? *epsPtr : 1e-5F;
    *affine = (affPtr != nullptr) ? *affPtr : false;
    return true;
}

bool SetShape(gert::Shape* out, std::initializer_list<int64_t> dims)
{
    if (out == nullptr)
    {
        return false;
    }
    out->SetDimNum(dims.size());
    size_t idx = 0U;
    for (int64_t dim : dims)
    {
        out->SetDim(idx++, dim);
    }
    return true;
}

bool MatchesShape(const gert::StorageShape* shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr)
    {
        return false;
    }
    const auto& storage = shape->GetStorageShape();
    if (storage.GetDimNum() != dims.size())
    {
        return false;
    }
    size_t idx = 0U;
    for (int64_t dim : dims)
    {
        if (storage.GetDim(idx++) != dim)
        {
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto* xShape = ctx->GetInputShape(0);
    float eps = 1e-5F;
    bool affine = false;
    if (xShape == nullptr || xShape->GetDimNum() != 3U || !ReadAttrs(ctx->GetAttrs(), &eps, &affine))
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t b = xShape->GetDim(0);
    const int64_t l = xShape->GetDim(1);
    const int64_t c = xShape->GetDim(2);
    if (!revin_norm::ValidateRevINArgs(b, l, c, eps))
    {
        return ge::GRAPH_FAILED;
    }
    return (SetShape(ctx->GetOutputShape(0), {b, l, c}) && SetShape(ctx->GetOutputShape(1), {b, c}) &&
            SetShape(ctx->GetOutputShape(2), {b, c}))
               ? ge::GRAPH_SUCCESS
               : ge::GRAPH_FAILED;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr || ctx->GetInputDataType(0) != ge::DT_FLOAT)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    ctx->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t coreNum = revin_norm::kDefaultMaxCores;
    if (ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aivNum > 0U)
        {
            coreNum = aivNum;
        }
    }
    return coreNum;
}

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx, const revin_norm::RevINNormTilingPlan& plan)
{
    RevINNormTilingData data;
    data.set_batch(plan.batch);
    data.set_length(plan.length);
    data.set_channels(plan.channels);
    data.set_affine(plan.affine);
    data.set_epsBits(plan.epsBits);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    data.set_tileRows(plan.tileRows);
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    ctx->SetBlockDim(plan.blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const auto* xTensorShape = ctx->GetInputShape(0);
    float eps = 1e-5F;
    bool affine = false;
    if (xTensorShape == nullptr || !ReadAttrs(ctx->GetAttrs(), &eps, &affine))
    {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = xTensorShape->GetStorageShape();
    if (xShape.GetDimNum() != 3U)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t b = xShape.GetDim(0);
    const int64_t l = xShape.GetDim(1);
    const int64_t c = xShape.GetDim(2);
    if (affine &&
        (!MatchesShape(ctx->GetOptionalInputShape(1), {c}) || !MatchesShape(ctx->GetOptionalInputShape(2), {c})))
    {
        return ge::GRAPH_FAILED;
    }
    revin_norm::RevINNormTilingPlan plan{};
    if (!revin_norm::PlanRevINNorm(b, l, c, eps, affine, ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    if (!MatchesShape(ctx->GetOutputShape(0), {b, l, c}) || !MatchesShape(ctx->GetOutputShape(1), {b, c}) ||
        !MatchesShape(ctx->GetOutputShape(2), {b, c}))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define REVIN_NORM_OPP
#include "revin_norm_def.h"

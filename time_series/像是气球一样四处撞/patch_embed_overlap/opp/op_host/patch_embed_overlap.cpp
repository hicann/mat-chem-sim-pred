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

#include "patch_embed_overlap_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{

BEGIN_TILING_DATA_DEF(PatchEmbedOverlapTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, length);
TILING_DATA_FIELD_DEF(uint32_t, patchLen);
TILING_DATA_FIELD_DEF(uint32_t, stride);
TILING_DATA_FIELD_DEF(uint32_t, patches);
TILING_DATA_FIELD_DEF(uint32_t, padMode);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, param0);
TILING_DATA_FIELD_DEF(uint32_t, param1);
TILING_DATA_FIELD_DEF(uint32_t, param2);
TILING_DATA_FIELD_DEF(uint32_t, param3);
TILING_DATA_FIELD_DEF(uint32_t, param4);
TILING_DATA_FIELD_DEF(uint32_t, param5);
TILING_DATA_FIELD_DEF(uint32_t, param6);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(PatchEmbedOverlap, PatchEmbedOverlapTilingData)

namespace
{

bool ReadAttrs(const gert::RuntimeAttrs* attrs, int64_t* patchLen, int64_t* stride, int64_t* padMode)
{
    if (attrs == nullptr || patchLen == nullptr || stride == nullptr || padMode == nullptr)
    {
        return false;
    }
    const int64_t* plPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* stPtr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* pmPtr = attrs->GetAttrPointer<int64_t>(2);
    *patchLen = (plPtr != nullptr) ? *plPtr : 16;
    *stride = (stPtr != nullptr) ? *stPtr : 8;
    *padMode = (pmPtr != nullptr) ? *pmPtr : 0;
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
    int64_t patchLen = 0;
    int64_t stride = 0;
    int64_t padMode = 0;
    if (xShape == nullptr || xShape->GetDimNum() != 3U || !ReadAttrs(ctx->GetAttrs(), &patchLen, &stride, &padMode))
    {
        return ge::GRAPH_FAILED;
    }
    int64_t patches = 0;
    if (!patch_embed_overlap::ValidatePatchEmbedArgs(xShape->GetDim(0), xShape->GetDim(1), xShape->GetDim(2), patchLen,
                                                     stride, padMode, &patches))
    {
        return ge::GRAPH_FAILED;
    }
    return (SetShape(ctx->GetOutputShape(0), {xShape->GetDim(0), xShape->GetDim(1), patches, patchLen}) &&
            SetShape(ctx->GetOutputShape(1), {xShape->GetDim(0), xShape->GetDim(1), patches}))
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
    ctx->SetOutputDataType(1, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;
}

void FillTilingData(const patch_embed_overlap::PatchEmbedOverlapTilingPlan& plan, PatchEmbedOverlapTilingData* data)
{
    data->set_rows(plan.rows);
    data->set_length(plan.length);
    data->set_patchLen(plan.patchLen);
    data->set_stride(plan.stride);
    data->set_patches(plan.patches);
    data->set_padMode(plan.padMode);
    data->set_pathKey(plan.pathKey);
    data->set_blockDim(plan.blockDim);
    data->set_param0(plan.param0);
    data->set_param1(plan.param1);
    data->set_param2(plan.param2);
    data->set_param3(plan.param3);
    data->set_param4(plan.param4);
    data->set_param5(plan.param5);
    data->set_param6(plan.param6);
    data->set_reserved(plan.reserved);
}

uint32_t ResolveCoreNum(gert::TilingContext* ctx)
{
    uint32_t coreNum = patch_embed_overlap::kDefaultMaxCores;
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

ge::graphStatus WriteTilingBuffer(gert::TilingContext* ctx,
                                  const patch_embed_overlap::PatchEmbedOverlapTilingPlan& plan)
{
    PatchEmbedOverlapTilingData data;
    FillTilingData(plan, &data);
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
    int64_t patchLen = 0;
    int64_t stride = 0;
    int64_t padMode = 0;
    if (xTensorShape == nullptr || !ReadAttrs(ctx->GetAttrs(), &patchLen, &stride, &padMode))
    {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = xTensorShape->GetStorageShape();
    if (xShape.GetDimNum() != 3U)
    {
        return ge::GRAPH_FAILED;
    }
    patch_embed_overlap::PatchEmbedOverlapTilingPlan plan{};
    if (!patch_embed_overlap::PlanPatchEmbedOverlap(xShape.GetDim(0), xShape.GetDim(1), xShape.GetDim(2), patchLen,
                                                    stride, padMode, ResolveCoreNum(ctx), &plan))
    {
        return ge::GRAPH_FAILED;
    }
    if (!MatchesShape(ctx->GetOutputShape(0),
                      {xShape.GetDim(0), xShape.GetDim(1), static_cast<int64_t>(plan.patches), patchLen}) ||
        !MatchesShape(ctx->GetOutputShape(1), {xShape.GetDim(0), xShape.GetDim(1), static_cast<int64_t>(plan.patches)}))
    {
        return ge::GRAPH_FAILED;
    }
    return WriteTilingBuffer(ctx, plan);
}

}  // namespace
}  // namespace optiling

#define PATCH_EMBED_OVERLAP_OPP
#include "patch_embed_overlap_def.h"

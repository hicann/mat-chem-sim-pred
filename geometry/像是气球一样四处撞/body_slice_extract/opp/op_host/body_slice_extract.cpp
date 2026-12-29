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

#include "../../../common/geometry_opp.h"
#include "body_slice_extract_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(BodySliceExtractTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batches);
TILING_DATA_FIELD_DEF(uint32_t, d1);
TILING_DATA_FIELD_DEF(uint32_t, d2);
TILING_DATA_FIELD_DEF(uint32_t, d3);
TILING_DATA_FIELD_DEF(uint32_t, s1);
TILING_DATA_FIELD_DEF(uint32_t, s2);
TILING_DATA_FIELD_DEF(uint32_t, s3);
TILING_DATA_FIELD_DEF(uint32_t, cropFlag);
TILING_DATA_FIELD_DEF(uint32_t, fillBits32);
TILING_DATA_FIELD_DEF(uint32_t, dtypeFlag);
TILING_DATA_FIELD_DEF(uint32_t, pathKey);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, param0);
TILING_DATA_FIELD_DEF(uint32_t, param1);
TILING_DATA_FIELD_DEF(uint32_t, param2);
TILING_DATA_FIELD_DEF(uint32_t, param3);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BodySliceExtract, BodySliceExtractTilingData)

namespace
{

bool IsValidMetaShape(const gert::Shape* shape, int64_t batch)
{
    return shape != nullptr && shape->GetDimNum() == 2U && shape->GetDim(0) == batch && shape->GetDim(1) == 3;
}

template <typename Context>
bool ValidateAllMetaShapes(Context* ctx, int64_t batch)
{
    return IsValidMetaShape(geometry_opp::Input(ctx, 1), batch) &&
           IsValidMetaShape(geometry_opp::Input(ctx, 2), batch) && IsValidMetaShape(geometry_opp::Input(ctx, 3), batch);
}

bool ReadSliceAttrs(const gert::RuntimeAttrs* attrs, int64_t* mode, float* padValue)
{
    if (attrs == nullptr || mode == nullptr || padValue == nullptr)
    {
        return false;
    }
    const auto* modePtr = attrs->GetInt(0);
    const auto* padPtr = attrs->GetAttrPointer<float>(1);
    if (modePtr == nullptr || padPtr == nullptr || (*modePtr != 0 && *modePtr != 1))
    {
        return false;
    }
    *mode = *modePtr;
    *padValue = *padPtr;
    return true;
}

uint32_t QueryAivCoreNum(gert::TilingContext* ctx)
{
    if (ctx != nullptr && ctx->GetPlatformInfo() != nullptr)
    {
        platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aivNum > 0U)
        {
            return aivNum;
        }
    }
    return body_slice_extract::kDefaultMaxCores;
}

void FillTilingData(const body_slice_extract::BodySliceTilingPlan& plan, BodySliceExtractTilingData& data)
{
    data.set_batches(plan.batches);
    data.set_d1(plan.d1);
    data.set_d2(plan.d2);
    data.set_d3(plan.d3);
    data.set_s1(plan.s1);
    data.set_s2(plan.s2);
    data.set_s3(plan.s3);
    data.set_cropFlag(plan.cropFlag);
    data.set_fillBits32(plan.fillBits32);
    data.set_dtypeFlag(plan.dtypeFlag);
    data.set_pathKey(plan.pathKey);
    data.set_blockDim(plan.blockDim);
    data.set_param0(plan.param0);
    data.set_param1(plan.param1);
    data.set_param2(plan.param2);
    data.set_param3(plan.param3);
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    int64_t mode = 0;
    float padValue = 0.0F;
    if (ctx == nullptr || !ReadSliceAttrs(ctx->GetAttrs(), &mode, &padValue))
    {
        return ge::GRAPH_FAILED;
    }
    const auto* xShape = geometry_opp::Input(ctx, 0);
    if (xShape == nullptr || xShape->GetDimNum() != 4U)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = xShape->GetDim(0);
    if (batch <= 0 || xShape->GetDim(1) <= 0 || xShape->GetDim(2) <= 0 || xShape->GetDim(3) <= 0 ||
        !ValidateAllMetaShapes(ctx, batch))
    {
        return ge::GRAPH_FAILED;
    }
    return geometry_opp::Output(ctx, 0, {batch, -1, -1, -1}) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inputType = ctx->GetInputDataType(0);
    if (inputType != ge::DT_FLOAT && inputType != ge::DT_FLOAT16)
    {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, inputType);
    return ge::GRAPH_SUCCESS;
}

bool ValidateTilingDescriptors(gert::TilingContext* ctx, const gert::Shape** xShapeOut, const gert::Shape** yShapeOut,
                               ge::DataType* dtypeOut)
{
    const auto* xShape = geometry_opp::Input(ctx, 0);
    const auto* yTensorShape = ctx->GetOutputShape(0);
    const auto* xDesc = ctx->GetInputDesc(0);
    const auto* yDesc = ctx->GetOutputDesc(0);
    if (xShape == nullptr || yTensorShape == nullptr || xDesc == nullptr || yDesc == nullptr)
    {
        return false;
    }
    const auto& yShape = yTensorShape->GetStorageShape();
    if (xShape->GetDimNum() != 4U || yShape.GetDimNum() != 4U)
    {
        return false;
    }
    const int64_t batch = xShape->GetDim(0);
    if (batch <= 0 || yShape.GetDim(0) != batch || !ValidateAllMetaShapes(ctx, batch))
    {
        return false;
    }
    const ge::DataType inputType = xDesc->GetDataType();
    if ((inputType != ge::DT_FLOAT && inputType != ge::DT_FLOAT16) || yDesc->GetDataType() != inputType)
    {
        return false;
    }
    *xShapeOut = xShape;
    *yShapeOut = &yShape;
    *dtypeOut = inputType;
    return true;
}

ge::graphStatus TilingFunc(gert::TilingContext* ctx)
{
    int64_t mode = 0;
    float padValue = 0.0F;
    const gert::Shape* xShape = nullptr;
    const gert::Shape* yShape = nullptr;
    ge::DataType inputType = ge::DT_UNDEFINED;
    if (ctx == nullptr || !ReadSliceAttrs(ctx->GetAttrs(), &mode, &padValue) ||
        !ValidateTilingDescriptors(ctx, &xShape, &yShape, &inputType))
    {
        return ge::GRAPH_FAILED;
    }

    body_slice_extract::BodySliceTilingPlan plan{};
    const bool ok = body_slice_extract::PlanBodySliceExtract(
        xShape->GetDim(0), xShape->GetDim(1), xShape->GetDim(2), xShape->GetDim(3), yShape->GetDim(1),
        yShape->GetDim(2), yShape->GetDim(3), static_cast<int32_t>(mode), padValue, inputType == ge::DT_FLOAT16,
        QueryAivCoreNum(ctx), true, &plan);
    if (!ok)
    {
        return ge::GRAPH_FAILED;
    }
    BodySliceExtractTilingData data;
    FillTilingData(plan, data);
    return geometry_opp::Save(ctx, data, plan.blockDim);
}

}  // namespace
}  // namespace optiling

#define GEOMETRY_OPP
#include "body_slice_extract_def.h"

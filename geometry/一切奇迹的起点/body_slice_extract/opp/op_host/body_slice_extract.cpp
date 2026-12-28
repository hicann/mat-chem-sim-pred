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

#include "body_slice_extract_tiling.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(BodySliceExtractTilingData)
    TILING_DATA_FIELD_DEF(int64_t, batch);
    TILING_DATA_FIELD_DEF(int64_t, inD0);
    TILING_DATA_FIELD_DEF(int64_t, inD1);
    TILING_DATA_FIELD_DEF(int64_t, inD2);
    TILING_DATA_FIELD_DEF(int64_t, outS0);
    TILING_DATA_FIELD_DEF(int64_t, outS1);
    TILING_DATA_FIELD_DEF(int64_t, outS2);
    TILING_DATA_FIELD_DEF(uint32_t, dispatchMode);
    TILING_DATA_FIELD_DEF(uint32_t, isPad);
    TILING_DATA_FIELD_DEF(uint32_t, isFp16);
    TILING_DATA_FIELD_DEF(uint32_t, padBits);
END_TILING_DATA_DEF;

namespace {

bool CheckParamShape2D(const gert::Shape* shape, int64_t batch)
{
    return shape != nullptr && shape->GetDimNum() == 2U && shape->GetDim(0) == batch && shape->GetDim(1) == 3LL;
}

bool ExtractAttrs(const gert::RuntimeAttrs* attrs, bool& isPad, float& padValue)
{
    if (attrs == nullptr) {
        return false;
    }
    const char* modeStr = attrs->GetStr(0);
    const float* padPtr = attrs->GetAttrPointer<float>(1);
    if (padPtr == nullptr || !bs_tiling::BsParseMode(modeStr, isPad)) {
        return false;
    }
    padValue = *padPtr;
    return true;
}

bool ReadStorageShapes(gert::TilingContext* ctx, int64_t& batch, int64_t inDims[3], int64_t outDims[3])
{
    const auto* xDesc = ctx->GetInputShape(0);
    const auto* stDesc = ctx->GetInputShape(1);
    const auto* szDesc = ctx->GetInputShape(2);
    const auto* spDesc = ctx->GetInputShape(3);
    const auto* yDesc = ctx->GetOutputShape(0);
    if (xDesc == nullptr || stDesc == nullptr || szDesc == nullptr || spDesc == nullptr || yDesc == nullptr) {
        return false;
    }
    const gert::Shape& xShape = xDesc->GetStorageShape();
    const gert::Shape& yShape = yDesc->GetStorageShape();
    if (xShape.GetDimNum() != 4U || yShape.GetDimNum() != 4U) {
        return false;
    }
    batch = xShape.GetDim(0);
    if (yShape.GetDim(0) != batch) {
        return false;
    }
    bool pOk = CheckParamShape2D(&stDesc->GetStorageShape(), batch) &&
               CheckParamShape2D(&szDesc->GetStorageShape(), batch) &&
               CheckParamShape2D(&spDesc->GetStorageShape(), batch);
    if (!pOk) {
        return false;
    }
    inDims[0] = xShape.GetDim(1);
    inDims[1] = xShape.GetDim(2);
    inDims[2] = xShape.GetDim(3);
    outDims[0] = yShape.GetDim(1);
    outDims[1] = yShape.GetDim(2);
    outDims[2] = yShape.GetDim(3);
    return true;
}

void CopyPlanToTilingData(const bs_tiling::BsTilingParams& plan, BodySliceExtractTilingData& data)
{
    data.set_batch(plan.batch);
    data.set_inD0(plan.inD0);
    data.set_inD1(plan.inD1);
    data.set_inD2(plan.inD2);
    data.set_outS0(plan.outS0);
    data.set_outS1(plan.outS1);
    data.set_outS2(plan.outS2);
    data.set_dispatchMode(plan.dispatchMode);
    data.set_isPad(plan.isPad);
    data.set_isFp16(plan.isFp16);
    data.set_padBits(plan.padBits);
}

ge::graphStatus SaveTilingResult(gert::TilingContext* ctx, BodySliceExtractTilingData& data, uint32_t blockDim)
{
    auto* raw = ctx->GetRawTilingData();
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    ctx->SetBlockDim(blockDim);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}

static ge::graphStatus BsInferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = ctx->GetInputShape(0);
    const gert::Shape* stShape = ctx->GetInputShape(1);
    const gert::Shape* szShape = ctx->GetInputShape(2);
    const gert::Shape* spShape = ctx->GetInputShape(3);
    gert::Shape* yShape = ctx->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || xShape->GetDimNum() != 4U) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = xShape->GetDim(0);
    bool pOk = CheckParamShape2D(stShape, batch) &&
               CheckParamShape2D(szShape, batch) &&
               CheckParamShape2D(spShape, batch);
    if (!pOk) {
        return ge::GRAPH_FAILED;
    }
    if (yShape->GetDimNum() != 4U) {
        yShape->SetDimNum(4U);
        yShape->SetDim(0, batch);
        yShape->SetDim(1, -1LL);
        yShape->SetDim(2, -1LL);
        yShape->SetDim(3, -1LL);
    } else {
        yShape->SetDim(0, batch);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BsInferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xType = ctx->GetInputDataType(0);
    if (xType != ge::DT_FLOAT && xType != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0, xType);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BsTilingFunc(gert::TilingContext* ctx)
{
    if (ctx == nullptr || ctx->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t batch = 0LL;
    int64_t inDims[3] = {0LL, 0LL, 0LL};
    int64_t outDims[3] = {0LL, 0LL, 0LL};
    bool isPad = false;
    float padValue = 0.0F;
    if (!ReadStorageShapes(ctx, batch, inDims, outDims) || !ExtractAttrs(ctx->GetAttrs(), isPad, padValue)) {
        return ge::GRAPH_FAILED;
    }
    const auto* xTensor = ctx->GetInputTensor(0);
    if (xTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xTensor->GetDataType();
    if (xDtype != ge::DT_FLOAT && xDtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t aivCores = platform.GetCoreNumAiv();
    bs_tiling::BsTilingParams plan{};
    const bool isFp16 = (xDtype == ge::DT_FLOAT16);
    if (!bs_tiling::BsBuildTilingPlan(batch, inDims, outDims, isPad, isFp16, padValue, aivCores, plan)) {
        return ge::GRAPH_FAILED;
    }
    BodySliceExtractTilingData data;
    CopyPlanToTilingData(plan, data);
    return SaveTilingResult(ctx, data, plan.blockDim);
}

REGISTER_TILING_DATA_CLASS(BodySliceExtract, BodySliceExtractTilingData)

}

#define QJ_OPP_BUILD
#include "body_slice_extract_def.h"
